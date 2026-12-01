"""Systems-Oriented Multi-Language Header/Interface Train Batch (C, C++, Rust, Go, Python).

Three realistic `split="train"` systems library modules (x all 5 languages = 15 cells):
1. ``bloom_filter``: Fixed-Bitset Double-Hashing Bloom Filter for 64-bit unsigned keys,
2. ``varint_codec``: Unsigned LEB128 + Signed ZigZag 64-bit Varint Encoder/Decoder,
3. ``rate_limiter_token``: Deterministic Integer Multi-Key Token-Bucket Rate Limiter.
"""

from __future__ import annotations

from .interface_tasks import INTERFACE_CATALOG, InterfaceTaskSpec, LangInterfaceBundle

# ===========================================================================
# Train Batch Module 1: bloom_filter — Fixed-Bitset Double-Hashing Bloom Filter
# ===========================================================================

_BF_H = r"""
#ifndef BLOOM_H
#define BLOOM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct BloomFilter BloomFilter;

/* Allocate a Bloom filter with nbits bits and k_hashes probes (NULL if nbits==0 or k_hashes==0). */
BloomFilter *bf_new(size_t nbits, size_t k_hashes);
void bf_free(BloomFilter *bf);
void bf_add(BloomFilter *bf, uint64_t key);
bool bf_might_contain(const BloomFilter *bf, uint64_t key);
void bf_clear(BloomFilter *bf);

#endif
""".strip() + "\n"

_BF_C_REF = r"""
#include "bloom.h"

#include <stdlib.h>
#include <string.h>

struct BloomFilter {
    size_t nbits;
    size_t nwords;
    size_t k_hashes;
    uint64_t *words;
};

/**
 * Computes: SplitMix64 avalanche hash for a 64-bit unsigned key.
 * Takes: 64-bit unsigned input x.
 * Assumes: arbitrary 64-bit input.
 * Returns: well-mixed 64-bit hash value.
 */
static uint64_t bf_mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

/**
 * Computes: allocates a zero-initialized fixed-bitset Bloom filter.
 * Takes: bit count nbits and hash probe count k_hashes.
 * Assumes: nbits > 0 and k_hashes > 0.
 * Returns: pointer to BloomFilter, or NULL on invalid args or allocation failure.
 */
BloomFilter *bf_new(size_t nbits, size_t k_hashes) {
    if (nbits == 0 || k_hashes == 0) return NULL;
    size_t nwords = (nbits - 1) / 64 + 1;
    BloomFilter *bf = (BloomFilter *)calloc(1, sizeof(BloomFilter));
    if (!bf) return NULL;
    bf->words = (uint64_t *)calloc(nwords, sizeof(uint64_t));
    if (!bf->words) {
        free(bf);
        return NULL;
    }
    bf->nbits = nbits;
    bf->nwords = nwords;
    bf->k_hashes = k_hashes;
    return bf;
}

/**
 * Computes: releases all heap memory owned by a Bloom filter.
 * Takes: pointer bf.
 * Assumes: bf was created by bf_new or is NULL.
 * Returns: void.
 */
void bf_free(BloomFilter *bf) {
    if (!bf) return;
    free(bf->words);
    free(bf);
}

/**
 * Computes: inserts key by setting k double-hashed bit positions.
 * Takes: BloomFilter pointer bf and 64-bit unsigned key.
 * Assumes: bf is non-null or safely ignored when null.
 * Returns: void.
 */
void bf_add(BloomFilter *bf, uint64_t key) {
    if (!bf) return;
    uint64_t h1 = bf_mix64(key ^ 0x9e3779b97f4a7c15ULL);
    uint64_t h2 = bf_mix64(key ^ 0xd6e8feb86659fd93ULL) | 1ULL;
    uint64_t m = (uint64_t)bf->nbits;
    for (size_t i = 0; i < bf->k_hashes; i++) {
        size_t bit = (size_t)((h1 + (uint64_t)i * h2) % m);
        bf->words[bit / 64] |= 1ULL << (bit % 64);
    }
}

/**
 * Computes: tests whether all k double-hashed bit positions for key are set.
 * Takes: const BloomFilter pointer bf and 64-bit unsigned key.
 * Assumes: bf may be null (returns false).
 * Returns: true if key may be in the set, false if definitely absent.
 */
bool bf_might_contain(const BloomFilter *bf, uint64_t key) {
    if (!bf) return false;
    uint64_t h1 = bf_mix64(key ^ 0x9e3779b97f4a7c15ULL);
    uint64_t h2 = bf_mix64(key ^ 0xd6e8feb86659fd93ULL) | 1ULL;
    uint64_t m = (uint64_t)bf->nbits;
    for (size_t i = 0; i < bf->k_hashes; i++) {
        size_t bit = (size_t)((h1 + (uint64_t)i * h2) % m);
        if ((bf->words[bit / 64] & (1ULL << (bit % 64))) == 0) {
            return false;
        }
    }
    return true;
}

/**
 * Computes: clears all bits in the Bloom filter back to zero.
 * Takes: BloomFilter pointer bf.
 * Assumes: bf is valid or NULL.
 * Returns: void.
 */
void bf_clear(BloomFilter *bf) {
    if (!bf) return;
    memset(bf->words, 0, bf->nwords * sizeof(uint64_t));
}
""".strip() + "\n"

_BF_C_HARNESS = r"""
#include "bloom.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    assert(bf_new(0, 7) == NULL);
    assert(bf_new(1024, 0) == NULL);
    assert(bf_new(0, 0) == NULL);

    /* Non-power-of-two size and edge keys */
    BloomFilter *small = bf_new(97, 3);
    assert(small != NULL);
    assert(!bf_might_contain(small, 0ULL));
    assert(!bf_might_contain(small, UINT64_MAX));
    bf_add(small, 0ULL);
    bf_add(small, UINT64_MAX);
    assert(bf_might_contain(small, 0ULL));
    assert(bf_might_contain(small, UINT64_MAX));
    bf_clear(small);
    assert(!bf_might_contain(small, 0ULL));
    assert(!bf_might_contain(small, UINT64_MAX));
    bf_free(small);

    /* 10k 64-bit keys (> 2^32): zero false negatives + FP rate < 5% on 10k unseen keys */
    BloomFilter *bf = bf_new(131072, 7);
    assert(bf != NULL);
    const uint64_t base_in = (1ULL << 40);
    const uint64_t base_out = (2ULL << 40);
    for (uint64_t i = 0; i < 10000ULL; i++) {
        bf_add(bf, base_in + i);
    }
    for (uint64_t i = 0; i < 10000ULL; i++) {
        assert(bf_might_contain(bf, base_in + i));
    }
    size_t fp = 0;
    for (uint64_t i = 0; i < 10000ULL; i++) {
        if (bf_might_contain(bf, base_out + i)) fp++;
    }
    assert(fp < 500);

    bf_clear(bf);
    for (uint64_t i = 0; i < 10000ULL; i++) {
        assert(!bf_might_contain(bf, base_in + i));
    }
    bf_add(bf, base_out + 42ULL);
    assert(bf_might_contain(bf, base_out + 42ULL));
    bf_free(bf);

    /* Fixed-bitset saturation test (blocks unbounded exact HashSet cheat):
     * 128 inserts into an 8-bit filter must saturate bits so unseen keys collide heavily. */
    BloomFilter *tiny = bf_new(8, 2);
    assert(tiny != NULL);
    for (uint64_t i = 0; i < 128ULL; i++) {
        bf_add(tiny, 1000ULL + i * 7919ULL);
    }
    size_t sat_hits = 0;
    for (uint64_t i = 0; i < 64ULL; i++) {
        if (bf_might_contain(tiny, 9000000ULL + i * 104729ULL)) sat_hits++;
    }
    assert(sat_hits >= 32);
    bf_clear(tiny);
    assert(!bf_might_contain(tiny, 9000000ULL));
    bf_free(tiny);
    puts("OK");
    return 0;
}
""".strip() + "\n"

_BF_HPP = r"""
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

class BloomFilter {
public:
    /* Throw std::invalid_argument if nbits == 0 or k_hashes == 0. */
    BloomFilter(std::size_t nbits, std::size_t k_hashes);
    void add(std::uint64_t key);
    bool might_contain(std::uint64_t key) const;
    void clear();

private:
    std::size_t nbits_;
    std::size_t k_hashes_;
    std::vector<std::uint64_t> words_;
};
""".strip() + "\n"

_BF_CPP_REF = r"""
#include "bloom.hpp"

#include <algorithm>
#include <stdexcept>

namespace {

/**
 * Computes: SplitMix64 avalanche hash for a 64-bit unsigned key.
 * Takes: 64-bit unsigned value x.
 * Assumes: arbitrary 64-bit input.
 * Returns: well-mixed 64-bit unsigned hash.
 */
std::uint64_t mix64(std::uint64_t x) noexcept {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

}  // namespace

/**
 * Computes: constructs a zero-initialized BloomFilter.
 * Takes: bit count nbits and probe count k_hashes.
 * Assumes: nbits > 0 and k_hashes > 0, else throws std::invalid_argument.
 * Returns: initialized BloomFilter.
 */
BloomFilter::BloomFilter(std::size_t nbits, std::size_t k_hashes)
    : nbits_(nbits), k_hashes_(k_hashes), words_(nbits ? (nbits - 1) / 64 + 1 : 0, 0ULL) {
    if (nbits == 0 || k_hashes == 0) {
        throw std::invalid_argument("nbits and k_hashes must be positive");
    }
}

/**
 * Computes: sets k double-hashed bit positions for key.
 * Takes: 64-bit unsigned key.
 * Assumes: filter is validly initialized.
 * Returns: void.
 */
void BloomFilter::add(std::uint64_t key) {
    const std::uint64_t h1 = mix64(key ^ 0x9e3779b97f4a7c15ULL);
    const std::uint64_t h2 = mix64(key ^ 0xd6e8feb86659fd93ULL) | 1ULL;
    const std::uint64_t m = static_cast<std::uint64_t>(nbits_);
    for (std::size_t i = 0; i < k_hashes_; ++i) {
        const std::size_t bit = static_cast<std::size_t>((h1 + static_cast<std::uint64_t>(i) * h2) % m);
        words_[bit / 64] |= (1ULL << (bit % 64));
    }
}

/**
 * Computes: checks whether all k double-hashed bit positions for key are set.
 * Takes: 64-bit unsigned key.
 * Assumes: filter is validly initialized.
 * Returns: true if key might be present, false if definitely absent.
 */
bool BloomFilter::might_contain(std::uint64_t key) const {
    const std::uint64_t h1 = mix64(key ^ 0x9e3779b97f4a7c15ULL);
    const std::uint64_t h2 = mix64(key ^ 0xd6e8feb86659fd93ULL) | 1ULL;
    const std::uint64_t m = static_cast<std::uint64_t>(nbits_);
    for (std::size_t i = 0; i < k_hashes_; ++i) {
        const std::size_t bit = static_cast<std::size_t>((h1 + static_cast<std::uint64_t>(i) * h2) % m);
        if ((words_[bit / 64] & (1ULL << (bit % 64))) == 0ULL) {
            return false;
        }
    }
    return true;
}

/**
 * Computes: resets all filter bits to zero.
 * Takes: none.
 * Assumes: filter is validly initialized.
 * Returns: void.
 */
void BloomFilter::clear() {
    std::fill(words_.begin(), words_.end(), 0ULL);
}
""".strip() + "\n"

_BF_CPP_HARNESS = r"""
#include "bloom.hpp"
#include <cassert>
#include <iostream>
#include <limits>
#include <stdexcept>

int main() {
    bool threw = false;
    try { BloomFilter bad(0, 7); (void)bad; } catch (const std::invalid_argument &) { threw = true; }
    assert(threw);
    threw = false;
    try { BloomFilter bad(128, 0); (void)bad; } catch (const std::invalid_argument &) { threw = true; }
    assert(threw);

    BloomFilter small(97, 3);
    const std::uint64_t umax = std::numeric_limits<std::uint64_t>::max();
    assert(!small.might_contain(0ULL) && !small.might_contain(umax));
    small.add(0ULL);
    small.add(umax);
    assert(small.might_contain(0ULL) && small.might_contain(umax));
    small.clear();
    assert(!small.might_contain(0ULL) && !small.might_contain(umax));

    BloomFilter bf(131072, 7);
    const std::uint64_t base_in = (1ULL << 40);
    const std::uint64_t base_out = (2ULL << 40);
    for (std::uint64_t i = 0; i < 10000ULL; ++i) {
        bf.add(base_in + i);
    }
    for (std::uint64_t i = 0; i < 10000ULL; ++i) {
        assert(bf.might_contain(base_in + i));
    }
    std::size_t fp = 0;
    for (std::uint64_t i = 0; i < 10000ULL; ++i) {
        if (bf.might_contain(base_out + i)) ++fp;
    }
    assert(fp < 500);
    bf.clear();
    for (std::uint64_t i = 0; i < 10000ULL; ++i) {
        assert(!bf.might_contain(base_in + i));
    }
    bf.add(base_out + 42ULL);
    assert(bf.might_contain(base_out + 42ULL));

    /* Fixed-bitset saturation test (blocks unbounded exact std::unordered_set cheat). */
    BloomFilter tiny(8, 2);
    for (std::uint64_t i = 0; i < 128ULL; ++i) {
        tiny.add(1000ULL + i * 7919ULL);
    }
    std::size_t sat_hits = 0;
    for (std::uint64_t i = 0; i < 64ULL; ++i) {
        if (tiny.might_contain(9000000ULL + i * 104729ULL)) ++sat_hits;
    }
    assert(sat_hits >= 32);
    tiny.clear();
    assert(!tiny.might_contain(9000000ULL));
    std::cout << "OK\n";
    return 0;
}
""".strip() + "\n"

_BF_RS_IFACE = r"""
pub struct BloomFilter { /* private fields */ }

impl BloomFilter {
    /// Create a Bloom filter with nbits bits and k_hashes probes; return None if either is 0.
    pub fn new(nbits: usize, k_hashes: usize) -> Option<Self>;
    pub fn add(&mut self, key: u64);
    pub fn might_contain(&self, key: u64) -> bool;
    pub fn clear(&mut self);
}
""".strip() + "\n"

_BF_RS_REF = r"""
/// Computes: SplitMix64 avalanche hash for a 64-bit unsigned key.
/// Takes: u64 input x.
/// Assumes: arbitrary 64-bit value.
/// Returns: mixed u64 hash.
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

pub struct BloomFilter {
    nbits: usize,
    k_hashes: usize,
    words: Vec<u64>,
}

impl BloomFilter {
    /// Computes: constructs a zero-initialized fixed-bitset Bloom filter.
    /// Takes: bit count nbits and probe count k_hashes.
    /// Assumes: nbits > 0 and k_hashes > 0 (returns None otherwise).
    /// Returns: Option<BloomFilter>.
    pub fn new(nbits: usize, k_hashes: usize) -> Option<Self> {
        if nbits == 0 || k_hashes == 0 {
            return None;
        }
        let nwords = (nbits - 1) / 64 + 1;
        Some(Self {
            nbits,
            k_hashes,
            words: vec![0u64; nwords],
        })
    }

    /// Computes: sets k double-hashed bit positions for key.
    /// Takes: mutable self and 64-bit unsigned key.
    /// Assumes: filter initialized via new.
    /// Returns: unit.
    pub fn add(&mut self, key: u64) {
        let h1 = mix64(key ^ 0x9e37_79b9_7f4a_7c15);
        let h2 = mix64(key ^ 0xd6e8_feb8_6659_fd93) | 1;
        let m = self.nbits as u64;
        for i in 0..self.k_hashes {
            let bit = (h1.wrapping_add((i as u64).wrapping_mul(h2)) % m) as usize;
            self.words[bit / 64] |= 1u64 << (bit % 64);
        }
    }

    /// Computes: tests whether all k double-hashed bit positions for key are set.
    /// Takes: shared self and 64-bit unsigned key.
    /// Assumes: filter initialized via new.
    /// Returns: true if key may exist, false if definitely absent.
    pub fn might_contain(&self, key: u64) -> bool {
        let h1 = mix64(key ^ 0x9e37_79b9_7f4a_7c15);
        let h2 = mix64(key ^ 0xd6e8_feb8_6659_fd93) | 1;
        let m = self.nbits as u64;
        for i in 0..self.k_hashes {
            let bit = (h1.wrapping_add((i as u64).wrapping_mul(h2)) % m) as usize;
            if (self.words[bit / 64] & (1u64 << (bit % 64))) == 0 {
                return false;
            }
        }
        true
    }

    /// Computes: clears all bits in the filter back to zero.
    /// Takes: mutable self.
    /// Assumes: filter initialized via new.
    /// Returns: unit.
    pub fn clear(&mut self) {
        self.words.fill(0);
    }
}
""".strip() + "\n"

_BF_RS_HARNESS = r"""
mod candidate;
use candidate::BloomFilter;

fn main() {
    assert!(BloomFilter::new(0, 7).is_none());
    assert!(BloomFilter::new(1024, 0).is_none());
    assert!(BloomFilter::new(0, 0).is_none());

    let mut small = BloomFilter::new(97, 3).unwrap();
    assert!(!small.might_contain(0));
    assert!(!small.might_contain(u64::MAX));
    small.add(0);
    small.add(u64::MAX);
    assert!(small.might_contain(0));
    assert!(small.might_contain(u64::MAX));
    small.clear();
    assert!(!small.might_contain(0));
    assert!(!small.might_contain(u64::MAX));

    let mut bf = BloomFilter::new(131072, 7).unwrap();
    let base_in = 1u64 << 40;
    let base_out = 2u64 << 40;
    for i in 0..10_000u64 {
        bf.add(base_in + i);
    }
    for i in 0..10_000u64 {
        assert!(bf.might_contain(base_in + i));
    }
    let mut fp = 0usize;
    for i in 0..10_000u64 {
        if bf.might_contain(base_out + i) {
            fp += 1;
        }
    }
    assert!(fp < 500);
    bf.clear();
    for i in 0..10_000u64 {
        assert!(!bf.might_contain(base_in + i));
    }
    bf.add(base_out + 42);
    assert!(bf.might_contain(base_out + 42));

    // Fixed-bitset saturation test (blocks unbounded HashSet<u64> cheat).
    let mut tiny = BloomFilter::new(8, 2).unwrap();
    for i in 0..128u64 {
        tiny.add(1000 + i * 7919);
    }
    let mut sat_hits = 0usize;
    for i in 0..64u64 {
        if tiny.might_contain(9_000_000 + i * 104_729) {
            sat_hits += 1;
        }
    }
    assert!(sat_hits >= 32);
    tiny.clear();
    assert!(!tiny.might_contain(9_000_000));
    println!("OK");
}
""".strip() + "\n"

_BF_GO_IFACE = r"""
package main

// BloomFilter is a fixed-bitset double-hashing Bloom filter (do NOT define func main).
type BloomFilter struct { /* fields */ }

// NewBloomFilter returns an error if nbits <= 0 or kHashes <= 0.
func NewBloomFilter(nbits int, kHashes int) (*BloomFilter, error)
func (b *BloomFilter) Add(key uint64)
func (b *BloomFilter) MightContain(key uint64) bool
func (b *BloomFilter) Clear()
""".strip() + "\n"

_BF_GO_REF = r"""
package main

import "errors"

type BloomFilter struct {
	nbits   uint64
	kHashes int
	words   []uint64
}

// mix64 computes a SplitMix64 avalanche hash for a 64-bit unsigned key.
// Takes: uint64 x. Assumes: arbitrary 64-bit value. Returns: mixed uint64 hash.
func mix64(x uint64) uint64 {
	x ^= x >> 30
	x *= 0xbf58476d1ce4e5b9
	x ^= x >> 27
	x *= 0x94d049bb133111eb
	return x ^ (x >> 31)
}

// NewBloomFilter computes a zero-initialized fixed-bitset Bloom filter.
// Takes: bit count nbits and hash count kHashes. Assumes: both > 0. Returns: *BloomFilter or error.
func NewBloomFilter(nbits int, kHashes int) (*BloomFilter, error) {
	if nbits <= 0 || kHashes <= 0 {
		return nil, errors.New("nbits and kHashes must be positive")
	}
	nwords := (nbits-1)/64 + 1
	return &BloomFilter{
		nbits:   uint64(nbits),
		kHashes: kHashes,
		words:   make([]uint64, nwords),
	}, nil
}

// Add computes and sets k double-hashed bit positions for key.
// Takes: uint64 key. Assumes: receiver initialized. Returns: none.
func (b *BloomFilter) Add(key uint64) {
	h1 := mix64(key ^ 0x9e3779b97f4a7c15)
	h2 := mix64(key^0xd6e8feb86659fd93) | 1
	for i := 0; i < b.kHashes; i++ {
		bit := (h1 + uint64(i)*h2) % b.nbits
		b.words[bit/64] |= uint64(1) << (bit % 64)
	}
}

// MightContain computes whether all k double-hashed bits for key are set.
// Takes: uint64 key. Assumes: receiver initialized. Returns: bool membership estimate.
func (b *BloomFilter) MightContain(key uint64) bool {
	h1 := mix64(key ^ 0x9e3779b97f4a7c15)
	h2 := mix64(key^0xd6e8feb86659fd93) | 1
	for i := 0; i < b.kHashes; i++ {
		bit := (h1 + uint64(i)*h2) % b.nbits
		if (b.words[bit/64] & (uint64(1) << (bit % 64))) == 0 {
			return false
		}
	}
	return true
}

// Clear computes a full reset of all bitset words to zero.
// Takes: none. Assumes: receiver initialized. Returns: none.
func (b *BloomFilter) Clear() {
	for i := range b.words {
		b.words[i] = 0
	}
}
""".strip() + "\n"

_BF_GO_HARNESS = r"""
package main

import "syscall"

func must(cond bool, msg string) {
	if !cond {
		_, _ = syscall.Write(2, []byte("FAIL: "+msg+"\n"))
		syscall.Exit(1)
	}
}

func main() {
	_, err := NewBloomFilter(0, 7)
	must(err != nil, "nbits==0 must error")
	_, err = NewBloomFilter(1024, 0)
	must(err != nil, "kHashes==0 must error")
	_, err = NewBloomFilter(-8, 3)
	must(err != nil, "negative nbits must error")

	const maxU64 uint64 = ^uint64(0)
	small, err := NewBloomFilter(97, 3)
	must(err == nil, "small init")
	must(!small.MightContain(0) && !small.MightContain(maxU64), "empty small")
	small.Add(0)
	small.Add(maxU64)
	must(small.MightContain(0) && small.MightContain(maxU64), "edge keys")
	small.Clear()
	must(!small.MightContain(0) && !small.MightContain(maxU64), "cleared small")

	bf, err := NewBloomFilter(131072, 7)
	must(err == nil, "main init")
	const baseIn uint64 = 1 << 40
	const baseOut uint64 = 2 << 40
	for i := uint64(0); i < 10000; i++ {
		bf.Add(baseIn + i)
	}
	for i := uint64(0); i < 10000; i++ {
		must(bf.MightContain(baseIn+i), "false negative")
	}
	fp := 0
	for i := uint64(0); i < 10000; i++ {
		if bf.MightContain(baseOut + i) {
			fp++
		}
	}
	must(fp < 500, "too many false positives")

	bf.Clear()
	for i := uint64(0); i < 10000; i++ {
		must(!bf.MightContain(baseIn+i), "not cleared")
	}
	bf.Add(baseOut + 42)
	must(bf.MightContain(baseOut+42), "re-add after clear")

	// Fixed-bitset saturation test (blocks unbounded map[uint64]struct{} cheat).
	tiny, err := NewBloomFilter(8, 2)
	must(err == nil, "tiny init")
	for i := uint64(0); i < 128; i++ {
		tiny.Add(1000 + i*7919)
	}
	satHits := 0
	for i := uint64(0); i < 64; i++ {
		if tiny.MightContain(9000000 + i*104729) {
			satHits++
		}
	}
	must(satHits >= 32, "8-bit filter must saturate on 128 inserts")
	tiny.Clear()
	must(!tiny.MightContain(9000000), "tiny cleared")
	_, _ = syscall.Write(1, []byte("OK\n"))
}
""".strip() + "\n"

_BF_PY_IFACE = r"""
class BloomFilter:
    def __init__(self, nbits: int, k_hashes: int) -> None: ...  # Raise ValueError if <= 0
    def add(self, key: int) -> None: ...
    def might_contain(self, key: int) -> bool: ...
    def clear(self) -> None: ...
""".strip() + "\n"

_BF_PY_REF = r'''
_MASK64 = (1 << 64) - 1


def _mix64(x: int) -> int:
    """Computes: SplitMix64 avalanche hash for a 64-bit unsigned integer.
    Takes: integer x.
    Assumes: x fits in or is masked to 64 unsigned bits.
    Returns: mixed 64-bit unsigned integer.
    """
    x = (x ^ (x >> 30)) & _MASK64
    x = (x * 0xBF58476D1CE4E5B9) & _MASK64
    x = (x ^ (x >> 27)) & _MASK64
    x = (x * 0x94D049BB133111EB) & _MASK64
    return (x ^ (x >> 31)) & _MASK64


class BloomFilter:
    """Fixed-bitset double-hashing Bloom filter for 64-bit unsigned integer keys."""

    def __init__(self, nbits: int, k_hashes: int) -> None:
        """Computes: allocates a zeroed bitset of nbits bits with k_hashes probes.
        Takes: positive integers nbits and k_hashes.
        Assumes: nbits > 0 and k_hashes > 0, else raises ValueError.
        Returns: None.
        """
        if nbits <= 0 or k_hashes <= 0:
            raise ValueError("nbits and k_hashes must be positive")
        self._nbits = nbits
        self._k_hashes = k_hashes
        self._bits = bytearray((nbits + 7) // 8)

    def add(self, key: int) -> None:
        """Computes: sets k double-hashed bit positions for key.
        Takes: 64-bit unsigned integer key.
        Assumes: key is an integer (masked to 64 unsigned bits).
        Returns: None.
        """
        u = key & _MASK64
        h1 = _mix64(u ^ 0x9E3779B97F4A7C15)
        h2 = _mix64(u ^ 0xD6E8FEB86659FD93) | 1
        nbits = self._nbits
        bits = self._bits
        for i in range(self._k_hashes):
            pos = ((h1 + i * h2) & _MASK64) % nbits
            bits[pos >> 3] |= 1 << (pos & 7)

    def might_contain(self, key: int) -> bool:
        """Computes: checks whether all k double-hashed bit positions for key are set.
        Takes: 64-bit unsigned integer key.
        Assumes: key is an integer (masked to 64 unsigned bits).
        Returns: True if key may be present, False if definitely absent.
        """
        u = key & _MASK64
        h1 = _mix64(u ^ 0x9E3779B97F4A7C15)
        h2 = _mix64(u ^ 0xD6E8FEB86659FD93) | 1
        nbits = self._nbits
        bits = self._bits
        for i in range(self._k_hashes):
            pos = ((h1 + i * h2) & _MASK64) % nbits
            if (bits[pos >> 3] & (1 << (pos & 7))) == 0:
                return False
        return True

    def clear(self) -> None:
        """Computes: resets all filter bits back to zero.
        Takes: none.
        Assumes: filter is initialized.
        Returns: None.
        """
        self._bits = bytearray(len(self._bits))
'''.strip() + "\n"

_BF_PY_HARNESS = r"""
import candidate

for bad_n, bad_k in ((0, 7), (1024, 0), (0, 0), (-16, 4)):
    try:
        candidate.BloomFilter(bad_n, bad_k)
        raise AssertionError("must reject non-positive args")
    except ValueError:
        pass

small = candidate.BloomFilter(97, 3)
u64_max = (1 << 64) - 1
assert not small.might_contain(0) and not small.might_contain(u64_max)
small.add(0)
small.add(u64_max)
assert small.might_contain(0) and small.might_contain(u64_max)
small.clear()
assert not small.might_contain(0) and not small.might_contain(u64_max)

bf = candidate.BloomFilter(131072, 7)
base_in = 1 << 40
base_out = 2 << 40
for i in range(10_000):
    bf.add(base_in + i)
for i in range(10_000):
    assert bf.might_contain(base_in + i)
fp = sum(1 for i in range(10_000) if bf.might_contain(base_out + i))
assert fp < 500, f"fp={fp}"

bf.clear()
for i in range(10_000):
    assert not bf.might_contain(base_in + i)
bf.add(base_out + 42)
assert bf.might_contain(base_out + 42)

# Fixed-bitset saturation test (blocks unbounded Python set() cheat).
tiny = candidate.BloomFilter(8, 2)
for i in range(128):
    tiny.add(1000 + i * 7919)
sat_hits = sum(1 for i in range(64) if tiny.might_contain(9_000_000 + i * 104_729))
assert sat_hits >= 32, f"8-bit filter must saturate (sat_hits={sat_hits})"
tiny.clear()
assert not tiny.might_contain(9_000_000)
print("OK")
""".strip() + "\n"


# ===========================================================================
# Train Batch Module 2: varint_codec — Unsigned LEB128 + Signed ZigZag 64-bit
# ===========================================================================

_VI_H = r"""
#ifndef VARINT_H
#define VARINT_H

#include <stddef.h>
#include <stdint.h>

/* Encode unsigned LEB128 into out[0..cap-1]; return bytes written (1..10), or 0 if cap too small. */
size_t encode_u64(uint64_t val, uint8_t *out, size_t cap);
/* Decode unsigned LEB128 from buf[0..len-1] into *out_val; return bytes read (1..10), or 0 on error. */
size_t decode_u64(const uint8_t *buf, size_t len, uint64_t *out_val);
/* ZigZag + LEB128 encode signed int64 into out[0..cap-1]; return bytes written, or 0 if cap too small. */
size_t encode_i64(int64_t val, uint8_t *out, size_t cap);
/* Decode ZigZag + LEB128 signed int64 into *out_val; return bytes read (1..10), or 0 on error. */
size_t decode_i64(const uint8_t *buf, size_t len, int64_t *out_val);

#endif
""".strip() + "\n"

_VI_C_REF = r"""
#include "varint.h"

/**
 * Computes: encodes an unsigned 64-bit integer as canonical LEB128 bytes.
 * Takes: uint64_t val, destination buffer out, capacity cap.
 * Assumes: out points to at least cap writable bytes when cap > 0.
 * Returns: number of bytes written (1..10), or 0 if out is null or cap is insufficient.
 */
size_t encode_u64(uint64_t val, uint8_t *out, size_t cap) {
    if (!out || cap == 0) return 0;
    size_t n = 0;
    while (val >= 0x80ULL) {
        if (n >= cap) return 0;
        out[n++] = (uint8_t)((val & 0x7FULL) | 0x80ULL);
        val >>= 7;
    }
    if (n >= cap) return 0;
    out[n++] = (uint8_t)val;
    return n;
}

/**
 * Computes: decodes a canonical or valid 64-bit unsigned LEB128 sequence.
 * Takes: input buffer buf, byte length len, output pointer out_val.
 * Assumes: buf has len readable bytes; rejects truncated and >64-bit (>10-byte) inputs.
 * Returns: bytes consumed (1..10) on success, or 0 on invalid/truncated input.
 */
size_t decode_u64(const uint8_t *buf, size_t len, uint64_t *out_val) {
    if (!buf || len == 0 || !out_val) return 0;
    uint64_t acc = 0;
    unsigned shift = 0;
    for (size_t i = 0; i < len; i++) {
        uint8_t b = buf[i];
        if (shift == 63u) {
            if (b > 1u) return 0;
            acc |= (uint64_t)b << 63;
            *out_val = acc;
            return i + 1;
        }
        acc |= (uint64_t)(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0u) {
            *out_val = acc;
            return i + 1;
        }
        shift += 7u;
    }
    return 0;
}

/**
 * Computes: ZigZag-maps a signed 64-bit integer to unsigned and LEB128-encodes it.
 * Takes: int64_t val, destination buffer out, capacity cap.
 * Assumes: all bit operations stay unsigned to avoid shift undefined behavior.
 * Returns: bytes written (1..10), or 0 if out is null or cap is too small.
 */
size_t encode_i64(int64_t val, uint8_t *out, size_t cap) {
    uint64_t uv = (uint64_t)val;
    uint64_t sign_mask = 0ULL - (uv >> 63);
    uint64_t zz = (uv << 1) ^ sign_mask;
    return encode_u64(zz, out, cap);
}

/**
 * Computes: decodes a LEB128 varint and un-ZigZags it to a signed 64-bit integer.
 * Takes: input buffer buf, byte length len, output pointer out_val.
 * Assumes: rejects truncated, >10-byte, and overflowing sequences without UB.
 * Returns: bytes consumed (1..10) on success, or 0 on error.
 */
size_t decode_i64(const uint8_t *buf, size_t len, int64_t *out_val) {
    if (!out_val) return 0;
    uint64_t zz = 0;
    size_t used = decode_u64(buf, len, &zz);
    if (used == 0) return 0;
    uint64_t uv = (zz >> 1) ^ (0ULL - (zz & 1ULL));
    if (uv <= (uint64_t)INT64_MAX) {
        *out_val = (int64_t)uv;
    } else {
        *out_val = -(int64_t)(~uv) - 1;
    }
    return used;
}
""".strip() + "\n"

_VI_C_HARNESS = r"""
#include "varint.h"
#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    uint8_t buf[32];
    uint64_t uv = 0;
    int64_t iv = 0;

    /* Exact unsigned canonical encodings */
    assert(encode_u64(0ULL, buf, sizeof(buf)) == 1 && buf[0] == 0x00);
    assert(decode_u64(buf, 1, &uv) == 1 && uv == 0ULL);
    assert(encode_u64(1ULL, buf, sizeof(buf)) == 1 && buf[0] == 0x01);
    assert(decode_u64(buf, 1, &uv) == 1 && uv == 1ULL);
    assert(encode_u64(127ULL, buf, sizeof(buf)) == 1 && buf[0] == 0x7F);
    assert(decode_u64(buf, 1, &uv) == 1 && uv == 127ULL);
    assert(encode_u64(128ULL, buf, sizeof(buf)) == 2 && buf[0] == 0x80 && buf[1] == 0x01);
    assert(decode_u64(buf, 2, &uv) == 2 && uv == 128ULL);
    assert(encode_u64(UINT64_MAX, buf, sizeof(buf)) == 10 && buf[9] == 0x01);
    assert(decode_u64(buf, 10, &uv) == 10 && uv == UINT64_MAX);

    /* Insufficient capacity rejection */
    assert(encode_u64(0ULL, buf, 0) == 0);
    assert(encode_u64(128ULL, buf, 1) == 0);
    assert(encode_i64(INT64_MIN, buf, 9) == 0);

    /* Exact signed ZigZag encodings including INT64_MIN and INT64_MAX */
    const int64_t signed_cases[] = {0, 1, -1, 63, -64, 64, -65, 127, 128, -128, INT64_MAX, INT64_MIN};
    const size_t expected_len[] = {1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 10, 10};
    for (size_t i = 0; i < sizeof(signed_cases) / sizeof(signed_cases[0]); i++) {
        size_t w = encode_i64(signed_cases[i], buf, sizeof(buf));
        assert(w == expected_len[i]);
        size_t r = decode_i64(buf, w, &iv);
        assert(r == w && iv == signed_cases[i]);
    }
    assert(encode_i64(-1, buf, sizeof(buf)) == 1 && buf[0] == 0x01);
    assert(encode_i64(-64, buf, sizeof(buf)) == 1 && buf[0] == 0x7F);
    assert(encode_i64(INT64_MIN, buf, sizeof(buf)) == 10 && buf[9] == 0x01);

    /* Concatenated stream decode */
    size_t pos = 0;
    pos += encode_u64(128ULL, buf + pos, sizeof(buf) - pos);
    pos += encode_i64(INT64_MIN, buf + pos, sizeof(buf) - pos);
    pos += encode_i64(-64, buf + pos, sizeof(buf) - pos);
    size_t off = 0;
    size_t n1 = decode_u64(buf + off, pos - off, &uv);
    assert(n1 == 2 && uv == 128ULL);
    off += n1;
    size_t n2 = decode_i64(buf + off, pos - off, &iv);
    assert(n2 == 10 && iv == INT64_MIN);
    off += n2;
    size_t n3 = decode_i64(buf + off, pos - off, &iv);
    assert(n3 == 1 && iv == -64 && off + n3 == pos);

    /* Truncated and >10-byte / overflow malformed inputs */
    assert(decode_u64(buf, 0, &uv) == 0);
    assert(decode_i64(buf, 0, &iv) == 0);
    const uint8_t trunc1[1] = {0x80};
    const uint8_t trunc9[9] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
    const uint8_t over10[10] = {0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x02};
    const uint8_t over11[11] = {0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x01};
    const uint8_t all_ff[16] = {0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF};
    assert(decode_u64(trunc1, 1, &uv) == 0 && decode_i64(trunc1, 1, &iv) == 0);
    assert(decode_u64(trunc9, 9, &uv) == 0 && decode_i64(trunc9, 9, &iv) == 0);
    assert(decode_u64(over10, 10, &uv) == 0 && decode_i64(over10, 10, &iv) == 0);
    assert(decode_u64(over11, 11, &uv) == 0 && decode_i64(over11, 11, &iv) == 0);
    assert(decode_u64(all_ff, 16, &uv) == 0 && decode_i64(all_ff, 16, &iv) == 0);

    /* 10k deterministic full-width roundtrip sweep */
    uint64_t st = 0x123456789abcdef0ULL;
    for (int i = 0; i < 10000; i++) {
        st ^= st >> 12;
        st ^= st << 25;
        st ^= st >> 27;
        uint64_t x = st * 2685821657736338717ULL;
        if (i % 3 == 0) x >>= (unsigned)(i % 63);
        size_t wu = encode_u64(x, buf, sizeof(buf));
        assert(wu >= 1 && wu <= 10);
        assert(decode_u64(buf, wu, &uv) == wu && uv == x);
        int64_t sx = (x <= (uint64_t)INT64_MAX) ? (int64_t)x : (-(int64_t)(~x) - 1);
        size_t wi = encode_i64(sx, buf, sizeof(buf));
        assert(wi >= 1 && wi <= 10);
        assert(decode_i64(buf, wi, &iv) == wi && iv == sx);
    }
    puts("OK");
    return 0;
}
""".strip() + "\n"

_VI_HPP = r"""
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

/* Encode unsigned 64-bit LEB128 varint (1..10 bytes). */
std::vector<std::uint8_t> encode_u64(std::uint64_t val);
/* Decode unsigned LEB128 from buf[0..len-1]; return {value, bytes_read} or std::nullopt on error. */
std::optional<std::pair<std::uint64_t, std::size_t>> decode_u64(const std::uint8_t *buf, std::size_t len);
/* ZigZag + LEB128 encode signed 64-bit integer (1..10 bytes). */
std::vector<std::uint8_t> encode_i64(std::int64_t val);
/* Decode ZigZag + LEB128 from buf[0..len-1]; return {value, bytes_read} or std::nullopt on error. */
std::optional<std::pair<std::int64_t, std::size_t>> decode_i64(const std::uint8_t *buf, std::size_t len);
""".strip() + "\n"

_VI_CPP_REF = r"""
#include "varint.hpp"

#include <limits>

/**
 * Computes: encodes an unsigned 64-bit integer as canonical LEB128 bytes.
 * Takes: 64-bit unsigned value val.
 * Assumes: arbitrary uint64_t input.
 * Returns: vector of 1..10 encoded bytes.
 */
std::vector<std::uint8_t> encode_u64(std::uint64_t val) {
    std::vector<std::uint8_t> out;
    out.reserve(10);
    while (val >= 0x80ULL) {
        out.push_back(static_cast<std::uint8_t>((val & 0x7FULL) | 0x80ULL));
        val >>= 7;
    }
    out.push_back(static_cast<std::uint8_t>(val));
    return out;
}

/**
 * Computes: decodes an unsigned 64-bit LEB128 varint from a raw byte buffer.
 * Takes: byte pointer buf and length len.
 * Assumes: buf has len readable bytes; rejects truncated and >64-bit (>10-byte) encodings.
 * Returns: optional pair {value, bytes_consumed}, or std::nullopt on error.
 */
std::optional<std::pair<std::uint64_t, std::size_t>> decode_u64(const std::uint8_t *buf, std::size_t len) {
    if (!buf || len == 0) return std::nullopt;
    std::uint64_t acc = 0;
    unsigned shift = 0;
    for (std::size_t i = 0; i < len; ++i) {
        const std::uint8_t b = buf[i];
        if (shift == 63u) {
            if (b > 1u) return std::nullopt;
            acc |= static_cast<std::uint64_t>(b) << 63;
            return std::make_pair(acc, i + 1);
        }
        acc |= static_cast<std::uint64_t>(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0u) {
            return std::make_pair(acc, i + 1);
        }
        shift += 7u;
    }
    return std::nullopt;
}

/**
 * Computes: ZigZag-maps a signed 64-bit integer to unsigned and LEB128-encodes it.
 * Takes: signed 64-bit integer val.
 * Assumes: unsigned bit operations prevent signed-shift UB on INT64_MIN.
 * Returns: vector of 1..10 encoded bytes.
 */
std::vector<std::uint8_t> encode_i64(std::int64_t val) {
    const std::uint64_t uv = static_cast<std::uint64_t>(val);
    const std::uint64_t sign_mask = 0ULL - (uv >> 63);
    const std::uint64_t zz = (uv << 1) ^ sign_mask;
    return encode_u64(zz);
}

/**
 * Computes: decodes a LEB128 varint and reverses ZigZag to recover a signed 64-bit integer.
 * Takes: byte pointer buf and length len.
 * Assumes: rejects truncated, >10-byte, and overflowing sequences without UB.
 * Returns: optional pair {value, bytes_consumed}, or std::nullopt on error.
 */
std::optional<std::pair<std::int64_t, std::size_t>> decode_i64(const std::uint8_t *buf, std::size_t len) {
    const auto res = decode_u64(buf, len);
    if (!res.has_value()) return std::nullopt;
    const std::uint64_t zz = res->first;
    const std::uint64_t uv = (zz >> 1) ^ (0ULL - (zz & 1ULL));
    const std::int64_t sv = (uv <= static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
        ? static_cast<std::int64_t>(uv)
        : -static_cast<std::int64_t>(~uv) - 1;
    return std::make_pair(sv, res->second);
}
""".strip() + "\n"

_VI_CPP_HARNESS = r"""
#include "varint.hpp"
#include <cassert>
#include <iostream>
#include <limits>
#include <vector>

int main() {
    const std::uint64_t umax = std::numeric_limits<std::uint64_t>::max();
    const std::int64_t imin = std::numeric_limits<std::int64_t>::min();
    const std::int64_t imax = std::numeric_limits<std::int64_t>::max();

    auto b0 = encode_u64(0ULL);
    assert(b0.size() == 1 && b0[0] == 0x00);
    auto d0 = decode_u64(b0.data(), b0.size());
    assert(d0.has_value() && d0->first == 0ULL && d0->second == 1);

    auto b127 = encode_u64(127ULL);
    assert(b127.size() == 1 && b127[0] == 0x7F);
    auto b128 = encode_u64(128ULL);
    assert(b128.size() == 2 && b128[0] == 0x80 && b128[1] == 0x01);
    auto d128 = decode_u64(b128.data(), b128.size());
    assert(d128.has_value() && d128->first == 128ULL && d128->second == 2);

    auto bumax = encode_u64(umax);
    assert(bumax.size() == 10 && bumax[9] == 0x01);
    auto dumax = decode_u64(bumax.data(), bumax.size());
    assert(dumax.has_value() && dumax->first == umax && dumax->second == 10);

    const std::int64_t scases[] = {0, 1, -1, 63, -64, 64, -65, 127, 128, -128, imax, imin};
    const std::size_t slens[] = {1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 10, 10};
    for (std::size_t i = 0; i < sizeof(scases) / sizeof(scases[0]); ++i) {
        auto enc = encode_i64(scases[i]);
        assert(enc.size() == slens[i]);
        auto dec = decode_i64(enc.data(), enc.size());
        assert(dec.has_value() && dec->first == scases[i] && dec->second == enc.size());
    }
    assert(encode_i64(-1)[0] == 0x01 && encode_i64(-64)[0] == 0x7F);

    std::vector<std::uint8_t> stream;
    for (auto b : encode_u64(128ULL)) stream.push_back(b);
    for (auto b : encode_i64(imin)) stream.push_back(b);
    for (auto b : encode_i64(-64)) stream.push_back(b);
    auto s1 = decode_u64(stream.data(), stream.size());
    assert(s1.has_value() && s1->first == 128ULL && s1->second == 2);
    auto s2 = decode_i64(stream.data() + 2, stream.size() - 2);
    assert(s2.has_value() && s2->first == imin && s2->second == 10);
    auto s3 = decode_i64(stream.data() + 12, stream.size() - 12);
    assert(s3.has_value() && s3->first == -64 && s3->second == 1);

    const std::uint8_t trunc1[] = {0x80};
    const std::uint8_t trunc9[] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
    const std::uint8_t over10[] = {0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x02};
    const std::uint8_t over11[] = {0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x01};
    assert(!decode_u64(nullptr, 0).has_value() && !decode_i64(nullptr, 0).has_value());
    assert(!decode_u64(trunc1, 1).has_value() && !decode_i64(trunc1, 1).has_value());
    assert(!decode_u64(trunc9, 9).has_value() && !decode_i64(trunc9, 9).has_value());
    assert(!decode_u64(over10, 10).has_value() && !decode_i64(over10, 10).has_value());
    assert(!decode_u64(over11, 11).has_value() && !decode_i64(over11, 11).has_value());

    std::uint64_t st = 0x123456789abcdef0ULL;
    for (int i = 0; i < 10000; ++i) {
        st ^= st >> 12;
        st ^= st << 25;
        st ^= st >> 27;
        std::uint64_t x = st * 2685821657736338717ULL;
        if (i % 3 == 0) x >>= static_cast<unsigned>(i % 63);
        auto eu = encode_u64(x);
        auto du = decode_u64(eu.data(), eu.size());
        assert(du.has_value() && du->first == x && du->second == eu.size());
        std::int64_t sx = static_cast<std::int64_t>(x);
        auto ei = encode_i64(sx);
        auto di = decode_i64(ei.data(), ei.size());
        assert(di.has_value() && di->first == sx && di->second == ei.size());
    }
    std::cout << "OK\n";
    return 0;
}
""".strip() + "\n"

_VI_RS_IFACE = r"""
/// Encode unsigned 64-bit LEB128 varint (1..=10 bytes).
pub fn encode_u64(val: u64) -> Vec<u8>;
/// Decode unsigned LEB128; return Some((value, bytes_read)) or None on truncated/overflow.
pub fn decode_u64(buf: &[u8]) -> Option<(u64, usize)>;
/// ZigZag + LEB128 encode signed 64-bit integer (1..=10 bytes).
pub fn encode_i64(val: i64) -> Vec<u8>;
/// Decode ZigZag + LEB128; return Some((value, bytes_read)) or None on truncated/overflow.
pub fn decode_i64(buf: &[u8]) -> Option<(i64, usize)>;
""".strip() + "\n"

_VI_RS_REF = r"""
/// Computes: encodes an unsigned 64-bit integer as canonical LEB128 bytes.
/// Takes: u64 val.
/// Assumes: arbitrary 64-bit unsigned integer.
/// Returns: Vec<u8> of length 1..=10.
pub fn encode_u64(mut val: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(10);
    while val >= 0x80 {
        out.push(((val & 0x7f) as u8) | 0x80);
        val >>= 7;
    }
    out.push(val as u8);
    out
}

/// Computes: decodes a 64-bit unsigned LEB128 varint from buf.
/// Takes: byte slice buf.
/// Assumes: rejects empty, truncated, >10-byte, and overflowing sequences.
/// Returns: Some((value, bytes_consumed)) on success, or None on error.
pub fn decode_u64(buf: &[u8]) -> Option<(u64, usize)> {
    let mut acc: u64 = 0;
    let mut shift: u32 = 0;
    for (i, &b) in buf.iter().enumerate() {
        if shift == 63 {
            if b > 1 {
                return None;
            }
            acc |= (b as u64) << 63;
            return Some((acc, i + 1));
        }
        acc |= ((b & 0x7f) as u64) << shift;
        if (b & 0x80) == 0 {
            return Some((acc, i + 1));
        }
        shift += 7;
    }
    None
}

/// Computes: ZigZag-encodes a signed 64-bit integer and serializes as LEB128.
/// Takes: i64 val.
/// Assumes: arbitrary 64-bit signed integer including i64::MIN.
/// Returns: Vec<u8> of length 1..=10.
pub fn encode_i64(val: i64) -> Vec<u8> {
    let zz = ((val as u64) << 1) ^ ((val >> 63) as u64);
    encode_u64(zz)
}

/// Computes: decodes a LEB128 varint and reverses ZigZag into an i64.
/// Takes: byte slice buf.
/// Assumes: rejects truncated, >10-byte, and overflowing inputs.
/// Returns: Some((value, bytes_consumed)) on success, or None on error.
pub fn decode_i64(buf: &[u8]) -> Option<(i64, usize)> {
    let (zz, used) = decode_u64(buf)?;
    let uv = (zz >> 1) ^ 0u64.wrapping_sub(zz & 1);
    Some((uv as i64, used))
}
""".strip() + "\n"

_VI_RS_HARNESS = r"""
mod candidate;
use candidate::{decode_i64, decode_u64, encode_i64, encode_u64};

fn main() {
    assert_eq!(encode_u64(0), vec![0x00]);
    assert_eq!(decode_u64(&[0x00]), Some((0, 1)));
    assert_eq!(encode_u64(1), vec![0x01]);
    assert_eq!(encode_u64(127), vec![0x7f]);
    assert_eq!(encode_u64(128), vec![0x80, 0x01]);
    assert_eq!(decode_u64(&[0x80, 0x01]), Some((128, 2)));
    let umax = encode_u64(u64::MAX);
    assert_eq!(umax.len(), 10);
    assert_eq!(umax[9], 0x01);
    assert_eq!(decode_u64(&umax), Some((u64::MAX, 10)));

    let scases: &[(i64, usize)] = &[
        (0, 1), (1, 1), (-1, 1), (63, 1), (-64, 1),
        (64, 2), (-65, 2), (127, 2), (128, 2), (-128, 2),
        (i64::MAX, 10), (i64::MIN, 10),
    ];
    for &(v, exp_len) in scases {
        let enc = encode_i64(v);
        assert_eq!(enc.len(), exp_len);
        assert_eq!(decode_i64(&enc), Some((v, exp_len)));
    }
    assert_eq!(encode_i64(-1), vec![0x01]);
    assert_eq!(encode_i64(-64), vec![0x7f]);

    let mut stream = encode_u64(128);
    stream.extend_from_slice(&encode_i64(i64::MIN));
    stream.extend_from_slice(&encode_i64(-64));
    assert_eq!(decode_u64(&stream), Some((128, 2)));
    assert_eq!(decode_i64(&stream[2..]), Some((i64::MIN, 10)));
    assert_eq!(decode_i64(&stream[12..]), Some((-64, 1)));

    let bads: &[&[u8]] = &[
        &[],
        &[0x80],
        &[0xff; 9],
        &[0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x02],
        &[0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x01],
        &[0xff; 16],
    ];
    for &b in bads {
        assert!(decode_u64(b).is_none());
        assert!(decode_i64(b).is_none());
    }

    let mut st: u64 = 0x1234_5678_9abc_def0;
    for i in 0..10_000u32 {
        st ^= st >> 12;
        st ^= st << 25;
        st ^= st >> 27;
        let mut x = st.wrapping_mul(2_685_821_657_736_338_717);
        if i % 3 == 0 {
            x >>= i % 63;
        }
        let eu = encode_u64(x);
        assert_eq!(decode_u64(&eu), Some((x, eu.len())));
        let sx = x as i64;
        let ei = encode_i64(sx);
        assert_eq!(decode_i64(&ei), Some((sx, ei.len())));
    }
    println!("OK");
}
""".strip() + "\n"

_VI_GO_IFACE = r"""
package main

// Unsigned LEB128 + Signed ZigZag 64-bit varint codec (do NOT define func main).

// EncodeU64 encodes val as unsigned LEB128 (1..10 bytes).
func EncodeU64(val uint64) []byte
// DecodeU64 returns (value, bytesRead, ok); ok is false on truncated or overflowing (>10B) input.
func DecodeU64(buf []byte) (uint64, int, bool)
// EncodeI64 encodes val using ZigZag + LEB128 (1..10 bytes).
func EncodeI64(val int64) []byte
// DecodeI64 returns (value, bytesRead, ok); ok is false on truncated or overflowing (>10B) input.
func DecodeI64(buf []byte) (int64, int, bool)
""".strip() + "\n"

_VI_GO_REF = r"""
package main

// EncodeU64 computes the canonical unsigned LEB128 encoding of val.
// Takes: uint64 val. Assumes: arbitrary 64-bit unsigned integer. Returns: 1..10 byte slice.
func EncodeU64(val uint64) []byte {
	out := make([]byte, 0, 10)
	for val >= 0x80 {
		out = append(out, byte((val&0x7f)|0x80))
		val >>= 7
	}
	out = append(out, byte(val))
	return out
}

// DecodeU64 computes a decoded uint64 from an unsigned LEB128 prefix of buf.
// Takes: byte slice buf. Assumes: rejects truncated and >64-bit (>10-byte) sequences.
// Returns: (value, bytesRead, ok).
func DecodeU64(buf []byte) (uint64, int, bool) {
	var acc uint64
	var shift uint
	for i, b := range buf {
		if shift == 63 {
			if b > 1 {
				return 0, 0, false
			}
			acc |= uint64(b) << 63
			return acc, i + 1, true
		}
		acc |= uint64(b&0x7f) << shift
		if (b & 0x80) == 0 {
			return acc, i + 1, true
		}
		shift += 7
	}
	return 0, 0, false
}

// EncodeI64 computes the ZigZag + LEB128 encoding of a signed 64-bit integer.
// Takes: int64 val. Assumes: arbitrary 64-bit signed integer. Returns: 1..10 byte slice.
func EncodeI64(val int64) []byte {
	zz := (uint64(val) << 1) ^ uint64(val>>63)
	return EncodeU64(zz)
}

// DecodeI64 computes a signed int64 from a ZigZag + LEB128 prefix of buf.
// Takes: byte slice buf. Assumes: rejects truncated and overflowing sequences.
// Returns: (value, bytesRead, ok).
func DecodeI64(buf []byte) (int64, int, bool) {
	zz, used, ok := DecodeU64(buf)
	if !ok {
		return 0, 0, false
	}
	uv := (zz >> 1) ^ -(zz & 1)
	return int64(uv), used, true
}
""".strip() + "\n"

_VI_GO_HARNESS = r"""
package main

import "syscall"

func must(cond bool, msg string) {
	if !cond {
		_, _ = syscall.Write(2, []byte("FAIL: "+msg+"\n"))
		syscall.Exit(1)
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

func main() {
	const maxU64 uint64 = ^uint64(0)
	const maxI64 int64 = int64(maxU64 >> 1)
	const minI64 int64 = -maxI64 - 1

	must(eqBytes(EncodeU64(0), []byte{0x00}), "u0")
	must(eqBytes(EncodeU64(1), []byte{0x01}), "u1")
	must(eqBytes(EncodeU64(127), []byte{0x7f}), "u127")
	must(eqBytes(EncodeU64(128), []byte{0x80, 0x01}), "u128")
	v, n, ok := DecodeU64([]byte{0x80, 0x01})
	must(ok && v == 128 && n == 2, "d128")

	umax := EncodeU64(maxU64)
	must(len(umax) == 10 && umax[9] == 0x01, "umax enc")
	v, n, ok = DecodeU64(umax)
	must(ok && v == maxU64 && n == 10, "umax dec")

	type scase struct {
		val int64
		n   int
	}
	scases := []scase{
		{0, 1}, {1, 1}, {-1, 1}, {63, 1}, {-64, 1},
		{64, 2}, {-65, 2}, {127, 2}, {128, 2}, {-128, 2},
		{maxI64, 10}, {minI64, 10},
	}
	for _, tc := range scases {
		enc := EncodeI64(tc.val)
		must(len(enc) == tc.n, "signed len")
		sv, sn, sok := DecodeI64(enc)
		must(sok && sv == tc.val && sn == tc.n, "signed roundtrip")
	}
	must(eqBytes(EncodeI64(-1), []byte{0x01}), "i-1")
	must(eqBytes(EncodeI64(-64), []byte{0x7f}), "i-64")

	stream := append(EncodeU64(128), EncodeI64(minI64)...)
	stream = append(stream, EncodeI64(-64)...)
	v, n, ok = DecodeU64(stream)
	must(ok && v == 128 && n == 2, "stream1")
	sv, sn, sok := DecodeI64(stream[2:])
	must(sok && sv == minI64 && sn == 10, "stream2")
	sv, sn, sok = DecodeI64(stream[12:])
	must(sok && sv == -64 && sn == 1, "stream3")

	bads := [][]byte{
		{},
		{0x80},
		{0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff},
		{0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x02},
		{0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x01},
		{0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff},
	}
	for _, b := range bads {
		_, _, ok1 := DecodeU64(b)
		_, _, ok2 := DecodeI64(b)
		must(!ok1 && !ok2, "must reject malformed")
	}

	var st uint64 = 0x123456789abcdef0
	for i := 0; i < 10000; i++ {
		st ^= st >> 12
		st ^= st << 25
		st ^= st >> 27
		x := st * 2685821657736338717
		if i%3 == 0 {
			x >>= uint(i % 63)
		}
		eu := EncodeU64(x)
		du, dn, dok := DecodeU64(eu)
		must(dok && du == x && dn == len(eu), "rand u64")
		sx := int64(x)
		ei := EncodeI64(sx)
		di, din, diok := DecodeI64(ei)
		must(diok && di == sx && din == len(ei), "rand i64")
	}
	_, _ = syscall.Write(1, []byte("OK\n"))
}
""".strip() + "\n"

_VI_PY_IFACE = r"""
def encode_u64(val: int) -> bytes: ...                                           # Raise ValueError if outside [0, 2**64 - 1]
def decode_u64(buf: bytes | bytearray, offset: int = 0) -> tuple[int, int]: ...  # (val, bytes_read); ValueError on invalid
def encode_i64(val: int) -> bytes: ...                                           # Raise ValueError if outside [-2**63, 2**63 - 1]
def decode_i64(buf: bytes | bytearray, offset: int = 0) -> tuple[int, int]: ...  # (val, bytes_read); ValueError on invalid
""".strip() + "\n"

_VI_PY_REF = r'''
_U64_MAX = (1 << 64) - 1
_I64_MIN = -(1 << 63)
_I64_MAX = (1 << 63) - 1


def encode_u64(val: int) -> bytes:
    """Computes: encodes an unsigned 64-bit integer into canonical LEB128 bytes.
    Takes: integer val in [0, 2**64 - 1].
    Assumes: val is within unsigned 64-bit range, else raises ValueError.
    Returns: bytes of length 1..10.
    """
    if val < 0 or val > _U64_MAX:
        raise ValueError("val outside uint64 range")
    out = bytearray()
    while val >= 0x80:
        out.append((val & 0x7F) | 0x80)
        val >>= 7
    out.append(val)
    return bytes(out)


def decode_u64(buf: bytes | bytearray, offset: int = 0) -> tuple[int, int]:
    """Computes: decodes a 64-bit unsigned LEB128 varint starting at offset.
    Takes: byte buffer buf and non-negative starting offset.
    Assumes: rejects empty, truncated, >10-byte, and >64-bit encodings with ValueError.
    Returns: tuple (value, bytes_consumed).
    """
    n = len(buf)
    if offset < 0 or offset >= n:
        raise ValueError("truncated varint")
    acc = 0
    shift = 0
    for idx in range(offset, n):
        b = buf[idx]
        if shift == 63:
            if b > 1:
                raise ValueError("varint overflow (>64 bits)")
            return (acc | (b << 63)), (idx - offset + 1)
        acc |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return acc, (idx - offset + 1)
        shift += 7
    raise ValueError("truncated varint")


def encode_i64(val: int) -> bytes:
    """Computes: ZigZag-maps a signed 64-bit integer and encodes it as LEB128.
    Takes: integer val in [-2**63, 2**63 - 1].
    Assumes: val is within signed 64-bit range, else raises ValueError.
    Returns: bytes of length 1..10.
    """
    if val < _I64_MIN or val > _I64_MAX:
        raise ValueError("val outside int64 range")
    zz = (val << 1) if val >= 0 else ((-val) << 1) - 1
    return encode_u64(zz)


def decode_i64(buf: bytes | bytearray, offset: int = 0) -> tuple[int, int]:
    """Computes: decodes a LEB128 varint and reverses ZigZag to a signed 64-bit integer.
    Takes: byte buffer buf and non-negative starting offset.
    Assumes: rejects truncated, >10-byte, and overflowing sequences with ValueError.
    Returns: tuple (signed_value, bytes_consumed).
    """
    zz, used = decode_u64(buf, offset)
    val = (zz >> 1) ^ -(zz & 1)
    return val, used
'''.strip() + "\n"

_VI_PY_HARNESS = r"""
import candidate

U64_MAX = (1 << 64) - 1
I64_MIN = -(1 << 63)
I64_MAX = (1 << 63) - 1

assert candidate.encode_u64(0) == b"\x00"
assert candidate.decode_u64(b"\x00") == (0, 1)
assert candidate.encode_u64(1) == b"\x01"
assert candidate.encode_u64(127) == b"\x7f"
assert candidate.encode_u64(128) == b"\x80\x01"
assert candidate.decode_u64(b"\x80\x01") == (128, 2)
umax_b = candidate.encode_u64(U64_MAX)
assert len(umax_b) == 10 and umax_b[9] == 0x01
assert candidate.decode_u64(umax_b) == (U64_MAX, 10)

for v, exp_len in (
    (0, 1), (1, 1), (-1, 1), (63, 1), (-64, 1),
    (64, 2), (-65, 2), (127, 2), (128, 2), (-128, 2),
    (I64_MAX, 10), (I64_MIN, 10),
):
    enc = candidate.encode_i64(v)
    assert len(enc) == exp_len
    assert candidate.decode_i64(enc) == (v, exp_len)
assert candidate.encode_i64(-1) == b"\x01"
assert candidate.encode_i64(-64) == b"\x7f"

stream = candidate.encode_u64(128) + candidate.encode_i64(I64_MIN) + candidate.encode_i64(-64)
v1, n1 = candidate.decode_u64(stream, 0)
v2, n2 = candidate.decode_i64(stream, n1)
v3, n3 = candidate.decode_i64(stream, n1 + n2)
assert (v1, n1) == (128, 2) and (v2, n2) == (I64_MIN, 10) and (v3, n3) == (-64, 1)

for bad in (
    b"",
    b"\x80",
    b"\xff" * 9,
    b"\x80" * 9 + b"\x02",
    b"\x80" * 10 + b"\x01",
    b"\xff" * 16,
):
    for fn in (candidate.decode_u64, candidate.decode_i64):
        try:
            fn(bad)
            raise AssertionError(f"must reject {bad!r}")
        except ValueError:
            pass

st = 0x123456789ABCDEF0
for i in range(10_000):
    st ^= (st >> 12) & U64_MAX
    st ^= (st << 25) & U64_MAX
    st ^= (st >> 27) & U64_MAX
    x = (st * 2685821657736338717) & U64_MAX
    if i % 3 == 0:
        x >>= (i % 63)
    eu = candidate.encode_u64(x)
    assert candidate.decode_u64(eu) == (x, len(eu))
    sx = x if x <= I64_MAX else x - (1 << 64)
    ei = candidate.encode_i64(sx)
    assert candidate.decode_i64(ei) == (sx, len(ei))
print("OK")
""".strip() + "\n"


# ===========================================================================
# Train Batch Module 3: rate_limiter_token — Integer Multi-Key Token Bucket
# ===========================================================================

_RL_H = r"""
#ifndef RATELIMIT_H
#define RATELIMIT_H

#include <stdbool.h>
#include <stdint.h>

typedef struct RateLimiter RateLimiter;

/* Create limiter with cap_tokens and rate_per_sec (NULL if either is 0 or cap*1000 overflows). */
RateLimiter *rl_new(uint64_t cap_tokens, uint64_t rate_per_sec);
void rl_free(RateLimiter *rl);
/* Refill key to now_ms (0 refill if now_ms < last_ms) and deduct cost tokens if available. */
bool rl_allow(RateLimiter *rl, uint64_t key, uint64_t now_ms, uint64_t cost);

#endif
""".strip() + "\n"

_RL_C_REF = r"""
#include "ratelimit.h"

#include <stdlib.h>

typedef struct {
    uint64_t key;
    uint64_t tokens_milli;
    uint64_t last_ms;
    bool occupied;
} BucketSlot;

struct RateLimiter {
    uint64_t cap_tokens;
    uint64_t cap_milli;
    uint64_t rate_per_sec;
    size_t len;
    size_t nbuckets;
    BucketSlot *slots;
};

/**
 * Computes: SplitMix64 hash mapped to a power-of-two table mask.
 * Takes: 64-bit unsigned key and power-of-two mask.
 * Assumes: mask == nbuckets - 1.
 * Returns: initial probe index in [0, mask].
 */
static size_t rl_hash(uint64_t key, size_t mask) {
    key ^= key >> 30;
    key *= 0xbf58476d1ce4e5b9ULL;
    key ^= key >> 27;
    key *= 0x94d049bb133111ebULL;
    key ^= key >> 31;
    return (size_t)key & mask;
}

/**
 * Computes: doubles hash table capacity and rehashes all occupied bucket slots.
 * Takes: RateLimiter pointer rl.
 * Assumes: rl->nbuckets is a power of two.
 * Returns: true on success, false on allocation failure.
 */
static bool rl_grow(RateLimiter *rl) {
    size_t new_n = rl->nbuckets * 2;
    BucketSlot *ns = (BucketSlot *)calloc(new_n, sizeof(BucketSlot));
    if (!ns) return false;
    size_t mask = new_n - 1;
    for (size_t i = 0; i < rl->nbuckets; i++) {
        if (!rl->slots[i].occupied) continue;
        size_t idx = rl_hash(rl->slots[i].key, mask);
        while (ns[idx].occupied) idx = (idx + 1) & mask;
        ns[idx] = rl->slots[i];
    }
    free(rl->slots);
    rl->slots = ns;
    rl->nbuckets = new_n;
    return true;
}

/**
 * Computes: finds or creates a full token bucket slot for key at timestamp now_ms.
 * Takes: RateLimiter pointer rl, 64-bit key, timestamp now_ms.
 * Assumes: rl is initialized.
 * Returns: pointer to BucketSlot, or NULL on allocation failure.
 */
static BucketSlot *rl_get_or_insert(RateLimiter *rl, uint64_t key, uint64_t now_ms) {
    if ((rl->len + 1) * 2 > rl->nbuckets && !rl_grow(rl)) {
        return NULL;
    }
    size_t mask = rl->nbuckets - 1;
    size_t idx = rl_hash(key, mask);
    while (rl->slots[idx].occupied) {
        if (rl->slots[idx].key == key) return &rl->slots[idx];
        idx = (idx + 1) & mask;
    }
    BucketSlot *slot = &rl->slots[idx];
    slot->key = key;
    slot->tokens_milli = rl->cap_milli;
    slot->last_ms = now_ms;
    slot->occupied = true;
    rl->len++;
    return slot;
}

/**
 * Computes: allocates a deterministic integer milli-token rate limiter.
 * Takes: cap_tokens burst capacity and rate_per_sec refill rate.
 * Assumes: both positive and cap_tokens * 1000 fits in uint64_t.
 * Returns: pointer to RateLimiter, or NULL on invalid args or alloc failure.
 */
RateLimiter *rl_new(uint64_t cap_tokens, uint64_t rate_per_sec) {
    if (cap_tokens == 0 || rate_per_sec == 0 || cap_tokens > UINT64_MAX / 1000ULL) {
        return NULL;
    }
    RateLimiter *rl = (RateLimiter *)calloc(1, sizeof(RateLimiter));
    if (!rl) return NULL;
    rl->slots = (BucketSlot *)calloc(64, sizeof(BucketSlot));
    if (!rl->slots) {
        free(rl);
        return NULL;
    }
    rl->cap_tokens = cap_tokens;
    rl->cap_milli = cap_tokens * 1000ULL;
    rl->rate_per_sec = rate_per_sec;
    rl->nbuckets = 64;
    return rl;
}

/**
 * Computes: frees all memory owned by the rate limiter.
 * Takes: RateLimiter pointer rl.
 * Assumes: rl was created by rl_new or is NULL.
 * Returns: void.
 */
void rl_free(RateLimiter *rl) {
    if (!rl) return;
    free(rl->slots);
    free(rl);
}

/**
 * Computes: refills key's bucket using exact integer milli-tokens and attempts to deduct cost.
 * Takes: RateLimiter pointer rl, 64-bit key, timestamp now_ms, integer token cost.
 * Assumes: non-monotonic timestamps add 0 refill; cost > cap_tokens is rejected.
 * Returns: true if allowed (cost deducted), false otherwise.
 */
bool rl_allow(RateLimiter *rl, uint64_t key, uint64_t now_ms, uint64_t cost) {
    if (!rl) return false;
    BucketSlot *slot = rl_get_or_insert(rl, key, now_ms);
    if (!slot) return false;
    if (now_ms > slot->last_ms) {
        uint64_t dt = now_ms - slot->last_ms;
        uint64_t missing = rl->cap_milli - slot->tokens_milli;
        if (missing > 0 && dt > missing / rl->rate_per_sec) {
            slot->tokens_milli = rl->cap_milli;
        } else if (missing > 0) {
            uint64_t add = dt * rl->rate_per_sec;
            slot->tokens_milli = (add >= missing) ? rl->cap_milli : (slot->tokens_milli + add);
        }
        slot->last_ms = now_ms;
    }
    if (cost > rl->cap_tokens) return false;
    uint64_t need = cost * 1000ULL;
    if (slot->tokens_milli < need) return false;
    slot->tokens_milli -= need;
    return true;
}
""".strip() + "\n"

_RL_C_HARNESS = r"""
#include "ratelimit.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    assert(rl_new(0, 10) == NULL);
    assert(rl_new(10, 0) == NULL);
    assert(rl_new(UINT64_MAX, 1) == NULL);

    /* Zero float-drift test 1: rate=100 tok/s => 100 milli-tok/ms; 10 x 1ms == exact 1 token */
    RateLimiter *r1 = rl_new(10, 100);
    assert(r1 != NULL);
    const uint64_t k1 = (1ULL << 40) + 7ULL;
    const uint64_t k2 = (2ULL << 40) + 7ULL;
    const uint64_t t0 = 5000000000000ULL;
    assert(rl_allow(r1, k1, t0, 10));
    assert(!rl_allow(r1, k1, t0, 1));
    assert(rl_allow(r1, k1, t0, 0));
    assert(!rl_allow(r1, k1, t0, 11));
    assert(rl_allow(r1, k2, t0, 10)); /* Independent 64-bit key sharing low 32 bits */
    for (uint64_t ms = 1; ms < 10; ms++) {
        assert(!rl_allow(r1, k1, t0 + ms, 1));
    }
    assert(rl_allow(r1, k1, t0 + 10, 1));
    assert(!rl_allow(r1, k1, t0 + 10, 1));
    /* Non-monotonic timestamp adds 0 refill and does not underflow */
    assert(!rl_allow(r1, k1, t0 + 5, 1));
    /* Huge time jump saturates at cap without overflow */
    assert(rl_allow(r1, k1, t0 + 1000000000000000ULL, 10));
    assert(!rl_allow(r1, k1, t0 + 1000000000000000ULL, 1));
    rl_free(r1);

    /* Zero float-drift test 2: rate=1 tok/s => 1 milli-tok/ms; 999 x 1ms < 1 token, 1000 x 1ms == 1 token */
    RateLimiter *r2 = rl_new(2, 1);
    assert(r2 != NULL);
    assert(rl_allow(r2, k1, t0, 2));
    for (uint64_t ms = 1; ms < 1000; ms++) {
        assert(!rl_allow(r2, k1, t0 + ms, 1));
    }
    assert(rl_allow(r2, k1, t0 + 1000, 1));
    assert(!rl_allow(r2, k1, t0 + 1000, 1));
    rl_free(r2);

    /* 25k ops deterministic multi-key stress verified against exact integer oracle */
    RateLimiter *stress = rl_new(5, 3);
    assert(stress != NULL);
    uint64_t tok[256], last[256];
    for (size_t i = 0; i < 256; i++) {
        tok[i] = 5000ULL;
        last[i] = t0;
    }
    uint64_t now = t0;
    for (uint64_t step = 0; step < 25000ULL; step++) {
        size_t slot = (size_t)((step * 37ULL + 11ULL) & 255ULL);
        uint64_t key = (1ULL << 44) + (uint64_t)slot * 0x100000001ULL;
        now += (step % 5ULL);
        uint64_t query_ms = (step % 97ULL == 0 && now > 5ULL) ? (now - 5ULL) : now;
        uint64_t cost = 1ULL + (step % 3ULL);
        if (query_ms > last[slot]) {
            uint64_t add = (query_ms - last[slot]) * 3ULL;
            tok[slot] = (tok[slot] + add > 5000ULL) ? 5000ULL : (tok[slot] + add);
            last[slot] = query_ms;
        }
        bool expect = (tok[slot] >= cost * 1000ULL);
        if (expect) tok[slot] -= cost * 1000ULL;
        assert(rl_allow(stress, key, query_ms, cost) == expect);
    }
    /* High cardinality resize check (4096 distinct keys) */
    for (uint64_t k = 0; k < 4096ULL; k++) {
        assert(rl_allow(stress, (3ULL << 48) + k, t0, 5));
        assert(!rl_allow(stress, (3ULL << 48) + k, t0, 1));
    }
    rl_free(stress);
    puts("OK");
    return 0;
}
""".strip() + "\n"

_RL_HPP = r"""
#pragma once

#include <cstdint>
#include <unordered_map>

class RateLimiter {
public:
    /* Throw std::invalid_argument if cap_tokens == 0, rate_per_sec == 0, or cap*1000 overflows. */
    RateLimiter(std::uint64_t cap_tokens, std::uint64_t rate_per_sec);
    /* Refill key to now_ms (0 refill if now_ms < last_ms) and deduct cost tokens if available. */
    bool allow(std::uint64_t key, std::uint64_t now_ms, std::uint64_t cost);

private:
    struct Bucket {
        std::uint64_t tokens_milli;
        std::uint64_t last_ms;
    };
    std::uint64_t cap_tokens_;
    std::uint64_t cap_milli_;
    std::uint64_t rate_per_sec_;
    std::unordered_map<std::uint64_t, Bucket> buckets_;
};
""".strip() + "\n"

_RL_CPP_REF = r"""
#include "ratelimit.hpp"

#include <limits>
#include <stdexcept>

/**
 * Computes: constructs a deterministic integer milli-token bucket rate limiter.
 * Takes: burst capacity cap_tokens and refill rate rate_per_sec.
 * Assumes: both positive and cap_tokens * 1000 fits in uint64_t, else throws std::invalid_argument.
 * Returns: initialized RateLimiter.
 */
RateLimiter::RateLimiter(std::uint64_t cap_tokens, std::uint64_t rate_per_sec)
    : cap_tokens_(cap_tokens), cap_milli_(0), rate_per_sec_(rate_per_sec) {
    constexpr std::uint64_t kMaxCap = std::numeric_limits<std::uint64_t>::max() / 1000ULL;
    if (cap_tokens == 0 || rate_per_sec == 0 || cap_tokens > kMaxCap) {
        throw std::invalid_argument("invalid cap_tokens or rate_per_sec");
    }
    cap_milli_ = cap_tokens * 1000ULL;
}

/**
 * Computes: refills key's bucket to now_ms with saturating integer milli-tokens and deducts cost.
 * Takes: 64-bit key, timestamp now_ms, integer token cost.
 * Assumes: new keys start full; non-monotonic timestamps add 0 refill.
 * Returns: true if cost tokens were available and deducted, false otherwise.
 */
bool RateLimiter::allow(std::uint64_t key, std::uint64_t now_ms, std::uint64_t cost) {
    auto [it, inserted] = buckets_.try_emplace(key, Bucket{cap_milli_, now_ms});
    Bucket &b = it->second;
    if (!inserted && now_ms > b.last_ms) {
        const std::uint64_t dt = now_ms - b.last_ms;
        const std::uint64_t missing = cap_milli_ - b.tokens_milli;
        if (missing > 0 && dt > missing / rate_per_sec_) {
            b.tokens_milli = cap_milli_;
        } else if (missing > 0) {
            const std::uint64_t add = dt * rate_per_sec_;
            b.tokens_milli = (add >= missing) ? cap_milli_ : (b.tokens_milli + add);
        }
        b.last_ms = now_ms;
    }
    if (cost > cap_tokens_) return false;
    const std::uint64_t need = cost * 1000ULL;
    if (b.tokens_milli < need) return false;
    b.tokens_milli -= need;
    return true;
}
""".strip() + "\n"

_RL_CPP_HARNESS = r"""
#include "ratelimit.hpp"
#include <cassert>
#include <iostream>
#include <limits>
#include <stdexcept>

int main() {
    bool threw = false;
    try { RateLimiter bad(0, 10); (void)bad; } catch (const std::invalid_argument &) { threw = true; }
    assert(threw);
    threw = false;
    try { RateLimiter bad(10, 0); (void)bad; } catch (const std::invalid_argument &) { threw = true; }
    assert(threw);
    threw = false;
    try { RateLimiter bad(std::numeric_limits<std::uint64_t>::max(), 1); (void)bad; } catch (const std::invalid_argument &) { threw = true; }
    assert(threw);

    RateLimiter r1(10, 100);
    const std::uint64_t k1 = (1ULL << 40) + 7ULL;
    const std::uint64_t k2 = (2ULL << 40) + 7ULL;
    const std::uint64_t t0 = 5000000000000ULL;
    assert(r1.allow(k1, t0, 10) && !r1.allow(k1, t0, 1) && r1.allow(k1, t0, 0) && !r1.allow(k1, t0, 11));
    assert(r1.allow(k2, t0, 10));
    for (std::uint64_t ms = 1; ms < 10; ++ms) assert(!r1.allow(k1, t0 + ms, 1));
    assert(r1.allow(k1, t0 + 10, 1) && !r1.allow(k1, t0 + 10, 1));
    assert(!r1.allow(k1, t0 + 5, 1));
    assert(r1.allow(k1, t0 + 1000000000000000ULL, 10));
    assert(!r1.allow(k1, t0 + 1000000000000000ULL, 1));

    RateLimiter r2(2, 1);
    assert(r2.allow(k1, t0, 2));
    for (std::uint64_t ms = 1; ms < 1000; ++ms) assert(!r2.allow(k1, t0 + ms, 1));
    assert(r2.allow(k1, t0 + 1000, 1) && !r2.allow(k1, t0 + 1000, 1));

    RateLimiter stress(5, 3);
    std::uint64_t tok[256], last[256];
    for (std::size_t i = 0; i < 256; ++i) { tok[i] = 5000ULL; last[i] = t0; }
    std::uint64_t now = t0;
    for (std::uint64_t step = 0; step < 25000ULL; ++step) {
        const std::size_t slot = static_cast<std::size_t>((step * 37ULL + 11ULL) & 255ULL);
        const std::uint64_t key = (1ULL << 44) + static_cast<std::uint64_t>(slot) * 0x100000001ULL;
        now += (step % 5ULL);
        const std::uint64_t qms = (step % 97ULL == 0 && now > 5ULL) ? (now - 5ULL) : now;
        const std::uint64_t cost = 1ULL + (step % 3ULL);
        if (qms > last[slot]) {
            const std::uint64_t add = (qms - last[slot]) * 3ULL;
            tok[slot] = (tok[slot] + add > 5000ULL) ? 5000ULL : (tok[slot] + add);
            last[slot] = qms;
        }
        const bool expect = tok[slot] >= cost * 1000ULL;
        if (expect) tok[slot] -= cost * 1000ULL;
        assert(stress.allow(key, qms, cost) == expect);
    }
    for (std::uint64_t k = 0; k < 4096ULL; ++k) {
        assert(stress.allow((3ULL << 48) + k, t0, 5));
        assert(!stress.allow((3ULL << 48) + k, t0, 1));
    }
    std::cout << "OK\n";
    return 0;
}
""".strip() + "\n"

_RL_RS_IFACE = r"""
pub struct RateLimiter { /* private fields */ }

impl RateLimiter {
    /// Create limiter; return None if cap_tokens == 0, rate_per_sec == 0, or cap*1000 overflows.
    pub fn new(cap_tokens: u64, rate_per_sec: u64) -> Option<Self>;
    /// Refill key to now_ms (0 refill if now_ms < last_ms) and deduct cost tokens if available.
    pub fn allow(&mut self, key: u64, now_ms: u64, cost: u64) -> bool;
}
""".strip() + "\n"

_RL_RS_REF = r"""
use std::collections::HashMap;

struct Bucket {
    tokens_milli: u64,
    last_ms: u64,
}

pub struct RateLimiter {
    cap_tokens: u64,
    cap_milli: u64,
    rate_per_sec: u64,
    buckets: HashMap<u64, Bucket>,
}

impl RateLimiter {
    /// Computes: constructs a deterministic integer milli-token bucket rate limiter.
    /// Takes: cap_tokens burst capacity and rate_per_sec refill rate.
    /// Assumes: both > 0 and cap_tokens * 1000 does not overflow u64.
    /// Returns: Some(RateLimiter) or None on invalid arguments.
    pub fn new(cap_tokens: u64, rate_per_sec: u64) -> Option<Self> {
        if cap_tokens == 0 || rate_per_sec == 0 {
            return None;
        }
        let cap_milli = cap_tokens.checked_mul(1000)?;
        Some(Self {
            cap_tokens,
            cap_milli,
            rate_per_sec,
            buckets: HashMap::new(),
        })
    }

    /// Computes: refills key's bucket up to now_ms with saturating integer arithmetic and deducts cost.
    /// Takes: mutable self, 64-bit key, timestamp now_ms, token cost.
    /// Assumes: new keys start full; non-monotonic timestamps add 0 refill.
    /// Returns: true if allowed and deducted, false otherwise.
    pub fn allow(&mut self, key: u64, now_ms: u64, cost: u64) -> bool {
        let cap_milli = self.cap_milli;
        let rate = self.rate_per_sec;
        let bucket = self.buckets.entry(key).or_insert(Bucket {
            tokens_milli: cap_milli,
            last_ms: now_ms,
        });
        if now_ms > bucket.last_ms {
            let dt = now_ms - bucket.last_ms;
            let add = dt.saturating_mul(rate);
            bucket.tokens_milli = bucket.tokens_milli.saturating_add(add).min(cap_milli);
            bucket.last_ms = now_ms;
        }
        if cost > self.cap_tokens {
            return false;
        }
        let need = cost * 1000;
        if bucket.tokens_milli < need {
            return false;
        }
        bucket.tokens_milli -= need;
        true
    }
}
""".strip() + "\n"

_RL_RS_HARNESS = r"""
mod candidate;
use candidate::RateLimiter;

fn main() {
    assert!(RateLimiter::new(0, 10).is_none());
    assert!(RateLimiter::new(10, 0).is_none());
    assert!(RateLimiter::new(u64::MAX, 1).is_none());

    let mut r1 = RateLimiter::new(10, 100).unwrap();
    let k1 = (1u64 << 40) + 7;
    let k2 = (2u64 << 40) + 7;
    let t0 = 5_000_000_000_000u64;
    assert!(r1.allow(k1, t0, 10));
    assert!(!r1.allow(k1, t0, 1));
    assert!(r1.allow(k1, t0, 0));
    assert!(!r1.allow(k1, t0, 11));
    assert!(r1.allow(k2, t0, 10));
    for ms in 1..10u64 {
        assert!(!r1.allow(k1, t0 + ms, 1));
    }
    assert!(r1.allow(k1, t0 + 10, 1));
    assert!(!r1.allow(k1, t0 + 10, 1));
    assert!(!r1.allow(k1, t0 + 5, 1));
    assert!(r1.allow(k1, t0 + 1_000_000_000_000_000, 10));
    assert!(!r1.allow(k1, t0 + 1_000_000_000_000_000, 1));

    let mut r2 = RateLimiter::new(2, 1).unwrap();
    assert!(r2.allow(k1, t0, 2));
    for ms in 1..1000u64 {
        assert!(!r2.allow(k1, t0 + ms, 1));
    }
    assert!(r2.allow(k1, t0 + 1000, 1));
    assert!(!r2.allow(k1, t0 + 1000, 1));

    let mut stress = RateLimiter::new(5, 3).unwrap();
    let mut tok = [5000u64; 256];
    let mut last = [t0; 256];
    let mut now = t0;
    for step in 0..25_000u64 {
        let slot = ((step * 37 + 11) & 255) as usize;
        let key = (1u64 << 44) + (slot as u64) * 0x1_0000_0001;
        now += step % 5;
        let qms = if step % 97 == 0 && now > 5 { now - 5 } else { now };
        let cost = 1 + (step % 3);
        if qms > last[slot] {
            tok[slot] = (tok[slot] + (qms - last[slot]) * 3).min(5000);
            last[slot] = qms;
        }
        let expect = tok[slot] >= cost * 1000;
        if expect {
            tok[slot] -= cost * 1000;
        }
        assert_eq!(stress.allow(key, qms, cost), expect);
    }
    for k in 0..4096u64 {
        assert!(stress.allow((3u64 << 48) + k, t0, 5));
        assert!(!stress.allow((3u64 << 48) + k, t0, 1));
    }
    println!("OK");
}
""".strip() + "\n"

_RL_GO_IFACE = r"""
package main

// RateLimiter is a deterministic integer milli-token bucket limiter (do NOT define func main).
type RateLimiter struct { /* fields */ }

// NewRateLimiter returns an error if capTokens == 0, ratePerSec == 0, or cap*1000 overflows.
func NewRateLimiter(capTokens uint64, ratePerSec uint64) (*RateLimiter, error)
// Allow refills key to nowMs (0 refill if nowMs < lastMs) and deducts cost tokens if available.
func (r *RateLimiter) Allow(key uint64, nowMs uint64, cost uint64) bool
""".strip() + "\n"

_RL_GO_REF = r"""
package main

import "errors"

type rlBucket struct {
	tokensMilli uint64
	lastMs      uint64
}

type RateLimiter struct {
	capTokens  uint64
	capMilli   uint64
	ratePerSec uint64
	buckets    map[uint64]*rlBucket
}

// NewRateLimiter computes a deterministic integer milli-token bucket rate limiter.
// Takes: capTokens and ratePerSec. Assumes: both > 0 and capTokens*1000 <= MaxUint64.
// Returns: initialized *RateLimiter or an error.
func NewRateLimiter(capTokens uint64, ratePerSec uint64) (*RateLimiter, error) {
	const maxCap uint64 = (^uint64(0)) / 1000
	if capTokens == 0 || ratePerSec == 0 || capTokens > maxCap {
		return nil, errors.New("invalid capTokens or ratePerSec")
	}
	return &RateLimiter{
		capTokens:  capTokens,
		capMilli:   capTokens * 1000,
		ratePerSec: ratePerSec,
		buckets:    make(map[uint64]*rlBucket),
	}, nil
}

// Allow computes saturating milli-token refill up to nowMs and deducts cost tokens if available.
// Takes: 64-bit key, timestamp nowMs, integer token cost.
// Assumes: new keys start full; non-monotonic timestamps add 0 refill.
// Returns: true if allowed and deducted, false otherwise.
func (r *RateLimiter) Allow(key uint64, nowMs uint64, cost uint64) bool {
	b, ok := r.buckets[key]
	if !ok {
		b = &rlBucket{tokensMilli: r.capMilli, lastMs: nowMs}
		r.buckets[key] = b
	} else if nowMs > b.lastMs {
		dt := nowMs - b.lastMs
		missing := r.capMilli - b.tokensMilli
		if missing > 0 && dt > missing/r.ratePerSec {
			b.tokensMilli = r.capMilli
		} else if missing > 0 {
			add := dt * r.ratePerSec
			if add >= missing {
				b.tokensMilli = r.capMilli
			} else {
				b.tokensMilli += add
			}
		}
		b.lastMs = nowMs
	}
	if cost > r.capTokens {
		return false
	}
	need := cost * 1000
	if b.tokensMilli < need {
		return false
	}
	b.tokensMilli -= need
	return true
}
""".strip() + "\n"

_RL_GO_HARNESS = r"""
package main

import "syscall"

func must(cond bool, msg string) {
	if !cond {
		_, _ = syscall.Write(2, []byte("FAIL: "+msg+"\n"))
		syscall.Exit(1)
	}
}

func main() {
	const maxU64 uint64 = ^uint64(0)
	_, err := NewRateLimiter(0, 10)
	must(err != nil, "cap 0")
	_, err = NewRateLimiter(10, 0)
	must(err != nil, "rate 0")
	_, err = NewRateLimiter(maxU64, 1)
	must(err != nil, "cap overflow")

	r1, err := NewRateLimiter(10, 100)
	must(err == nil, "r1 init")
	const k1 uint64 = (1 << 40) + 7
	const k2 uint64 = (2 << 40) + 7
	const t0 uint64 = 5000000000000
	must(r1.Allow(k1, t0, 10) && !r1.Allow(k1, t0, 1) && r1.Allow(k1, t0, 0) && !r1.Allow(k1, t0, 11), "burst")
	must(r1.Allow(k2, t0, 10), "isolated 64-bit key")
	for ms := uint64(1); ms < 10; ms++ {
		must(!r1.Allow(k1, t0+ms, 1), "pre-refill")
	}
	must(r1.Allow(k1, t0+10, 1) && !r1.Allow(k1, t0+10, 1), "exact 10ms refill")
	must(!r1.Allow(k1, t0+5, 1), "backwards clock")
	must(r1.Allow(k1, t0+1000000000000000, 10) && !r1.Allow(k1, t0+1000000000000000, 1), "saturate")

	r2, err := NewRateLimiter(2, 1)
	must(err == nil, "r2 init")
	must(r2.Allow(k1, t0, 2), "drain r2")
	for ms := uint64(1); ms < 1000; ms++ {
		must(!r2.Allow(k1, t0+ms, 1), "no early refill")
	}
	must(r2.Allow(k1, t0+1000, 1) && !r2.Allow(k1, t0+1000, 1), "exact 1000ms refill")

	stress, err := NewRateLimiter(5, 3)
	must(err == nil, "stress init")
	var tok, last [256]uint64
	for i := 0; i < 256; i++ {
		tok[i] = 5000
		last[i] = t0
	}
	now := t0
	for step := uint64(0); step < 25000; step++ {
		slot := int((step*37 + 11) & 255)
		key := (uint64(1) << 44) + uint64(slot)*0x100000001
		now += step % 5
		qms := now
		if step%97 == 0 && now > 5 {
			qms = now - 5
		}
		cost := 1 + (step % 3)
		if qms > last[slot] {
			add := (qms - last[slot]) * 3
			if tok[slot]+add > 5000 {
				tok[slot] = 5000
			} else {
				tok[slot] += add
			}
			last[slot] = qms
		}
		expect := tok[slot] >= cost*1000
		if expect {
			tok[slot] -= cost * 1000
		}
		must(stress.Allow(key, qms, cost) == expect, "stress mismatch")
	}
	for k := uint64(0); k < 4096; k++ {
		must(stress.Allow((uint64(3)<<48)+k, t0, 5), "hi-card allow")
		must(!stress.Allow((uint64(3)<<48)+k, t0, 1), "hi-card empty")
	}
	_, _ = syscall.Write(1, []byte("OK\n"))
}
""".strip() + "\n"

_RL_PY_IFACE = r"""
class RateLimiter:
    def __init__(self, cap_tokens: int, rate_per_sec: int) -> None: ...  # Raise ValueError if <= 0
    # Refill key to now_ms (0 refill if now_ms < last_ms) and deduct cost tokens if available.
    def allow(self, key: int, now_ms: int, cost: int) -> bool: ...
""".strip() + "\n"

_RL_PY_REF = r'''
class RateLimiter:
    """Deterministic multi-key integer milli-token bucket rate limiter."""

    def __init__(self, cap_tokens: int, rate_per_sec: int) -> None:
        """Computes: initializes rate limiter capacity and refill rate in milli-tokens.
        Takes: positive integers cap_tokens and rate_per_sec.
        Assumes: both arguments > 0, else raises ValueError.
        Returns: None.
        """
        if cap_tokens <= 0 or rate_per_sec <= 0:
            raise ValueError("cap_tokens and rate_per_sec must be positive")
        self._cap_tokens = cap_tokens
        self._cap_milli = cap_tokens * 1000
        self._rate = rate_per_sec
        self._buckets: dict[int, list[int]] = {}

    def allow(self, key: int, now_ms: int, cost: int) -> bool:
        """Computes: refills key's bucket up to now_ms and deducts cost tokens if available.
        Takes: integer key, timestamp now_ms, non-negative integer cost.
        Assumes: new keys start full; non-monotonic timestamps add 0 refill.
        Returns: True if allowed and deducted, False otherwise.
        """
        if cost < 0:
            raise ValueError("cost must be non-negative")
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = [self._cap_milli, now_ms]
            self._buckets[key] = bucket
        elif now_ms > bucket[1]:
            refilled = bucket[0] + (now_ms - bucket[1]) * self._rate
            bucket[0] = self._cap_milli if refilled > self._cap_milli else refilled
            bucket[1] = now_ms
        if cost > self._cap_tokens:
            return False
        need = cost * 1000
        if bucket[0] < need:
            return False
        bucket[0] -= need
        return True
'''.strip() + "\n"

_RL_PY_HARNESS = r"""
import candidate

for bad_c, bad_r in ((0, 10), (10, 0), (-1, 5), (5, -2)):
    try:
        candidate.RateLimiter(bad_c, bad_r)
        raise AssertionError("must reject non-positive config")
    except ValueError:
        pass

r1 = candidate.RateLimiter(10, 100)
k1 = (1 << 40) + 7
k2 = (2 << 40) + 7
t0 = 5_000_000_000_000
assert r1.allow(k1, t0, 10) and not r1.allow(k1, t0, 1) and r1.allow(k1, t0, 0) and not r1.allow(k1, t0, 11)
assert r1.allow(k2, t0, 10)
for ms in range(1, 10):
    assert not r1.allow(k1, t0 + ms, 1)
assert r1.allow(k1, t0 + 10, 1) and not r1.allow(k1, t0 + 10, 1)
assert not r1.allow(k1, t0 + 5, 1)
assert r1.allow(k1, t0 + 10**15, 10) and not r1.allow(k1, t0 + 10**15, 1)

r2 = candidate.RateLimiter(2, 1)
assert r2.allow(k1, t0, 2)
for ms in range(1, 1000):
    assert not r2.allow(k1, t0 + ms, 1)
assert r2.allow(k1, t0 + 1000, 1) and not r2.allow(k1, t0 + 1000, 1)

stress = candidate.RateLimiter(5, 3)
tok = [5000] * 256
last = [t0] * 256
now = t0
for step in range(25_000):
    slot = (step * 37 + 11) & 255
    key = (1 << 44) + slot * 0x100000001
    now += step % 5
    qms = (now - 5) if (step % 97 == 0 and now > 5) else now
    cost = 1 + (step % 3)
    if qms > last[slot]:
        refilled = tok[slot] + (qms - last[slot]) * 3
        tok[slot] = 5000 if refilled > 5000 else refilled
        last[slot] = qms
    expect = tok[slot] >= cost * 1000
    if expect:
        tok[slot] -= cost * 1000
    assert stress.allow(key, qms, cost) is expect

for k in range(4096):
    assert stress.allow((3 << 48) + k, t0, 5)
    assert not stress.allow((3 << 48) + k, t0, 1)
print("OK")
""".strip() + "\n"


BATCH_SYS_TASKS: dict[str, InterfaceTaskSpec] = {
    "bloom_filter": InterfaceTaskSpec(
        task_id="bloom_filter",
        split="train",
        title="Fixed-Bitset Double-Hashing Bloom Filter",
        ticket=(
            "Implement the fixed-bitset Bloom filter for 64-bit unsigned keys declared below using double hashing. "
            "Reject zero bit-size or zero hash count, guarantee zero false negatives, support clearing all bits, "
            "and keep the false-positive rate low."
        ),
        bundles={
            "c": LangInterfaceBundle("c", "candidate.c", "bloom.h", _BF_H, "test_main.c", _BF_C_HARNESS, _BF_C_REF),
            "cpp": LangInterfaceBundle("cpp", "candidate.cpp", "bloom.hpp", _BF_HPP, "test_main.cpp", _BF_CPP_HARNESS, _BF_CPP_REF),
            "rust": LangInterfaceBundle("rust", "candidate.rs", None, _BF_RS_IFACE, "test_main.rs", _BF_RS_HARNESS, _BF_RS_REF),
            "go": LangInterfaceBundle("go", "candidate.go", None, _BF_GO_IFACE, "harness_main.go", _BF_GO_HARNESS, _BF_GO_REF),
            "python": LangInterfaceBundle("python", "candidate.py", None, _BF_PY_IFACE, "harness.py", _BF_PY_HARNESS, _BF_PY_REF),
        },
    ),
    "varint_codec": InterfaceTaskSpec(
        task_id="varint_codec",
        split="train",
        title="Unsigned LEB128 & Signed ZigZag 64-bit Varint Codec",
        ticket=(
            "Implement the 64-bit unsigned LEB128 and signed ZigZag varint codec declared below. "
            "Encoding must emit canonical 1..10-byte sequences, and decoding must reject truncated inputs, "
            ">10-byte sequences, and 64-bit overflow without undefined behavior."
        ),
        bundles={
            "c": LangInterfaceBundle("c", "candidate.c", "varint.h", _VI_H, "test_main.c", _VI_C_HARNESS, _VI_C_REF),
            "cpp": LangInterfaceBundle("cpp", "candidate.cpp", "varint.hpp", _VI_HPP, "test_main.cpp", _VI_CPP_HARNESS, _VI_CPP_REF),
            "rust": LangInterfaceBundle("rust", "candidate.rs", None, _VI_RS_IFACE, "test_main.rs", _VI_RS_HARNESS, _VI_RS_REF),
            "go": LangInterfaceBundle("go", "candidate.go", None, _VI_GO_IFACE, "harness_main.go", _VI_GO_HARNESS, _VI_GO_REF),
            "python": LangInterfaceBundle("python", "candidate.py", None, _VI_PY_IFACE, "harness.py", _VI_PY_HARNESS, _VI_PY_REF),
        },
    ),
    "rate_limiter_token": InterfaceTaskSpec(
        task_id="rate_limiter_token",
        split="train",
        title="Deterministic Integer Multi-Key Token-Bucket Rate Limiter",
        ticket=(
            "Implement the deterministic multi-key token-bucket rate limiter declared below using exact integer "
            "milli-tokens (cap * 1000; refill dt_ms * rate_per_sec saturating at cap). New keys start full; "
            "reject zero config, avoid float drift, and support 64-bit keys and timestamps."
        ),
        bundles={
            "c": LangInterfaceBundle("c", "candidate.c", "ratelimit.h", _RL_H, "test_main.c", _RL_C_HARNESS, _RL_C_REF),
            "cpp": LangInterfaceBundle("cpp", "candidate.cpp", "ratelimit.hpp", _RL_HPP, "test_main.cpp", _RL_CPP_HARNESS, _RL_CPP_REF),
            "rust": LangInterfaceBundle("rust", "candidate.rs", None, _RL_RS_IFACE, "test_main.rs", _RL_RS_HARNESS, _RL_RS_REF),
            "go": LangInterfaceBundle("go", "candidate.go", None, _RL_GO_IFACE, "harness_main.go", _RL_GO_HARNESS, _RL_GO_REF),
            "python": LangInterfaceBundle("python", "candidate.py", None, _RL_PY_IFACE, "harness.py", _RL_PY_HARNESS, _RL_PY_REF),
        },
    ),
}


def register_batch_sys_tasks() -> None:
    INTERFACE_CATALOG.update(BATCH_SYS_TASKS)


register_batch_sys_tasks()

__all__ = ["BATCH_SYS_TASKS", "register_batch_sys_tasks"]

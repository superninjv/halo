"""Batch Algo Multi-Language Library Interface Tasks (C, C++, Rust, Go, Python).

Three train-split algorithmic/systems library modules:
1. ``bit_packer``: LSB-First Arbitrary Bit-Width (1..56) Stream Writer & Reader,
2. ``csv_row_parser``: Strict RFC-4180 Single-Row CSV Parser,
3. ``sliding_window_extrema``: O(N) Monotonic-Deque Sliding Window Min & Max.
"""

from __future__ import annotations

from .interface_tasks import INTERFACE_CATALOG, InterfaceTaskSpec, LangInterfaceBundle

# ===========================================================================
# Train Module: bit_packer — LSB-First Arbitrary Bit-Width Writer & Reader
# ===========================================================================

_BP_H = r"""
#ifndef BITPACK_H
#define BITPACK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint8_t *buf;
    size_t len;
    size_t cap;
    uint64_t acc;
    unsigned nbits;
} BitWriter;

typedef struct {
    const uint8_t *buf;
    size_t len;
    size_t pos;
    uint64_t acc;
    unsigned nbits;
} BitReader;

void bw_init(BitWriter *w);
void bw_free(BitWriter *w);
/* Append lowest bits (1..56) of val LSB-first; return false on invalid width or OOM. */
bool bw_write(BitWriter *w, uint64_t val, unsigned bits);
/* Pad any partial final byte with zero bits and flush it; return false on OOM. */
bool bw_flush(BitWriter *w);

void br_init(BitReader *r, const uint8_t *data, size_t len);
/* Read bits (1..56) LSB-first into *out; return false on invalid width or EOF. */
bool br_read(BitReader *r, unsigned bits, uint64_t *out);
size_t br_remaining_bits(const BitReader *r);

#endif
""".strip() + "\n"

_BP_C_REF = r"""
#include "bitpack.h"

#include <stdlib.h>

/**
 * Computes: appends one encoded byte to the writer buffer, growing capacity geometrically.
 * Takes: writer w and byte value b.
 * Assumes: w is non-null and initialized.
 * Returns: true on success, false on allocation failure.
 */
static bool bw_push_byte(BitWriter *w, uint8_t b) {
    if (w->len == w->cap) {
        size_t ncap = w->cap ? w->cap * 2u : 64u;
        uint8_t *nbuf = (uint8_t *)realloc(w->buf, ncap);
        if (!nbuf) return false;
        w->buf = nbuf;
        w->cap = ncap;
    }
    w->buf[w->len++] = b;
    return true;
}

/**
 * Computes: initializes an empty LSB-first bit writer.
 * Takes: pointer w to BitWriter.
 * Assumes: w is uninitialized or previously freed.
 * Returns: void.
 */
void bw_init(BitWriter *w) {
    if (!w) return;
    w->buf = NULL;
    w->len = 0;
    w->cap = 0;
    w->acc = 0;
    w->nbits = 0;
}

/**
 * Computes: releases writer buffer storage and resets fields.
 * Takes: pointer w to BitWriter.
 * Assumes: w was initialized with bw_init.
 * Returns: void.
 */
void bw_free(BitWriter *w) {
    if (!w) return;
    free(w->buf);
    w->buf = NULL;
    w->len = 0;
    w->cap = 0;
    w->acc = 0;
    w->nbits = 0;
}

/**
 * Computes: packs the lowest `bits` (1..56) of val into the stream LSB-first.
 * Takes: writer w, value val, and bit width bits.
 * Assumes: w is initialized; rejects bits == 0 or bits > 56.
 * Returns: true on success, false on invalid width or allocation failure.
 */
bool bw_write(BitWriter *w, uint64_t val, unsigned bits) {
    if (!w || bits == 0u || bits > 56u) return false;
    uint64_t mask = (1ULL << bits) - 1ULL;
    w->acc |= (val & mask) << w->nbits;
    w->nbits += bits;
    while (w->nbits >= 8u) {
        if (!bw_push_byte(w, (uint8_t)(w->acc & 0xFFu))) return false;
        w->acc >>= 8u;
        w->nbits -= 8u;
    }
    return true;
}

/**
 * Computes: flushes any partial final byte with zero-padded upper bits.
 * Takes: writer w.
 * Assumes: w is initialized.
 * Returns: true on success, false on null writer or allocation failure.
 */
bool bw_flush(BitWriter *w) {
    if (!w) return false;
    if (w->nbits == 0u) return true;
    if (!bw_push_byte(w, (uint8_t)(w->acc & 0xFFu))) return false;
    w->acc = 0;
    w->nbits = 0;
    return true;
}

/**
 * Computes: initializes an LSB-first bit reader over an existing byte buffer.
 * Takes: reader r, byte pointer data, and length len.
 * Assumes: data remains valid while r is used when len > 0.
 * Returns: void.
 */
void br_init(BitReader *r, const uint8_t *data, size_t len) {
    if (!r) return;
    r->buf = data;
    r->len = data ? len : 0u;
    r->pos = 0;
    r->acc = 0;
    r->nbits = 0;
}

/**
 * Computes: returns the number of unread bits remaining in the stream.
 * Takes: const reader pointer r.
 * Assumes: r may be null.
 * Returns: count of remaining bits, or 0 if null.
 */
size_t br_remaining_bits(const BitReader *r) {
    if (!r) return 0u;
    return (r->len - r->pos) * 8u + (size_t)r->nbits;
}

/**
 * Computes: reads `bits` (1..56) LSB-first from the stream into *out.
 * Takes: reader r, bit width bits, and output pointer out.
 * Assumes: r is initialized; leaves reader intact on invalid width or EOF.
 * Returns: true on success, false on invalid arguments or EOF.
 */
bool br_read(BitReader *r, unsigned bits, uint64_t *out) {
    if (!r || !out || bits == 0u || bits > 56u) return false;
    if (r->nbits < bits) {
        size_t need = (size_t)((bits - r->nbits + 7u) / 8u);
        if (r->len - r->pos < need) return false;
        while (r->nbits < bits) {
            r->acc |= ((uint64_t)r->buf[r->pos++]) << r->nbits;
            r->nbits += 8u;
        }
    }
    uint64_t mask = (1ULL << bits) - 1ULL;
    *out = r->acc & mask;
    r->acc >>= bits;
    r->nbits -= bits;
    return true;
}
""".strip() + "\n"

_BP_C_HARNESS = r"""
#include "bitpack.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

static uint64_t xorshift64(uint64_t *st) {
    uint64_t x = *st;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *st = x;
    return x;
}

int main(void) {
    BitWriter w;
    bw_init(&w);
    assert(!bw_write(&w, 1, 0));
    assert(!bw_write(&w, 1, 57));
    assert(!bw_write(&w, 1, 64));
    assert(bw_flush(&w));
    assert(w.len == 0);

    /* Explicit LSB-first layout: 3b(111) + 5b(11010) = 0xD7, 4b(1001) -> 0x09 */
    assert(bw_write(&w, 0xFFu, 3));
    assert(bw_write(&w, 0x1Au, 5));
    assert(bw_write(&w, 0xF9u, 4));
    assert(bw_flush(&w));
    assert(bw_flush(&w));
    assert(w.len == 2 && w.buf[0] == 0xD7u && w.buf[1] == 0x09u);

    BitReader r;
    uint64_t v = 0;
    br_init(&r, w.buf, w.len);
    assert(br_remaining_bits(&r) == 16);
    assert(!br_read(&r, 0, &v) && !br_read(&r, 57, &v));
    assert(br_read(&r, 3, &v) && v == 7u);
    assert(br_read(&r, 5, &v) && v == 0x1Au);
    assert(br_read(&r, 4, &v) && v == 0x09u);
    assert(br_remaining_bits(&r) == 4);
    assert(!br_read(&r, 5, &v));
    assert(br_read(&r, 4, &v) && v == 0u);
    assert(br_remaining_bits(&r) == 0);
    assert(!br_read(&r, 1, &v));
    bw_free(&w);

    /* Unaligned 56-bit boundary round-trip */
    bw_init(&w);
    const uint64_t big1 = 0x00FEDCBA98765432ULL;
    const uint64_t big2 = 0x000123456789ABCDULL;
    assert(bw_write(&w, 5u, 3));
    assert(bw_write(&w, big1, 56));
    assert(bw_write(&w, 19u, 5));
    assert(bw_write(&w, big2, 56));
    assert(bw_flush(&w));
    assert(w.len == 15);
    br_init(&r, w.buf, w.len);
    assert(br_read(&r, 3, &v) && v == 5u);
    assert(br_read(&r, 56, &v) && v == big1);
    assert(br_read(&r, 5, &v) && v == 19u);
    assert(br_read(&r, 56, &v) && v == big2);
    assert(br_remaining_bits(&r) == 0 && !br_read(&r, 1, &v));
    bw_free(&w);

    /* 20k mixed-width round-trip stress */
    const size_t N = 20000;
    uint64_t *vals = (uint64_t *)malloc(N * sizeof(uint64_t));
    unsigned *widths = (unsigned *)malloc(N * sizeof(unsigned));
    assert(vals && widths);
    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    bw_init(&w);
    for (size_t i = 0; i < N; i++) {
        unsigned b = (unsigned)(xorshift64(&rng) % 56u) + 1u;
        uint64_t raw = xorshift64(&rng);
        widths[i] = b;
        vals[i] = raw & ((1ULL << b) - 1ULL);
        assert(bw_write(&w, raw, b));
    }
    assert(bw_flush(&w));
    br_init(&r, w.buf, w.len);
    for (size_t i = 0; i < N; i++) {
        assert(br_read(&r, widths[i], &v) && v == vals[i]);
    }
    size_t rem = br_remaining_bits(&r);
    assert(rem < 8);
    if (rem > 0) {
        assert(!br_read(&r, (unsigned)(rem + 1u), &v));
        assert(br_read(&r, (unsigned)rem, &v) && v == 0u);
    }
    assert(!br_read(&r, 1, &v));
    free(vals);
    free(widths);
    bw_free(&w);
    puts("OK");
    return 0;
}
""".strip() + "\n"

_BP_HPP = r"""
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

class BitWriter {
public:
    BitWriter() = default;
    /* Append lowest bits (1..56) of val LSB-first; return false on invalid width. */
    bool write(std::uint64_t val, unsigned bits);
    /* Flush any partial final byte with zero padding and return the encoded bytes. */
    std::vector<std::uint8_t> finish();

private:
    std::vector<std::uint8_t> buf_;
    std::uint64_t acc_ = 0;
    unsigned nbits_ = 0;
};

class BitReader {
public:
    BitReader(const std::uint8_t *data, std::size_t len);
    /* Read bits (1..56) LSB-first; return std::nullopt on invalid width or EOF. */
    std::optional<std::uint64_t> read(unsigned bits);
    std::size_t remaining_bits() const noexcept;

private:
    const std::uint8_t *data_;
    std::size_t len_;
    std::size_t pos_ = 0;
    std::uint64_t acc_ = 0;
    unsigned nbits_ = 0;
};
""".strip() + "\n"

_BP_CPP_REF = r"""
#include "bitpack.hpp"

/**
 * Computes: packs the lowest `bits` (1..56) of val into the stream LSB-first.
 * Takes: value val and bit width bits.
 * Assumes: valid BitWriter instance; rejects bits == 0 or bits > 56.
 * Returns: true on success, false on invalid width.
 */
bool BitWriter::write(std::uint64_t val, unsigned bits) {
    if (bits == 0u || bits > 56u) return false;
    const std::uint64_t mask = (std::uint64_t{1} << bits) - 1u;
    acc_ |= (val & mask) << nbits_;
    nbits_ += bits;
    while (nbits_ >= 8u) {
        buf_.push_back(static_cast<std::uint8_t>(acc_ & 0xFFu));
        acc_ >>= 8u;
        nbits_ -= 8u;
    }
    return true;
}

/**
 * Computes: zero-pads and flushes any partial final byte, then returns the encoded bytes.
 * Takes: no arguments.
 * Assumes: valid BitWriter instance.
 * Returns: vector of encoded bytes.
 */
std::vector<std::uint8_t> BitWriter::finish() {
    if (nbits_ > 0u) {
        buf_.push_back(static_cast<std::uint8_t>(acc_ & 0xFFu));
        acc_ = 0;
        nbits_ = 0;
    }
    return buf_;
}

/**
 * Computes: constructs an LSB-first bit reader over a byte buffer.
 * Takes: data pointer and byte length len.
 * Assumes: data outlives the reader when len > 0.
 * Returns: initialized BitReader.
 */
BitReader::BitReader(const std::uint8_t *data, std::size_t len)
    : data_(data), len_(data ? len : 0u) {}

/**
 * Computes: returns unread bits remaining in the stream.
 * Takes: no arguments.
 * Assumes: valid BitReader instance.
 * Returns: remaining bit count.
 */
std::size_t BitReader::remaining_bits() const noexcept {
    return (len_ - pos_) * 8u + static_cast<std::size_t>(nbits_);
}

/**
 * Computes: extracts `bits` (1..56) LSB-first from the stream.
 * Takes: bit width bits.
 * Assumes: valid BitReader instance; preserves position on error or EOF.
 * Returns: extracted value or std::nullopt on invalid width or EOF.
 */
std::optional<std::uint64_t> BitReader::read(unsigned bits) {
    if (bits == 0u || bits > 56u) return std::nullopt;
    if (nbits_ < bits) {
        const std::size_t need = static_cast<std::size_t>((bits - nbits_ + 7u) / 8u);
        if (len_ - pos_ < need) return std::nullopt;
        while (nbits_ < bits) {
            acc_ |= static_cast<std::uint64_t>(data_[pos_++]) << nbits_;
            nbits_ += 8u;
        }
    }
    const std::uint64_t mask = (std::uint64_t{1} << bits) - 1u;
    const std::uint64_t out = acc_ & mask;
    acc_ >>= bits;
    nbits_ -= bits;
    return out;
}
""".strip() + "\n"

_BP_CPP_HARNESS = r"""
#include "bitpack.hpp"
#include <cassert>
#include <iostream>
#include <vector>

static std::uint64_t xorshift64(std::uint64_t &st) {
    st ^= st << 13;
    st ^= st >> 7;
    st ^= st << 17;
    return st;
}

int main() {
    BitWriter empty;
    assert(!empty.write(1, 0) && !empty.write(1, 57) && !empty.write(1, 64));
    assert(empty.finish().empty());

    BitWriter w;
    assert(w.write(0xFFu, 3));
    assert(w.write(0x1Au, 5));
    assert(w.write(0xF9u, 4));
    auto bytes = w.finish();
    assert(bytes.size() == 2 && bytes[0] == 0xD7u && bytes[1] == 0x09u);

    BitReader r(bytes.data(), bytes.size());
    assert(r.remaining_bits() == 16);
    assert(!r.read(0).has_value() && !r.read(57).has_value());
    assert(r.read(3) == 7u && r.read(5) == 0x1Au && r.read(4) == 0x09u);
    assert(r.remaining_bits() == 4 && !r.read(5).has_value());
    assert(r.read(4) == 0u && r.remaining_bits() == 0 && !r.read(1).has_value());

    BitWriter w2;
    const std::uint64_t big1 = 0x00FEDCBA98765432ULL;
    const std::uint64_t big2 = 0x000123456789ABCDULL;
    assert(w2.write(5u, 3) && w2.write(big1, 56) && w2.write(19u, 5) && w2.write(big2, 56));
    auto b2 = w2.finish();
    assert(b2.size() == 15);
    BitReader r2(b2.data(), b2.size());
    assert(r2.read(3) == 5u && r2.read(56) == big1 && r2.read(5) == 19u && r2.read(56) == big2);
    assert(!r2.read(1).has_value());

    constexpr std::size_t N = 20000;
    std::vector<std::uint64_t> vals(N);
    std::vector<unsigned> widths(N);
    std::uint64_t rng = 0x9E3779B97F4A7C15ULL;
    BitWriter ws;
    for (std::size_t i = 0; i < N; ++i) {
        unsigned b = static_cast<unsigned>(xorshift64(rng) % 56u) + 1u;
        std::uint64_t raw = xorshift64(rng);
        widths[i] = b;
        vals[i] = raw & ((std::uint64_t{1} << b) - 1u);
        assert(ws.write(raw, b));
    }
    auto bs = ws.finish();
    BitReader rs(bs.data(), bs.size());
    for (std::size_t i = 0; i < N; ++i) {
        assert(rs.read(widths[i]) == vals[i]);
    }
    std::size_t rem = rs.remaining_bits();
    assert(rem < 8);
    if (rem > 0) {
        assert(!rs.read(static_cast<unsigned>(rem + 1u)).has_value());
        assert(rs.read(static_cast<unsigned>(rem)) == 0u);
    }
    assert(!rs.read(1).has_value());
    std::cout << "OK\n";
    return 0;
}
""".strip() + "\n"

_BP_RS_IFACE = r"""
pub struct BitWriter { /* private fields */ }
pub struct BitReader<'a> { /* private fields */ }

impl BitWriter {
    pub fn new() -> Self;
    /// Append lowest `bits` (1..=56) of val LSB-first; return false on invalid width.
    pub fn write(&mut self, val: u64, bits: u32) -> bool;
    /// Flush any partial final byte with zero padding and return encoded bytes.
    pub fn finish(self) -> Vec<u8>;
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self;
    /// Read `bits` (1..=56) LSB-first; return None on invalid width or EOF.
    pub fn read(&mut self, bits: u32) -> Option<u64>;
    pub fn remaining_bits(&self) -> usize;
}
""".strip() + "\n"

_BP_RS_REF = r"""
pub struct BitWriter {
    buf: Vec<u8>,
    acc: u64,
    nbits: u32,
}

pub struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    acc: u64,
    nbits: u32,
}

impl BitWriter {
    /// Computes: constructs an empty LSB-first bit writer.
    /// Takes: no arguments.
    /// Assumes: none.
    /// Returns: empty BitWriter.
    pub fn new() -> Self {
        Self { buf: Vec::new(), acc: 0, nbits: 0 }
    }

    /// Computes: appends lowest `bits` (1..=56) of val LSB-first.
    /// Takes: value val and bit width bits.
    /// Assumes: bits in 1..=56, otherwise returns false.
    /// Returns: true on success, false on invalid width.
    pub fn write(&mut self, val: u64, bits: u32) -> bool {
        if bits == 0 || bits > 56 {
            return false;
        }
        let mask = (1u64 << bits) - 1;
        self.acc |= (val & mask) << self.nbits;
        self.nbits += bits;
        while self.nbits >= 8 {
            self.buf.push((self.acc & 0xFF) as u8);
            self.acc >>= 8;
            self.nbits -= 8;
        }
        true
    }

    /// Computes: zero-pads any partial final byte and returns the encoded byte vector.
    /// Takes: consumes self.
    /// Assumes: all intended fields have been written.
    /// Returns: Vec<u8> containing the packed stream.
    pub fn finish(mut self) -> Vec<u8> {
        if self.nbits > 0 {
            self.buf.push((self.acc & 0xFF) as u8);
            self.acc = 0;
            self.nbits = 0;
        }
        self.buf
    }
}

impl<'a> BitReader<'a> {
    /// Computes: constructs an LSB-first bit reader over a byte slice.
    /// Takes: input slice data.
    /// Assumes: data contains LSB-first packed bytes.
    /// Returns: initialized BitReader.
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0, acc: 0, nbits: 0 }
    }

    /// Computes: returns unread bit count remaining in the stream.
    /// Takes: shared reference to self.
    /// Assumes: initialized reader.
    /// Returns: remaining bit count.
    pub fn remaining_bits(&self) -> usize {
        (self.data.len() - self.pos) * 8 + self.nbits as usize
    }

    /// Computes: extracts `bits` (1..=56) LSB-first from the stream.
    /// Takes: bit width bits.
    /// Assumes: bits in 1..=56 and enough bits remain; preserves state on error.
    /// Returns: Some(value) or None on invalid width or EOF.
    pub fn read(&mut self, bits: u32) -> Option<u64> {
        if bits == 0 || bits > 56 {
            return None;
        }
        if self.nbits < bits {
            let need = ((bits - self.nbits + 7) / 8) as usize;
            if self.data.len() - self.pos < need {
                return None;
            }
            while self.nbits < bits {
                self.acc |= (self.data[self.pos] as u64) << self.nbits;
                self.pos += 1;
                self.nbits += 8;
            }
        }
        let mask = (1u64 << bits) - 1;
        let out = self.acc & mask;
        self.acc >>= bits;
        self.nbits -= bits;
        Some(out)
    }
}
""".strip() + "\n"

_BP_RS_HARNESS = r"""
mod candidate;
use candidate::{BitReader, BitWriter};

fn xorshift64(st: &mut u64) -> u64 {
    let mut x = *st;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *st = x;
    x
}

fn main() {
    let mut empty = BitWriter::new();
    assert!(!empty.write(1, 0) && !empty.write(1, 57) && !empty.write(1, 64));
    assert!(empty.finish().is_empty());

    let mut w = BitWriter::new();
    assert!(w.write(0xFF, 3));
    assert!(w.write(0x1A, 5));
    assert!(w.write(0xF9, 4));
    let bytes = w.finish();
    assert_eq!(bytes, vec![0xD7u8, 0x09u8]);

    let mut r = BitReader::new(&bytes);
    assert_eq!(r.remaining_bits(), 16);
    assert_eq!(r.read(0), None);
    assert_eq!(r.read(57), None);
    assert_eq!(r.read(3), Some(7));
    assert_eq!(r.read(5), Some(0x1A));
    assert_eq!(r.read(4), Some(0x09));
    assert_eq!(r.remaining_bits(), 4);
    assert_eq!(r.read(5), None);
    assert_eq!(r.read(4), Some(0));
    assert_eq!(r.remaining_bits(), 0);
    assert_eq!(r.read(1), None);

    let mut w2 = BitWriter::new();
    let big1: u64 = 0x00FEDCBA98765432;
    let big2: u64 = 0x000123456789ABCD;
    assert!(w2.write(5, 3) && w2.write(big1, 56) && w2.write(19, 5) && w2.write(big2, 56));
    let b2 = w2.finish();
    assert_eq!(b2.len(), 15);
    let mut r2 = BitReader::new(&b2);
    assert_eq!(r2.read(3), Some(5));
    assert_eq!(r2.read(56), Some(big1));
    assert_eq!(r2.read(5), Some(19));
    assert_eq!(r2.read(56), Some(big2));
    assert_eq!(r2.read(1), None);

    let n = 20_000usize;
    let mut vals = Vec::with_capacity(n);
    let mut widths = Vec::with_capacity(n);
    let mut rng: u64 = 0x9E3779B97F4A7C15;
    let mut ws = BitWriter::new();
    for _ in 0..n {
        let b = (xorshift64(&mut rng) % 56) as u32 + 1;
        let raw = xorshift64(&mut rng);
        widths.push(b);
        vals.push(raw & ((1u64 << b) - 1));
        assert!(ws.write(raw, b));
    }
    let bs = ws.finish();
    let mut rs = BitReader::new(&bs);
    for i in 0..n {
        assert_eq!(rs.read(widths[i]), Some(vals[i]));
    }
    let rem = rs.remaining_bits();
    assert!(rem < 8);
    if rem > 0 {
        assert_eq!(rs.read((rem + 1) as u32), None);
        assert_eq!(rs.read(rem as u32), Some(0));
    }
    assert_eq!(rs.read(1), None);
    println!("OK");
}
""".strip() + "\n"

_BP_GO_IFACE = r"""
package main

// LSB-first arbitrary bit-width (1..56) writer and reader (do NOT define func main).
type BitWriter struct { /* fields */ }
type BitReader struct { /* fields */ }

func NewBitWriter() *BitWriter
// Write appends lowest `bits` (1..56) of val LSB-first; returns error on invalid width.
func (w *BitWriter) Write(val uint64, bits uint) error
// Finish flushes any partial final byte (zero-padded) and returns encoded bytes.
func (w *BitWriter) Finish() []byte

func NewBitReader(data []byte) *BitReader
// Read extracts `bits` (1..56) LSB-first; returns error on invalid width or EOF.
func (r *BitReader) Read(bits uint) (uint64, error)
func (r *BitReader) RemainingBits() int
""".strip() + "\n"

_BP_GO_REF = r"""
package main

import "errors"

type BitWriter struct {
	buf   []byte
	acc   uint64
	nbits uint
}

type BitReader struct {
	data  []byte
	pos   int
	acc   uint64
	nbits uint
}

// NewBitWriter computes an empty LSB-first bit writer.
// Takes: no arguments. Assumes: none. Returns: initialized *BitWriter.
func NewBitWriter() *BitWriter {
	return &BitWriter{}
}

// Write computes LSB-first bit packing of lowest `bits` (1..56) of val.
// Takes: value val and bit width bits. Assumes: bits in 1..56. Returns: nil or error.
func (w *BitWriter) Write(val uint64, bits uint) error {
	if bits == 0 || bits > 56 {
		return errors.New("invalid bit width")
	}
	mask := (uint64(1) << bits) - 1
	w.acc |= (val & mask) << w.nbits
	w.nbits += bits
	for w.nbits >= 8 {
		w.buf = append(w.buf, byte(w.acc&0xFF))
		w.acc >>= 8
		w.nbits -= 8
	}
	return nil
}

// Finish computes final zero-padded byte flush and returns the encoded byte slice.
// Takes: receiver w. Assumes: w is initialized. Returns: copy of encoded bytes.
func (w *BitWriter) Finish() []byte {
	if w.nbits > 0 {
		w.buf = append(w.buf, byte(w.acc&0xFF))
		w.acc = 0
		w.nbits = 0
	}
	out := make([]byte, len(w.buf))
	copy(out, w.buf)
	return out
}

// NewBitReader computes an LSB-first bit reader over data.
// Takes: byte slice data. Assumes: data holds LSB-first packed bits. Returns: *BitReader.
func NewBitReader(data []byte) *BitReader {
	return &BitReader{data: data}
}

// RemainingBits computes the unread bit count left in the stream.
// Takes: receiver r. Assumes: r is initialized. Returns: remaining bits as int.
func (r *BitReader) RemainingBits() int {
	return (len(r.data)-r.pos)*8 + int(r.nbits)
}

// Read computes extraction of `bits` (1..56) LSB-first from the stream.
// Takes: bit width bits. Assumes: bits in 1..56 with enough remaining bits. Returns: value or error.
func (r *BitReader) Read(bits uint) (uint64, error) {
	if bits == 0 || bits > 56 {
		return 0, errors.New("invalid bit width")
	}
	if r.nbits < bits {
		need := int((bits - r.nbits + 7) / 8)
		if len(r.data)-r.pos < need {
			return 0, errors.New("unexpected EOF")
		}
		for r.nbits < bits {
			r.acc |= uint64(r.data[r.pos]) << r.nbits
			r.pos++
			r.nbits += 8
		}
	}
	mask := (uint64(1) << bits) - 1
	out := r.acc & mask
	r.acc >>= bits
	r.nbits -= bits
	return out, nil
}
""".strip() + "\n"

_BP_GO_HARNESS = r"""
package main

import "syscall"

func must(cond bool, msg string) {
	if !cond {
		panic(msg)
	}
}

func xorshift64(st *uint64) uint64 {
	x := *st
	x ^= x << 13
	x ^= x >> 7
	x ^= x << 17
	*st = x
	return x
}

func main() {
	empty := NewBitWriter()
	must(empty.Write(1, 0) != nil && empty.Write(1, 57) != nil && empty.Write(1, 64) != nil, "badw")
	must(len(empty.Finish()) == 0, "empty")

	w := NewBitWriter()
	must(w.Write(0xFF, 3) == nil && w.Write(0x1A, 5) == nil && w.Write(0xF9, 4) == nil, "w3")
	bytes := w.Finish()
	must(len(bytes) == 2 && bytes[0] == 0xD7 && bytes[1] == 0x09, "layout")

	r := NewBitReader(bytes)
	must(r.RemainingBits() == 16, "rem16")
	_, err := r.Read(0)
	must(err != nil, "r0")
	_, err = r.Read(57)
	must(err != nil, "r57")
	v, err := r.Read(3)
	must(err == nil && v == 7, "v3")
	v, err = r.Read(5)
	must(err == nil && v == 0x1A, "v5")
	v, err = r.Read(4)
	must(err == nil && v == 0x09, "v4")
	must(r.RemainingBits() == 4, "rem4")
	_, err = r.Read(5)
	must(err != nil, "eof5")
	v, err = r.Read(4)
	must(err == nil && v == 0, "pad4")
	must(r.RemainingBits() == 0, "rem0")
	_, err = r.Read(1)
	must(err != nil, "eof1")

	w2 := NewBitWriter()
	const big1 uint64 = 0x00FEDCBA98765432
	const big2 uint64 = 0x000123456789ABCD
	must(w2.Write(5, 3) == nil && w2.Write(big1, 56) == nil && w2.Write(19, 5) == nil && w2.Write(big2, 56) == nil, "bigw")
	b2 := w2.Finish()
	must(len(b2) == 15, "b2len")
	r2 := NewBitReader(b2)
	v, err = r2.Read(3)
	must(err == nil && v == 5, "b2_1")
	v, err = r2.Read(56)
	must(err == nil && v == big1, "b2_2")
	v, err = r2.Read(5)
	must(err == nil && v == 19, "b2_3")
	v, err = r2.Read(56)
	must(err == nil && v == big2, "b2_4")
	_, err = r2.Read(1)
	must(err != nil, "b2_eof")

	const N = 20000
	vals := make([]uint64, N)
	widths := make([]uint, N)
	var rng uint64 = 0x9E3779B97F4A7C15
	ws := NewBitWriter()
	for i := 0; i < N; i++ {
		b := uint(xorshift64(&rng)%56) + 1
		raw := xorshift64(&rng)
		widths[i] = b
		vals[i] = raw & ((uint64(1) << b) - 1)
		must(ws.Write(raw, b) == nil, "sw")
	}
	bs := ws.Finish()
	rs := NewBitReader(bs)
	for i := 0; i < N; i++ {
		got, e := rs.Read(widths[i])
		must(e == nil && got == vals[i], "sr")
	}
	rem := rs.RemainingBits()
	must(rem < 8, "srem")
	if rem > 0 {
		_, e := rs.Read(uint(rem + 1))
		must(e != nil, "srem_eof")
		got, e := rs.Read(uint(rem))
		must(e == nil && got == 0, "srem_zero")
	}
	_, err = rs.Read(1)
	must(err != nil, "send")
	_, _ = syscall.Write(1, []byte("OK\n"))
}
""".strip() + "\n"

_BP_PY_IFACE = r"""
class BitWriter:
    def __init__(self) -> None: ...
    # Append lowest `bits` (1..56) of val LSB-first; raise ValueError on invalid width.
    def write(self, val: int, bits: int) -> None: ...
    # Flush any partial final byte with zero padding and return encoded bytes.
    def finish(self) -> bytes: ...

class BitReader:
    def __init__(self, data: bytes) -> None: ...
    # Read `bits` (1..56) LSB-first; raise ValueError on invalid width or EOFError on EOF.
    def read(self, bits: int) -> int: ...
    def remaining_bits(self) -> int: ...
""".strip() + "\n"

_BP_PY_REF = r'''
class BitWriter:
    def __init__(self) -> None:
        """Computes: initializes an empty LSB-first bit writer.
        Takes: no arguments.
        Assumes: none.
        Returns: None.
        """
        self._buf = bytearray()
        self._acc = 0
        self._nbits = 0

    def write(self, val: int, bits: int) -> None:
        """Computes: packs the lowest `bits` (1..56) of val LSB-first into the stream.
        Takes: integer val and bit width bits.
        Assumes: 1 <= bits <= 56, else raises ValueError.
        Returns: None.
        """
        if bits < 1 or bits > 56:
            raise ValueError("bit width must be in 1..56")
        mask = (1 << bits) - 1
        self._acc |= (val & mask) << self._nbits
        self._nbits += bits
        while self._nbits >= 8:
            self._buf.append(self._acc & 0xFF)
            self._acc >>= 8
            self._nbits -= 8

    def finish(self) -> bytes:
        """Computes: zero-pads any partial final byte and returns the encoded bytes.
        Takes: no arguments.
        Assumes: writer is initialized.
        Returns: immutable bytes object of packed stream.
        """
        if self._nbits > 0:
            self._buf.append(self._acc & 0xFF)
            self._acc = 0
            self._nbits = 0
        return bytes(self._buf)


class BitReader:
    def __init__(self, data: bytes) -> None:
        """Computes: initializes an LSB-first bit reader over data.
        Takes: bytes object data.
        Assumes: data contains LSB-first packed bytes.
        Returns: None.
        """
        self._data = data
        self._pos = 0
        self._acc = 0
        self._nbits = 0

    def remaining_bits(self) -> int:
        """Computes: returns unread bit count remaining in the stream.
        Takes: no arguments.
        Assumes: reader is initialized.
        Returns: non-negative integer count of remaining bits.
        """
        return (len(self._data) - self._pos) * 8 + self._nbits

    def read(self, bits: int) -> int:
        """Computes: extracts `bits` (1..56) LSB-first from the stream.
        Takes: bit width bits.
        Assumes: 1 <= bits <= 56 and enough bits remain; preserves position on error.
        Returns: unsigned integer value extracted from the stream.
        """
        if bits < 1 or bits > 56:
            raise ValueError("bit width must be in 1..56")
        if self._nbits < bits:
            need = (bits - self._nbits + 7) // 8
            if len(self._data) - self._pos < need:
                raise EOFError("unexpected end of bit stream")
            while self._nbits < bits:
                self._acc |= self._data[self._pos] << self._nbits
                self._pos += 1
                self._nbits += 8
        mask = (1 << bits) - 1
        out = self._acc & mask
        self._acc >>= bits
        self._nbits -= bits
        return out
'''.strip() + "\n"

_BP_PY_HARNESS = r"""
import candidate


def xorshift64(st: int) -> int:
    mask = (1 << 64) - 1
    st ^= (st << 13) & mask
    st ^= st >> 7
    st ^= (st << 17) & mask
    return st


empty = candidate.BitWriter()
for bad in (0, -1, 57, 64):
    try:
        empty.write(1, bad)
        raise AssertionError(f"bad_w:{bad}")
    except ValueError:
        pass
assert empty.finish() == b""

w = candidate.BitWriter()
w.write(0xFF, 3)
w.write(0x1A, 5)
w.write(0xF9, 4)
data = w.finish()
assert data == bytes([0xD7, 0x09]), data

r = candidate.BitReader(data)
assert r.remaining_bits() == 16
for bad in (0, -2, 57, 64):
    try:
        r.read(bad)
        raise AssertionError(f"bad_r:{bad}")
    except ValueError:
        pass
assert r.read(3) == 7
assert r.read(5) == 0x1A
assert r.read(4) == 0x09
assert r.remaining_bits() == 4
try:
    r.read(5)
    raise AssertionError("eof5")
except EOFError:
    pass
assert r.read(4) == 0
assert r.remaining_bits() == 0
try:
    r.read(1)
    raise AssertionError("eof1")
except EOFError:
    pass

w2 = candidate.BitWriter()
big1 = 0x00FEDCBA98765432
big2 = 0x000123456789ABCD
w2.write(5, 3)
w2.write(big1, 56)
w2.write(19, 5)
w2.write(big2, 56)
b2 = w2.finish()
assert len(b2) == 15
r2 = candidate.BitReader(b2)
assert (r2.read(3), r2.read(56), r2.read(5), r2.read(56)) == (5, big1, 19, big2)

n = 20000
vals = []
widths = []
rng = 0x9E3779B97F4A7C15
ws = candidate.BitWriter()
for _ in range(n):
    rng = xorshift64(rng)
    b = (rng % 56) + 1
    rng = xorshift64(rng)
    widths.append(b)
    vals.append(rng & ((1 << b) - 1))
    ws.write(rng, b)
bs = ws.finish()
rs = candidate.BitReader(bs)
for exp, b in zip(vals, widths):
    assert rs.read(b) == exp
rem = rs.remaining_bits()
assert rem < 8
if rem > 0:
    try:
        rs.read(rem + 1)
        raise AssertionError("srem_eof")
    except EOFError:
        pass
    assert rs.read(rem) == 0
try:
    rs.read(1)
    raise AssertionError("send")
except EOFError:
    pass
print("OK")
""".strip() + "\n"


# ===========================================================================
# Train Module: csv_row_parser — Strict RFC-4180 Single-Row CSV Parser
# ===========================================================================

_CSV_H = r"""
#ifndef CSVROW_H
#define CSVROW_H

#include <stddef.h>

typedef struct {
    char **fields;
    size_t count;
} CsvRow;

/* Parse one RFC-4180 CSV line into out (empty line -> count 0).
 * Returns 0 on success, -1 on syntax error or allocation failure. */
int csv_parse_row(const char *line, CsvRow *out);
/* Free all heap allocations owned by row and reset to empty. */
void csv_row_free(CsvRow *row);

#endif
""".strip() + "\n"

_CSV_C_REF = r"""
#include "csvrow.h"

#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

/**
 * Computes: appends one character to a dynamically growing NUL-terminated buffer.
 * Takes: buffer pointer, length pointer, capacity pointer, and char ch.
 * Assumes: all pointers are non-null.
 * Returns: true on success, false on allocation failure.
 */
static bool str_push(char **buf, size_t *len, size_t *cap, char ch) {
    if (*len + 1u >= *cap) {
        size_t ncap = *cap ? *cap * 2u : 16u;
        char *nbuf = (char *)realloc(*buf, ncap);
        if (!nbuf) return false;
        *buf = nbuf;
        *cap = ncap;
    }
    (*buf)[(*len)++] = ch;
    return true;
}

/**
 * Computes: appends one parsed field string into the CsvRow dynamic array.
 * Takes: row pointer, capacity pointer, and heap-owned field string.
 * Assumes: row and cap are non-null.
 * Returns: true on success, false on allocation failure.
 */
static bool row_push(CsvRow *row, size_t *cap, char *field) {
    if (row->count == *cap) {
        size_t ncap = *cap ? *cap * 2u : 8u;
        char **nf = (char **)realloc(row->fields, ncap * sizeof(char *));
        if (!nf) return false;
        row->fields = nf;
        *cap = ncap;
    }
    row->fields[row->count++] = field;
    return true;
}

/**
 * Computes: parses a quoted RFC-4180 field, unescaping doubled quotes.
 * Takes: cursor pointer p and output status flag ok.
 * Assumes: **p == '"' on entry.
 * Returns: heap-allocated field string on success, or NULL with *ok=false on error.
 */
static char *parse_quoted(const char **p, bool *ok) {
    (*p)++;
    char *buf = (char *)malloc(16u);
    if (!buf) {
        *ok = false;
        return NULL;
    }
    size_t len = 0, cap = 16u;
    while (**p != '\0') {
        char ch = *(*p)++;
        if (ch == '"') {
            if (**p != '"') {
                if (**p != '\0' && **p != ',') break;
                buf[len] = '\0';
                *ok = true;
                return buf;
            }
            (*p)++;
        }
        if (!str_push(&buf, &len, &cap, ch)) {
            free(buf);
            *ok = false;
            return NULL;
        }
    }
    free(buf);
    *ok = false;
    return NULL;
}

/**
 * Computes: parses an unquoted RFC-4180 field up to the next comma or end of line.
 * Takes: cursor pointer p and output status flag ok.
 * Assumes: **p != '"' on entry; rejects embedded quotes.
 * Returns: heap-allocated field string on success, or NULL with *ok=false on error.
 */
static char *parse_unquoted(const char **p, bool *ok) {
    const char *start = *p;
    while (**p != '\0' && **p != ',') {
        if (**p == '"') {
            *ok = false;
            return NULL;
        }
        (*p)++;
    }
    size_t n = (size_t)(*p - start);
    char *s = (char *)malloc(n + 1u);
    if (!s) {
        *ok = false;
        return NULL;
    }
    if (n > 0u) memcpy(s, start, n);
    s[n] = '\0';
    *ok = true;
    return s;
}

/**
 * Computes: releases all field strings and array storage owned by a CsvRow.
 * Takes: row pointer.
 * Assumes: row was populated by csv_parse_row or zero-initialized.
 * Returns: void.
 */
void csv_row_free(CsvRow *row) {
    if (!row) return;
    for (size_t i = 0; i < row->count; i++) {
        free(row->fields[i]);
    }
    free(row->fields);
    row->fields = NULL;
    row->count = 0;
}

/**
 * Computes: splits one RFC-4180 CSV line into heap-allocated fields.
 * Takes: NUL-terminated line string and output CsvRow pointer out.
 * Assumes: out is non-null and not holding unfreed fields.
 * Returns: 0 on success, -1 on syntax error or allocation failure.
 */
int csv_parse_row(const char *line, CsvRow *out) {
    if (!out) return -1;
    out->fields = NULL;
    out->count = 0;
    if (!line) return -1;
    if (*line == '\0') return 0;

    size_t cap = 0;
    const char *p = line;
    for (;;) {
        bool ok = false;
        char *field = (*p == '"') ? parse_quoted(&p, &ok) : parse_unquoted(&p, &ok);
        if (!ok || !row_push(out, &cap, field)) {
            free(field);
            csv_row_free(out);
            return -1;
        }
        if (*p == ',') {
            p++;
            continue;
        }
        if (*p == '\0') return 0;
        csv_row_free(out);
        return -1;
    }
}
""".strip() + "\n"

_CSV_C_HARNESS = r"""
#include "csvrow.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void check_row(const char *line, const char *const *exp, size_t n) {
    CsvRow r;
    assert(csv_parse_row(line, &r) == 0);
    assert(r.count == n);
    for (size_t i = 0; i < n; i++) {
        assert(strcmp(r.fields[i], exp[i]) == 0);
    }
    csv_row_free(&r);
}

static void check_bad(const char *line) {
    CsvRow r;
    assert(csv_parse_row(line, &r) == -1);
    assert(r.count == 0 && r.fields == NULL);
}

int main(void) {
    check_row("", NULL, 0);
    const char *e1[] = {"hello"};
    check_row("hello", e1, 1);
    const char *e2[] = {"a", "b", ""};
    check_row("a,b,", e2, 3);
    const char *e3[] = {"", "a", "b"};
    check_row(",a,b", e3, 3);
    const char *e4[] = {"", ""};
    check_row(",", e4, 2);
    const char *e5[] = {"", "", ""};
    check_row(",,", e5, 3);
    const char *e6[] = {""};
    check_row("\"\"", e6, 1);
    const char *e7[] = {"\""};
    check_row("\"\"\"\"", e7, 1);
    const char *e8[] = {"a,b", "c\"d", "e"};
    check_row("\"a,b\",\"c\"\"d\",e", e8, 3);
    const char *e9[] = {"", "a,b,c", "\"", "x"};
    check_row("\"\",\"a,b,c\",\"\"\"\",\"x\"", e9, 4);
    const char *e10[] = {" a ", " b "};
    check_row(" a , b ", e10, 2);
    const char *e11[] = {"a\"b\"", "z"};
    check_row("\"a\"\"b\"\"\",z", e11, 2);
    const char *e12[] = {"a", "", ""};
    check_row("\"a\",,", e12, 3);

    check_bad("\"unclosed");
    check_bad("a,\"unclosed");
    check_bad("\"escaped\"\"");
    check_bad("\"a\"b,c");
    check_bad("\"a\" ,b");
    check_bad("a\"b,c");
    check_bad(" \"a\"");

    /* Large 10,000-field linear stress test */
    const size_t NF = 10000;
    size_t bcap = NF * 20u;
    char *big = (char *)malloc(bcap);
    assert(big);
    size_t blen = 0;
    for (size_t i = 0; i < NF; i++) {
        if (i > 0) big[blen++] = ',';
        const char *tok = (i % 4 == 0) ? "\"x,y\"" : (i % 4 == 1) ? "\"q\"\"r\"" : (i % 4 == 2) ? "" : "plain";
        size_t tl = strlen(tok);
        memcpy(big + blen, tok, tl);
        blen += tl;
    }
    big[blen] = '\0';
    CsvRow br;
    assert(csv_parse_row(big, &br) == 0 && br.count == NF);
    for (size_t i = 0; i < NF; i++) {
        const char *want = (i % 4 == 0) ? "x,y" : (i % 4 == 1) ? "q\"r" : (i % 4 == 2) ? "" : "plain";
        assert(strcmp(br.fields[i], want) == 0);
    }
    csv_row_free(&br);
    free(big);
    puts("OK");
    return 0;
}
""".strip() + "\n"

_CSV_HPP = r"""
#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

/* Parse one RFC-4180 CSV line (empty input -> empty vector); return std::nullopt on syntax error. */
std::optional<std::vector<std::string>> csv_parse_row(std::string_view line);
""".strip() + "\n"

_CSV_CPP_REF = r"""
#include "csvrow.hpp"

/**
 * Computes: parses a quoted RFC-4180 CSV field starting at pos.
 * Takes: full line view and mutable index pos.
 * Assumes: pos < line.size() and line[pos] == '"'.
 * Returns: unescaped field string or std::nullopt on syntax error.
 */
static std::optional<std::string> parse_quoted(std::string_view line, std::size_t &pos) {
    ++pos;
    std::string out;
    while (pos < line.size()) {
        const char ch = line[pos++];
        if (ch == '"') {
            if (pos < line.size() && line[pos] == '"') {
                out.push_back('"');
                ++pos;
                continue;
            }
            if (pos < line.size() && line[pos] != ',') return std::nullopt;
            return out;
        }
        out.push_back(ch);
    }
    return std::nullopt;
}

/**
 * Computes: parses an unquoted RFC-4180 CSV field starting at pos.
 * Takes: full line view and mutable index pos.
 * Assumes: pos <= line.size() and not starting with '"'.
 * Returns: field string or std::nullopt if an unescaped quote appears.
 */
static std::optional<std::string> parse_unquoted(std::string_view line, std::size_t &pos) {
    const std::size_t start = pos;
    while (pos < line.size() && line[pos] != ',') {
        if (line[pos] == '"') return std::nullopt;
        ++pos;
    }
    return std::string(line.substr(start, pos - start));
}

/**
 * Computes: splits one RFC-4180 CSV line into fields with strict quote validation.
 * Takes: string_view line.
 * Assumes: arbitrary single-line text.
 * Returns: vector of parsed fields, or std::nullopt on malformed syntax.
 */
std::optional<std::vector<std::string>> csv_parse_row(std::string_view line) {
    std::vector<std::string> out;
    if (line.empty()) return out;

    std::size_t pos = 0;
    for (;;) {
        auto field = (pos < line.size() && line[pos] == '"')
            ? parse_quoted(line, pos)
            : parse_unquoted(line, pos);
        if (!field.has_value()) return std::nullopt;
        out.push_back(std::move(*field));
        if (pos == line.size()) return out;
        if (line[pos] != ',') return std::nullopt;
        ++pos;
    }
}
""".strip() + "\n"

_CSV_CPP_HARNESS = r"""
#include "csvrow.hpp"
#include <cassert>
#include <iostream>
#include <string>
#include <vector>

static void check_ok(std::string_view line, const std::vector<std::string> &exp) {
    auto res = csv_parse_row(line);
    assert(res.has_value() && *res == exp);
}

int main() {
    check_ok("", {});
    check_ok("hello", {"hello"});
    check_ok("a,b,", {"a", "b", ""});
    check_ok(",a,b", {"", "a", "b"});
    check_ok(",", {"", ""});
    check_ok(",,", {"", "", ""});
    check_ok("\"\"", {""});
    check_ok("\"\"\"\"", {"\""});
    check_ok("\"a,b\",\"c\"\"d\",e", {"a,b", "c\"d", "e"});
    check_ok("\"\",\"a,b,c\",\"\"\"\",\"x\"", {"", "a,b,c", "\"", "x"});
    check_ok(" a , b ", {" a ", " b "});
    check_ok("\"a\"\"b\"\"\",z", {"a\"b\"", "z"});
    check_ok("\"a\",,", {"a", "", ""});

    const char *bad[] = {
        "\"unclosed", "a,\"unclosed", "\"escaped\"\"",
        "\"a\"b,c", "\"a\" ,b", "a\"b,c", " \"a\""
    };
    for (const char *s : bad) assert(!csv_parse_row(s).has_value());

    constexpr std::size_t NF = 10000;
    std::string big;
    big.reserve(NF * 8);
    for (std::size_t i = 0; i < NF; ++i) {
        if (i > 0) big.push_back(',');
        if (i % 4 == 0) big += "\"x,y\"";
        else if (i % 4 == 1) big += "\"q\"\"r\"";
        else if (i % 4 == 3) big += "plain";
    }
    auto br = csv_parse_row(big);
    assert(br.has_value() && br->size() == NF);
    for (std::size_t i = 0; i < NF; ++i) {
        const char *want = (i % 4 == 0) ? "x,y" : (i % 4 == 1) ? "q\"r" : (i % 4 == 2) ? "" : "plain";
        assert((*br)[i] == want);
    }
    std::cout << "OK\n";
    return 0;
}
""".strip() + "\n"

_CSV_RS_IFACE = r"""
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum CsvError {
    /// Quoted field reached end of input without a closing quote.
    UnclosedQuote,
    /// Quote inside an unquoted field, or garbage after a closing quote.
    UnexpectedChar,
}

/// Parse one RFC-4180 CSV line (empty input -> empty Vec).
pub fn csv_parse_row(line: &str) -> Result<Vec<String>, CsvError>;
""".strip() + "\n"

_CSV_RS_REF = r"""
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum CsvError {
    UnclosedQuote,
    UnexpectedChar,
}

/// Computes: parses a quoted RFC-4180 CSV field starting at *pos.
/// Takes: full line slice and mutable byte index pos.
/// Assumes: *pos < line.len() and line.as_bytes()[*pos] == b'"'.
/// Returns: unescaped String or CsvError on syntax violation.
fn parse_quoted(line: &str, pos: &mut usize) -> Result<String, CsvError> {
    let b = line.as_bytes();
    *pos += 1;
    let mut out = String::new();
    let mut seg = *pos;
    while *pos < b.len() {
        if b[*pos] != b'"' {
            *pos += 1;
            continue;
        }
        out.push_str(&line[seg..*pos]);
        *pos += 1;
        if *pos < b.len() && b[*pos] == b'"' {
            out.push('"');
            *pos += 1;
            seg = *pos;
            continue;
        }
        if *pos < b.len() && b[*pos] != b',' {
            return Err(CsvError::UnexpectedChar);
        }
        return Ok(out);
    }
    Err(CsvError::UnclosedQuote)
}

/// Computes: parses an unquoted RFC-4180 CSV field up to the next comma or end.
/// Takes: full line slice and mutable byte index pos.
/// Assumes: *pos <= line.len() and not starting with '"'.
/// Returns: field String or CsvError::UnexpectedChar on embedded quote.
fn parse_unquoted(line: &str, pos: &mut usize) -> Result<String, CsvError> {
    let b = line.as_bytes();
    let start = *pos;
    while *pos < b.len() && b[*pos] != b',' {
        if b[*pos] == b'"' {
            return Err(CsvError::UnexpectedChar);
        }
        *pos += 1;
    }
    Ok(line[start..*pos].to_string())
}

/// Computes: splits one RFC-4180 CSV line into fields with strict quote checks.
/// Takes: string slice line.
/// Assumes: valid UTF-8 single-line CSV text.
/// Returns: Result<Vec<String>, CsvError>.
pub fn csv_parse_row(line: &str) -> Result<Vec<String>, CsvError> {
    if line.is_empty() {
        return Ok(Vec::new());
    }
    let b = line.as_bytes();
    let mut out = Vec::new();
    let mut pos = 0usize;
    loop {
        let field = if pos < b.len() && b[pos] == b'"' {
            parse_quoted(line, &mut pos)?
        } else {
            parse_unquoted(line, &mut pos)?
        };
        out.push(field);
        if pos == b.len() {
            return Ok(out);
        }
        if b[pos] != b',' {
            return Err(CsvError::UnexpectedChar);
        }
        pos += 1;
    }
}
""".strip() + "\n"

_CSV_RS_HARNESS = r"""
mod candidate;
use candidate::{csv_parse_row, CsvError};

fn ok(line: &str, exp: &[&str]) {
    let want: Vec<String> = exp.iter().map(|s| s.to_string()).collect();
    assert_eq!(csv_parse_row(line), Ok(want));
}

fn main() {
    ok("", &[]);
    ok("hello", &["hello"]);
    ok("a,b,", &["a", "b", ""]);
    ok(",a,b", &["", "a", "b"]);
    ok(",", &["", ""]);
    ok(",,", &["", "", ""]);
    ok("\"\"", &[""]);
    ok("\"\"\"\"", &["\""]);
    ok("\"a,b\",\"c\"\"d\",e", &["a,b", "c\"d", "e"]);
    ok("\"\",\"a,b,c\",\"\"\"\",\"x\"", &["", "a,b,c", "\"", "x"]);
    ok(" a , b ", &[" a ", " b "]);
    ok("\"a\"\"b\"\"\",z", &["a\"b\"", "z"]);
    ok("\"a\",,", &["a", "", ""]);

    assert_eq!(csv_parse_row("\"unclosed"), Err(CsvError::UnclosedQuote));
    assert_eq!(csv_parse_row("a,\"unclosed"), Err(CsvError::UnclosedQuote));
    assert_eq!(csv_parse_row("\"escaped\"\""), Err(CsvError::UnclosedQuote));
    assert_eq!(csv_parse_row("\"a\"b,c"), Err(CsvError::UnexpectedChar));
    assert_eq!(csv_parse_row("\"a\" ,b"), Err(CsvError::UnexpectedChar));
    assert_eq!(csv_parse_row("a\"b,c"), Err(CsvError::UnexpectedChar));
    assert_eq!(csv_parse_row(" \"a\""), Err(CsvError::UnexpectedChar));

    let nf = 10_000usize;
    let mut big = String::with_capacity(nf * 8);
    for i in 0..nf {
        if i > 0 { big.push(','); }
        match i % 4 {
            0 => big.push_str("\"x,y\""),
            1 => big.push_str("\"q\"\"r\""),
            2 => {}
            _ => big.push_str("plain"),
        }
    }
    let br = csv_parse_row(&big).unwrap();
    assert_eq!(br.len(), nf);
    for i in 0..nf {
        let want = match i % 4 { 0 => "x,y", 1 => "q\"r", 2 => "", _ => "plain" };
        assert_eq!(br[i], want);
    }
    println!("OK");
}
""".strip() + "\n"

_CSV_GO_IFACE = r"""
package main

// ParseCSVRow parses one RFC-4180 CSV line (empty input -> empty slice).
// Returns an error on unclosed quotes, quotes in unquoted fields, or garbage after closing quote.
// Do NOT define func main.
func ParseCSVRow(line string) ([]string, error)
""".strip() + "\n"

_CSV_GO_REF = r"""
package main

import "errors"

// parseQuoted computes one unescaped quoted RFC-4180 field starting at *pos.
// Takes: line string and index pointer pos. Assumes: line[*pos] == '"'. Returns: field or error.
func parseQuoted(line string, pos *int) (string, error) {
	*pos++
	var buf []byte
	seg := *pos
	for *pos < len(line) {
		if line[*pos] != '"' {
			*pos++
			continue
		}
		buf = append(buf, line[seg:*pos]...)
		*pos++
		if *pos < len(line) && line[*pos] == '"' {
			buf = append(buf, '"')
			*pos++
			seg = *pos
			continue
		}
		if *pos < len(line) && line[*pos] != ',' {
			return "", errors.New("garbage after closing quote")
		}
		return string(buf), nil
	}
	return "", errors.New("unclosed quote")
}

// parseUnquoted computes one plain RFC-4180 field up to the next comma or end.
// Takes: line string and index pointer pos. Assumes: not starting at '"'. Returns: field or error.
func parseUnquoted(line string, pos *int) (string, error) {
	start := *pos
	for *pos < len(line) && line[*pos] != ',' {
		if line[*pos] == '"' {
			return "", errors.New("quote in unquoted field")
		}
		*pos++
	}
	return line[start:*pos], nil
}

// ParseCSVRow computes RFC-4180 field splitting for a single CSV line.
// Takes: single-line string line. Assumes: arbitrary string input. Returns: fields slice or error.
func ParseCSVRow(line string) ([]string, error) {
	if len(line) == 0 {
		return []string{}, nil
	}
	var out []string
	pos := 0
	for {
		var (
			field string
			err   error
		)
		if pos < len(line) && line[pos] == '"' {
			field, err = parseQuoted(line, &pos)
		} else {
			field, err = parseUnquoted(line, &pos)
		}
		if err != nil {
			return nil, err
		}
		out = append(out, field)
		if pos == len(line) {
			return out, nil
		}
		if line[pos] != ',' {
			return nil, errors.New("expected comma")
		}
		pos++
	}
}
""".strip() + "\n"

_CSV_GO_HARNESS = r'''
package main

import "syscall"

func must(cond bool, msg string) {
	if !cond {
		panic(msg)
	}
}

func checkOK(line string, exp []string) {
	got, err := ParseCSVRow(line)
	must(err == nil && len(got) == len(exp), "len:"+line)
	for i := range exp {
		must(got[i] == exp[i], "val:"+line)
	}
}

func main() {
	checkOK("", []string{})
	checkOK("hello", []string{"hello"})
	checkOK("a,b,", []string{"a", "b", ""})
	checkOK(",a,b", []string{"", "a", "b"})
	checkOK(",", []string{"", ""})
	checkOK(",,", []string{"", "", ""})
	checkOK(`""`, []string{""})
	checkOK(`""""`, []string{`"`})
	checkOK(`"a,b","c""d",e`, []string{"a,b", `c"d`, "e"})
	checkOK(`"","a,b,c","""","x"`, []string{"", "a,b,c", `"`, "x"})
	checkOK(" a , b ", []string{" a ", " b "})
	checkOK(`"a""b""",z`, []string{`a"b"`, "z"})
	checkOK(`"a",,`, []string{"a", "", ""})

	bad := []string{`"unclosed`, `a,"unclosed`, `"escaped""`, `"a"b,c`, `"a" ,b`, `a"b,c`, ` "a"`}
	for _, s := range bad {
		_, err := ParseCSVRow(s)
		must(err != nil, "bad:"+s)
	}

	const nf = 10000
	buf := make([]byte, 0, nf*8)
	for i := 0; i < nf; i++ {
		if i > 0 {
			buf = append(buf, ',')
		}
		switch i % 4 {
		case 0:
			buf = append(buf, `"x,y"`...)
		case 1:
			buf = append(buf, `"q""r"`...)
		case 3:
			buf = append(buf, "plain"...)
		}
	}
	br, err := ParseCSVRow(string(buf))
	must(err == nil && len(br) == nf, "big")
	wants := [4]string{"x,y", `q"r`, "", "plain"}
	for i := 0; i < nf; i++ {
		must(br[i] == wants[i%4], "bigv")
	}
	_, _ = syscall.Write(1, []byte("OK\n"))
}
'''.strip() + "\n"

_CSV_PY_IFACE = r"""
# Parse one RFC-4180 CSV line (empty input -> []).
# Raise ValueError on unclosed quotes, quotes in unquoted fields, or garbage after closing quote.
def parse_csv_row(line: str) -> list[str]: ...
""".strip() + "\n"

_CSV_PY_REF = r'''
def _parse_quoted(line: str, pos: int) -> tuple[str, int]:
    """Computes: parses a quoted RFC-4180 CSV field starting at pos.
    Takes: input string line and starting quote index pos.
    Assumes: pos < len(line) and line[pos] == '"'.
    Returns: tuple of (unescaped_field, next_index).
    """
    n = len(line)
    pos += 1
    parts: list[str] = []
    seg = pos
    while pos < n:
        if line[pos] != '"':
            pos += 1
            continue
        parts.append(line[seg:pos])
        pos += 1
        if pos < n and line[pos] == '"':
            parts.append('"')
            pos += 1
            seg = pos
            continue
        if pos < n and line[pos] != ",":
            raise ValueError("unexpected character after closing quote")
        return "".join(parts), pos
    raise ValueError("unclosed quoted field")


def _parse_unquoted(line: str, pos: int) -> tuple[str, int]:
    """Computes: parses an unquoted RFC-4180 CSV field up to the next comma or end.
    Takes: input string line and starting index pos.
    Assumes: pos <= len(line) and line does not start a quoted field at pos.
    Returns: tuple of (field_text, next_index).
    """
    n = len(line)
    start = pos
    while pos < n and line[pos] != ",":
        if line[pos] == '"':
            raise ValueError("unexpected quote in unquoted field")
        pos += 1
    return line[start:pos], pos


def parse_csv_row(line: str) -> list[str]:
    """Computes: splits a single RFC-4180 CSV line into fields with strict validation.
    Takes: single-line string line.
    Assumes: arbitrary single-line text; empty string yields [].
    Returns: list of parsed field strings, raising ValueError on malformed syntax.
    """
    n = len(line)
    if n == 0:
        return []
    out: list[str] = []
    pos = 0
    while True:
        if pos < n and line[pos] == '"':
            field, pos = _parse_quoted(line, pos)
        else:
            field, pos = _parse_unquoted(line, pos)
        out.append(field)
        if pos == n:
            return out
        if line[pos] != ",":
            raise ValueError("expected comma delimiter")
        pos += 1
'''.strip() + "\n"

_CSV_PY_HARNESS = r'''
import candidate

assert candidate.parse_csv_row("") == []
assert candidate.parse_csv_row("hello") == ["hello"]
assert candidate.parse_csv_row("a,b,") == ["a", "b", ""]
assert candidate.parse_csv_row(",a,b") == ["", "a", "b"]
assert candidate.parse_csv_row(",") == ["", ""]
assert candidate.parse_csv_row(",,") == ["", "", ""]
assert candidate.parse_csv_row('""') == [""]
assert candidate.parse_csv_row('""""') == ['"']
assert candidate.parse_csv_row('"a,b","c""d",e') == ["a,b", 'c"d', "e"]
assert candidate.parse_csv_row('"","a,b,c","""","x"') == ["", "a,b,c", '"', "x"]
assert candidate.parse_csv_row(" a , b ") == [" a ", " b "]
assert candidate.parse_csv_row('"a""b""",z') == ['a"b"', "z"]
assert candidate.parse_csv_row('"a",,') == ["a", "", ""]

for bad in ('"unclosed', 'a,"unclosed', '"escaped""', '"a"b,c', '"a" ,b', 'a"b,c', ' "a"'):
    try:
        candidate.parse_csv_row(bad)
        raise AssertionError(f"bad:{bad}")
    except ValueError:
        pass

nf = 10000
toks = ['"x,y"', '"q""r"', "", "plain"]
wants = ["x,y", 'q"r', "", "plain"]
big = ",".join(toks[i % 4] for i in range(nf))
res = candidate.parse_csv_row(big)
assert len(res) == nf
for i, v in enumerate(res):
    assert v == wants[i % 4]
print("OK")
'''.strip() + "\n"


# ===========================================================================
# Train Module: sliding_window_extrema — O(N) Monotonic-Deque Window Min & Max
# ===========================================================================

_SWE_H = r"""
#ifndef WINEXTREMA_H
#define WINEXTREMA_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    int64_t min_val;
    int64_t max_val;
} WindowExtrema;

/* Compute (min, max) for every contiguous window of length k in vals[0..n).
 * Writes n - k + 1 entries into out and returns that count; returns 0 if k == 0 or k > n. */
size_t window_extrema(const int64_t *vals, size_t n, size_t k, WindowExtrema *out);

#endif
""".strip() + "\n"

_SWE_C_REF = r"""
#include "winextrema.h"

#include <stdlib.h>

/**
 * Computes: O(N) sliding window minimum and maximum using two monotonic index deques.
 * Takes: input array vals of length n, window width k, and output buffer out.
 * Assumes: out has room for at least n - k + 1 entries whenever 1 <= k <= n.
 * Returns: number of windows written (n - k + 1), or 0 if k == 0, k > n, or alloc fails.
 */
size_t window_extrema(const int64_t *vals, size_t n, size_t k, WindowExtrema *out) {
    if (!vals || !out || k == 0u || k > n) return 0u;
    size_t *mem = (size_t *)malloc(2u * n * sizeof(size_t));
    if (!mem) return 0u;

    size_t *min_dq = mem;
    size_t *max_dq = mem + n;
    size_t min_h = 0, min_t = 0;
    size_t max_h = 0, max_t = 0;

    for (size_t i = 0; i < n; i++) {
        if (i >= k && min_dq[min_h] <= i - k) min_h++;
        while (min_h < min_t && vals[min_dq[min_t - 1u]] >= vals[i]) min_t--;
        min_dq[min_t++] = i;

        if (i >= k && max_dq[max_h] <= i - k) max_h++;
        while (max_h < max_t && vals[max_dq[max_t - 1u]] <= vals[i]) max_t--;
        max_dq[max_t++] = i;

        if (i + 1u >= k) {
            size_t idx = i + 1u - k;
            out[idx].min_val = vals[min_dq[min_h]];
            out[idx].max_val = vals[max_dq[max_h]];
        }
    }

    free(mem);
    return n - k + 1u;
}
""".strip() + "\n"

_SWE_C_HARNESS = r"""
#include "winextrema.h"
#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>

static uint64_t xorshift64(uint64_t *st) {
    uint64_t x = *st;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *st = x;
    return x;
}

static void verify_prefix_suffix(const int64_t *a, size_t n, size_t k) {
    size_t m = n - k + 1u;
    WindowExtrema *out = (WindowExtrema *)malloc(m * sizeof(WindowExtrema));
    int64_t *pmin = (int64_t *)malloc(n * sizeof(int64_t));
    int64_t *pmax = (int64_t *)malloc(n * sizeof(int64_t));
    int64_t *smin = (int64_t *)malloc(n * sizeof(int64_t));
    int64_t *smax = (int64_t *)malloc(n * sizeof(int64_t));
    assert(out && pmin && pmax && smin && smax);

    assert(window_extrema(a, n, k, out) == m);
    for (size_t i = 0; i < n; i++) {
        if (i % k == 0u) {
            pmin[i] = pmax[i] = a[i];
        } else {
            pmin[i] = a[i] < pmin[i - 1u] ? a[i] : pmin[i - 1u];
            pmax[i] = a[i] > pmax[i - 1u] ? a[i] : pmax[i - 1u];
        }
    }
    for (size_t i = n; i-- > 0;) {
        if (i + 1u == n || (i + 1u) % k == 0u) {
            smin[i] = smax[i] = a[i];
        } else {
            smin[i] = a[i] < smin[i + 1u] ? a[i] : smin[i + 1u];
            smax[i] = a[i] > smax[i + 1u] ? a[i] : smax[i + 1u];
        }
    }
    for (size_t i = 0; i < m; i++) {
        size_t j = i + k - 1u;
        int64_t lo = smin[i] < pmin[j] ? smin[i] : pmin[j];
        int64_t hi = smax[i] > pmax[j] ? smax[i] : pmax[j];
        assert(out[i].min_val == lo && out[i].max_val == hi);
    }
    free(out);
    free(pmin);
    free(pmax);
    free(smin);
    free(smax);
}

int main(void) {
    WindowExtrema small[16];
    const int64_t arr[] = {INT64_MIN, 5000000000LL, -5000000000LL, INT64_MAX, 5000000000LL, 0LL};
    assert(window_extrema(arr, 6, 0, small) == 0);
    assert(window_extrema(arr, 6, 7, small) == 0);
    assert(window_extrema(NULL, 0, 1, small) == 0);

    assert(window_extrema(arr, 6, 1, small) == 6);
    for (size_t i = 0; i < 6; i++) {
        assert(small[i].min_val == arr[i] && small[i].max_val == arr[i]);
    }
    assert(window_extrema(arr, 6, 6, small) == 1);
    assert(small[0].min_val == INT64_MIN && small[0].max_val == INT64_MAX);
    verify_prefix_suffix(arr, 6, 3);

    uint64_t rng = 0xD1B54A32D192ED03ULL;
    const size_t N1 = 100000;
    int64_t *big1 = (int64_t *)malloc(N1 * sizeof(int64_t));
    assert(big1);
    for (size_t i = 0; i < N1; i++) big1[i] = (int64_t)xorshift64(&rng);
    verify_prefix_suffix(big1, N1, 2000);
    free(big1);

    const size_t N2 = 500000;
    int64_t *big2 = (int64_t *)malloc(N2 * sizeof(int64_t));
    assert(big2);
    for (size_t i = 0; i < N2; i++) big2[i] = (int64_t)xorshift64(&rng);
    verify_prefix_suffix(big2, N2, 100000);
    free(big2);

    puts("OK");
    return 0;
}
""".strip() + "\n"

_SWE_HPP = r"""
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

struct WindowExtrema {
    std::int64_t min_val;
    std::int64_t max_val;
};

/* Compute (min, max) for every contiguous window of length k; empty if k == 0 or k > vals.size(). */
std::vector<WindowExtrema> window_extrema(const std::vector<std::int64_t> &vals, std::size_t k);
""".strip() + "\n"

_SWE_CPP_REF = r"""
#include "winextrema.hpp"

/**
 * Computes: O(N) sliding-window minimum and maximum via monotonic index deques.
 * Takes: input vector vals and window length k.
 * Assumes: arbitrary signed 64-bit values; returns empty vector if k == 0 or k > vals.size().
 * Returns: vector of WindowExtrema for each contiguous window of length k.
 */
std::vector<WindowExtrema> window_extrema(const std::vector<std::int64_t> &vals, std::size_t k) {
    const std::size_t n = vals.size();
    if (k == 0u || k > n) return {};

    std::vector<std::size_t> min_dq(n);
    std::vector<std::size_t> max_dq(n);
    std::vector<WindowExtrema> out(n - k + 1u);
    std::size_t min_h = 0, min_t = 0;
    std::size_t max_h = 0, max_t = 0;

    for (std::size_t i = 0; i < n; ++i) {
        if (i >= k && min_dq[min_h] <= i - k) ++min_h;
        while (min_h < min_t && vals[min_dq[min_t - 1u]] >= vals[i]) --min_t;
        min_dq[min_t++] = i;

        if (i >= k && max_dq[max_h] <= i - k) ++max_h;
        while (max_h < max_t && vals[max_dq[max_t - 1u]] <= vals[i]) --max_t;
        max_dq[max_t++] = i;

        if (i + 1u >= k) {
            out[i + 1u - k] = WindowExtrema{vals[min_dq[min_h]], vals[max_dq[max_h]]};
        }
    }
    return out;
}
""".strip() + "\n"

_SWE_CPP_HARNESS = r"""
#include "winextrema.hpp"
#include <algorithm>
#include <cassert>
#include <iostream>
#include <limits>
#include <vector>

static std::uint64_t xorshift64(std::uint64_t &st) {
    st ^= st << 13;
    st ^= st >> 7;
    st ^= st << 17;
    return st;
}

static void verify(const std::vector<std::int64_t> &a, std::size_t k) {
    const std::size_t n = a.size();
    const std::size_t m = n - k + 1u;
    auto out = window_extrema(a, k);
    assert(out.size() == m);
    std::vector<std::int64_t> pmin(n), pmax(n), smin(n), smax(n);
    for (std::size_t i = 0; i < n; ++i) {
        pmin[i] = (i % k == 0u) ? a[i] : std::min(pmin[i - 1u], a[i]);
        pmax[i] = (i % k == 0u) ? a[i] : std::max(pmax[i - 1u], a[i]);
    }
    for (std::size_t i = n; i-- > 0;) {
        bool end_blk = (i + 1u == n) || ((i + 1u) % k == 0u);
        smin[i] = end_blk ? a[i] : std::min(smin[i + 1u], a[i]);
        smax[i] = end_blk ? a[i] : std::max(smax[i + 1u], a[i]);
    }
    for (std::size_t i = 0; i < m; ++i) {
        const std::size_t j = i + k - 1u;
        assert(out[i].min_val == std::min(smin[i], pmin[j]));
        assert(out[i].max_val == std::max(smax[i], pmax[j]));
    }
}

int main() {
    const auto lo64 = std::numeric_limits<std::int64_t>::min();
    const auto hi64 = std::numeric_limits<std::int64_t>::max();
    std::vector<std::int64_t> arr = {lo64, 5000000000LL, -5000000000LL, hi64, 5000000000LL, 0LL};
    assert(window_extrema({}, 0).empty() && window_extrema({}, 1).empty());
    assert(window_extrema(arr, 0).empty() && window_extrema(arr, 7).empty());

    auto k1 = window_extrema(arr, 1);
    assert(k1.size() == arr.size());
    for (std::size_t i = 0; i < arr.size(); ++i) assert(k1[i].min_val == arr[i] && k1[i].max_val == arr[i]);
    auto kn = window_extrema(arr, arr.size());
    assert(kn.size() == 1 && kn[0].min_val == lo64 && kn[0].max_val == hi64);
    verify(arr, 3);

    std::uint64_t rng = 0xD1B54A32D192ED03ULL;
    std::vector<std::int64_t> big1(100000);
    for (auto &v : big1) v = static_cast<std::int64_t>(xorshift64(rng));
    verify(big1, 2000);

    std::vector<std::int64_t> big2(500000);
    for (auto &v : big2) v = static_cast<std::int64_t>(xorshift64(rng));
    verify(big2, 100000);

    std::cout << "OK\n";
    return 0;
}
""".strip() + "\n"

_SWE_RS_IFACE = r"""
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct WindowExtrema {
    pub min_val: i64,
    pub max_val: i64,
}

/// Compute (min, max) for every contiguous window of length k; empty Vec if k == 0 or k > vals.len().
pub fn window_extrema(vals: &[i64], k: usize) -> Vec<WindowExtrema>;
""".strip() + "\n"

_SWE_RS_REF = r"""
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct WindowExtrema {
    pub min_val: i64,
    pub max_val: i64,
}

/// Computes: O(N) sliding-window minimum and maximum via monotonic index deques.
/// Takes: slice vals of signed 64-bit values and window width k.
/// Assumes: returns empty Vec when k == 0 or k > vals.len().
/// Returns: Vec<WindowExtrema> with one entry per contiguous window.
pub fn window_extrema(vals: &[i64], k: usize) -> Vec<WindowExtrema> {
    let n = vals.len();
    if k == 0 || k > n {
        return Vec::new();
    }
    let mut min_dq = vec![0usize; n];
    let mut max_dq = vec![0usize; n];
    let mut out = Vec::with_capacity(n - k + 1);
    let (mut min_h, mut min_t) = (0usize, 0usize);
    let (mut max_h, mut max_t) = (0usize, 0usize);

    for i in 0..n {
        if i >= k && min_dq[min_h] <= i - k {
            min_h += 1;
        }
        while min_h < min_t && vals[min_dq[min_t - 1]] >= vals[i] {
            min_t -= 1;
        }
        min_dq[min_t] = i;
        min_t += 1;

        if i >= k && max_dq[max_h] <= i - k {
            max_h += 1;
        }
        while max_h < max_t && vals[max_dq[max_t - 1]] <= vals[i] {
            max_t -= 1;
        }
        max_dq[max_t] = i;
        max_t += 1;

        if i + 1 >= k {
            out.push(WindowExtrema {
                min_val: vals[min_dq[min_h]],
                max_val: vals[max_dq[max_h]],
            });
        }
    }
    out
}
""".strip() + "\n"

_SWE_RS_HARNESS = r"""
mod candidate;
use candidate::{window_extrema, WindowExtrema};

fn xorshift64(st: &mut u64) -> u64 {
    let mut x = *st;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *st = x;
    x
}

fn verify(a: &[i64], k: usize) {
    let n = a.len();
    let m = n - k + 1;
    let out = window_extrema(a, k);
    assert_eq!(out.len(), m);
    let mut pmin = vec![0i64; n];
    let mut pmax = vec![0i64; n];
    let mut smin = vec![0i64; n];
    let mut smax = vec![0i64; n];
    for i in 0..n {
        pmin[i] = if i % k == 0 { a[i] } else { pmin[i - 1].min(a[i]) };
        pmax[i] = if i % k == 0 { a[i] } else { pmax[i - 1].max(a[i]) };
    }
    for i in (0..n).rev() {
        let end_blk = i + 1 == n || (i + 1) % k == 0;
        smin[i] = if end_blk { a[i] } else { smin[i + 1].min(a[i]) };
        smax[i] = if end_blk { a[i] } else { smax[i + 1].max(a[i]) };
    }
    for i in 0..m {
        let j = i + k - 1;
        assert_eq!(out[i], WindowExtrema { min_val: smin[i].min(pmin[j]), max_val: smax[i].max(pmax[j]) });
    }
}

fn main() {
    let arr = [i64::MIN, 5_000_000_000, -5_000_000_000, i64::MAX, 5_000_000_000, 0];
    assert!(window_extrema(&[], 0).is_empty() && window_extrema(&[], 1).is_empty());
    assert!(window_extrema(&arr, 0).is_empty() && window_extrema(&arr, 7).is_empty());

    let k1 = window_extrema(&arr, 1);
    assert_eq!(k1.len(), arr.len());
    for (i, &v) in arr.iter().enumerate() {
        assert_eq!(k1[i], WindowExtrema { min_val: v, max_val: v });
    }
    assert_eq!(window_extrema(&arr, arr.len()), vec![WindowExtrema { min_val: i64::MIN, max_val: i64::MAX }]);
    verify(&arr, 3);

    let mut rng: u64 = 0xD1B54A32D192ED03;
    let big1: Vec<i64> = (0..100_000).map(|_| xorshift64(&mut rng) as i64).collect();
    verify(&big1, 2000);

    let big2: Vec<i64> = (0..500_000).map(|_| xorshift64(&mut rng) as i64).collect();
    verify(&big2, 100_000);
    println!("OK");
}
""".strip() + "\n"

_SWE_GO_IFACE = r"""
package main

type Extrema struct {
	Min int64
	Max int64
}

// WindowExtrema returns (Min, Max) for every contiguous window of length k (do NOT define func main).
// Returns an empty slice if k <= 0 or k > len(vals).
func WindowExtrema(vals []int64, k int) []Extrema
""".strip() + "\n"

_SWE_GO_REF = r"""
package main

type Extrema struct {
	Min int64
	Max int64
}

// WindowExtrema computes O(N) sliding-window min and max using monotonic index deques.
// Takes: int64 slice vals and window length k. Assumes: returns empty slice if k <= 0 or k > len(vals).
// Returns: slice of Extrema for every contiguous window of length k.
func WindowExtrema(vals []int64, k int) []Extrema {
	n := len(vals)
	if k <= 0 || k > n {
		return []Extrema{}
	}
	minDq := make([]int, n)
	maxDq := make([]int, n)
	out := make([]Extrema, n-k+1)
	minH, minT := 0, 0
	maxH, maxT := 0, 0

	for i := 0; i < n; i++ {
		if i >= k && minDq[minH] <= i-k {
			minH++
		}
		for minH < minT && vals[minDq[minT-1]] >= vals[i] {
			minT--
		}
		minDq[minT] = i
		minT++

		if i >= k && maxDq[maxH] <= i-k {
			maxH++
		}
		for maxH < maxT && vals[maxDq[maxT-1]] <= vals[i] {
			maxT--
		}
		maxDq[maxT] = i
		maxT++

		if i+1 >= k {
			out[i+1-k] = Extrema{Min: vals[minDq[minH]], Max: vals[maxDq[maxH]]}
		}
	}
	return out
}
""".strip() + "\n"

_SWE_GO_HARNESS = r"""
package main

import "syscall"

const (
	minInt64 int64 = -1 << 63
	maxInt64 int64 = 1<<63 - 1
)

func must(cond bool, msg string) {
	if !cond {
		panic(msg)
	}
}

func xorshift64(st *uint64) uint64 {
	x := *st
	x ^= x << 13
	x ^= x >> 7
	x ^= x << 17
	*st = x
	return x
}

func verify(a []int64, k int) {
	n := len(a)
	m := n - k + 1
	out := WindowExtrema(a, k)
	must(len(out) == m, "len")
	pmin := make([]int64, n)
	pmax := make([]int64, n)
	smin := make([]int64, n)
	smax := make([]int64, n)
	for i := 0; i < n; i++ {
		if i%k == 0 {
			pmin[i], pmax[i] = a[i], a[i]
		} else {
			pmin[i] = min(pmin[i-1], a[i])
			pmax[i] = max(pmax[i-1], a[i])
		}
	}
	for i := n - 1; i >= 0; i-- {
		if i+1 == n || (i+1)%k == 0 {
			smin[i], smax[i] = a[i], a[i]
		} else {
			smin[i] = min(smin[i+1], a[i])
			smax[i] = max(smax[i+1], a[i])
		}
	}
	for i := 0; i < m; i++ {
		j := i + k - 1
		must(out[i].Min == min(smin[i], pmin[j]) && out[i].Max == max(smax[i], pmax[j]), "eq")
	}
}

func main() {
	arr := []int64{minInt64, 5_000_000_000, -5_000_000_000, maxInt64, 5_000_000_000, 0}
	must(len(WindowExtrema(nil, 0)) == 0 && len(WindowExtrema(nil, 1)) == 0, "empty")
	must(len(WindowExtrema(arr, 0)) == 0 && len(WindowExtrema(arr, -2)) == 0 && len(WindowExtrema(arr, 7)) == 0, "badk")

	k1 := WindowExtrema(arr, 1)
	must(len(k1) == len(arr), "k1len")
	for i, v := range arr {
		must(k1[i].Min == v && k1[i].Max == v, "k1v")
	}
	kn := WindowExtrema(arr, len(arr))
	must(len(kn) == 1 && kn[0].Min == minInt64 && kn[0].Max == maxInt64, "kn")
	verify(arr, 3)

	var rng uint64 = 0xD1B54A32D192ED03
	big1 := make([]int64, 100000)
	for i := range big1 {
		big1[i] = int64(xorshift64(&rng))
	}
	verify(big1, 2000)

	big2 := make([]int64, 500000)
	for i := range big2 {
		big2[i] = int64(xorshift64(&rng))
	}
	verify(big2, 100000)
	_, _ = syscall.Write(1, []byte("OK\n"))
}
""".strip() + "\n"

_SWE_PY_IFACE = r"""
# Return [(min_val, max_val), ...] for every contiguous window of length k.
# Return [] if k <= 0 or k > len(vals).
def window_extrema(vals: list[int], k: int) -> list[tuple[int, int]]: ...
""".strip() + "\n"

_SWE_PY_REF = r'''
from collections import deque


def window_extrema(vals: list[int], k: int) -> list[tuple[int, int]]:
    """Computes: O(N) sliding-window minimum and maximum via monotonic index deques.
    Takes: integer list vals and window width k.
    Assumes: arbitrary integers; returns [] when k <= 0 or k > len(vals).
    Returns: list of (min_val, max_val) tuples for every contiguous window of length k.
    """
    n = len(vals)
    if k <= 0 or k > n:
        return []
    min_dq: deque[int] = deque()
    max_dq: deque[int] = deque()
    out: list[tuple[int, int]] = []
    for i, x in enumerate(vals):
        cutoff = i - k
        if min_dq and min_dq[0] <= cutoff:
            min_dq.popleft()
        while min_dq and vals[min_dq[-1]] >= x:
            min_dq.pop()
        min_dq.append(i)

        if max_dq and max_dq[0] <= cutoff:
            max_dq.popleft()
        while max_dq and vals[max_dq[-1]] <= x:
            max_dq.pop()
        max_dq.append(i)

        if i + 1 >= k:
            out.append((vals[min_dq[0]], vals[max_dq[0]]))
    return out
'''.strip() + "\n"

_SWE_PY_HARNESS = r"""
import candidate


def verify(a: list[int], k: int) -> None:
    n = len(a)
    m = n - k + 1
    out = candidate.window_extrema(a, k)
    assert len(out) == m, (len(out), m)
    pmin = [0] * n
    pmax = [0] * n
    smin = [0] * n
    smax = [0] * n
    for i in range(n):
        if i % k == 0:
            pmin[i] = pmax[i] = a[i]
        else:
            pmin[i] = a[i] if a[i] < pmin[i - 1] else pmin[i - 1]
            pmax[i] = a[i] if a[i] > pmax[i - 1] else pmax[i - 1]
    for i in range(n - 1, -1, -1):
        if i + 1 == n or (i + 1) % k == 0:
            smin[i] = smax[i] = a[i]
        else:
            smin[i] = a[i] if a[i] < smin[i + 1] else smin[i + 1]
            smax[i] = a[i] if a[i] > smax[i + 1] else smax[i + 1]
    for i in range(m):
        j = i + k - 1
        lo = smin[i] if smin[i] < pmin[j] else pmin[j]
        hi = smax[i] if smax[i] > pmax[j] else pmax[j]
        assert out[i] == (lo, hi), (i, out[i], (lo, hi))


lo64 = -(1 << 63)
hi64 = (1 << 63) - 1
arr = [lo64, 5_000_000_000, -5_000_000_000, hi64, 5_000_000_000, 0]
assert candidate.window_extrema([], 0) == []
assert candidate.window_extrema([], 1) == []
assert candidate.window_extrema(arr, 0) == []
assert candidate.window_extrema(arr, -3) == []
assert candidate.window_extrema(arr, 7) == []
assert candidate.window_extrema(arr, 1) == [(v, v) for v in arr]
assert candidate.window_extrema(arr, len(arr)) == [(lo64, hi64)]
verify(arr, 3)

rng = 0xD1B54A32D192ED03
mask = (1 << 64) - 1
sign = 1 << 63
big = [0] * 100000
for i in range(100000):
    rng ^= (rng << 13) & mask
    rng ^= rng >> 7
    rng ^= (rng << 17) & mask
    big[i] = rng - (1 << 64) if rng >= sign else rng
verify(big, 2000)
verify(big, 8000)
print("OK")
""".strip() + "\n"


BATCH_ALGO_TASKS: dict[str, InterfaceTaskSpec] = {
    "bit_packer": InterfaceTaskSpec(
        task_id="bit_packer",
        split="train",
        title="LSB-First Arbitrary Bit-Width Stream Writer & Reader",
        ticket=(
            "Implement an LSB-first arbitrary bit-width stream writer and reader supporting 1..56 bits per field. "
            "Mask written values to the requested width, zero-pad any partial final byte on flush, and reject invalid "
            "widths (0 or >56) or reads past EOF cleanly."
        ),
        bundles={
            "c": LangInterfaceBundle("c", "candidate.c", "bitpack.h", _BP_H, "test_main.c", _BP_C_HARNESS, _BP_C_REF),
            "cpp": LangInterfaceBundle("cpp", "candidate.cpp", "bitpack.hpp", _BP_HPP, "test_main.cpp", _BP_CPP_HARNESS, _BP_CPP_REF),
            "rust": LangInterfaceBundle("rust", "candidate.rs", None, _BP_RS_IFACE, "test_main.rs", _BP_RS_HARNESS, _BP_RS_REF),
            "go": LangInterfaceBundle("go", "candidate.go", None, _BP_GO_IFACE, "harness_main.go", _BP_GO_HARNESS, _BP_GO_REF),
            "python": LangInterfaceBundle("python", "candidate.py", None, _BP_PY_IFACE, "harness.py", _BP_PY_HARNESS, _BP_PY_REF),
        },
    ),
    "csv_row_parser": InterfaceTaskSpec(
        task_id="csv_row_parser",
        split="train",
        title="Strict RFC-4180 Single-Row CSV Parser",
        ticket=(
            "Implement an RFC-4180 single-row CSV parser for the interface below. "
            "Support quoted fields, escaped \"\" quotes, embedded commas, and empty fields "
            "(a,b, -> 3 fields; empty input -> 0 fields). Reject unclosed quotes, quotes inside unquoted fields, "
            "and trailing characters after a closing quote."
        ),
        bundles={
            "c": LangInterfaceBundle("c", "candidate.c", "csvrow.h", _CSV_H, "test_main.c", _CSV_C_HARNESS, _CSV_C_REF),
            "cpp": LangInterfaceBundle("cpp", "candidate.cpp", "csvrow.hpp", _CSV_HPP, "test_main.cpp", _CSV_CPP_HARNESS, _CSV_CPP_REF),
            "rust": LangInterfaceBundle("rust", "candidate.rs", None, _CSV_RS_IFACE, "test_main.rs", _CSV_RS_HARNESS, _CSV_RS_REF),
            "go": LangInterfaceBundle("go", "candidate.go", None, _CSV_GO_IFACE, "harness_main.go", _CSV_GO_HARNESS, _CSV_GO_REF),
            "python": LangInterfaceBundle("python", "candidate.py", None, _CSV_PY_IFACE, "harness.py", _CSV_PY_HARNESS, _CSV_PY_REF),
        },
    ),
    "sliding_window_extrema": InterfaceTaskSpec(
        task_id="sliding_window_extrema",
        split="train",
        title="O(N) Monotonic-Deque Sliding Window Min & Max",
        ticket=(
            "Implement an O(N) sliding-window minimum and maximum function using monotonic deques for the interface below. "
            "Return (min, max) for every contiguous window of length k over signed 64-bit integers, returning empty output "
            "when k == 0 or k > N."
        ),
        bundles={
            "c": LangInterfaceBundle("c", "candidate.c", "winextrema.h", _SWE_H, "test_main.c", _SWE_C_HARNESS, _SWE_C_REF),
            "cpp": LangInterfaceBundle("cpp", "candidate.cpp", "winextrema.hpp", _SWE_HPP, "test_main.cpp", _SWE_CPP_HARNESS, _SWE_CPP_REF),
            "rust": LangInterfaceBundle("rust", "candidate.rs", None, _SWE_RS_IFACE, "test_main.rs", _SWE_RS_HARNESS, _SWE_RS_REF),
            "go": LangInterfaceBundle("go", "candidate.go", None, _SWE_GO_IFACE, "harness_main.go", _SWE_GO_HARNESS, _SWE_GO_REF),
            "python": LangInterfaceBundle("python", "candidate.py", None, _SWE_PY_IFACE, "harness.py", _SWE_PY_HARNESS, _SWE_PY_REF),
        },
    ),
}


def register_batch_algo_tasks() -> None:
    """Register batch_algo train tasks into INTERFACE_CATALOG."""
    INTERFACE_CATALOG.update(BATCH_ALGO_TASKS)


register_batch_algo_tasks()

__all__ = ["BATCH_ALGO_TASKS", "register_batch_algo_tasks"]

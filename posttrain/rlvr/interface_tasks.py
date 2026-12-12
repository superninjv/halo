"""Header / Interface-Grounded Multi-Language Engineering Tasks (C, C++, Rust, Go, Python).

Solves the "over-specified professor spec" trap:
- Every task gives a **short, realistic 2-3 sentence engineering ticket** paired with an **existing
  public interface/header** (``.h``, ``.hpp``, Rust module signatures, Go package API, Python API) —
  just like real software engineering, NOT a 2-page prose rubric or stdin/stdout competitive boilerplate.
- Candidates implement a reusable library module compiled/linked against an independent hidden test driver
  inside ``bwrap --unshare-net``, enforcing:
  - C/C++: separate object compile with ``-Wall -Wextra -pedantic-errors -Werror=vla`` (zero harness warning
    bleed), ``#include <bits/stdc++.h>`` ban, and ``-fsanitize=undefined -fno-sanitize-recover=all
    -fstack-protector-strong`` (+ ``-D_GLIBCXX_ASSERTIONS`` for C++),
  - Rust: ``rustc`` compilation + warning tracking,
  - Go: ``go vet`` + ``go build`` against hidden harness,
  - Python: sandboxed execution + AST unused-local/import/function hygiene,
  - Behavioral invariants + 64-bit boundaries + algorithmic complexity scaling + Linus-style readability
    (shallow nesting, clean decomposition, doc comments excluded from LOC).

Split:
- Train 3 modules (defined here): ``ring_buffer``, ``lru_cache``, ``interval_merge`` (x all 5 langs = 15 cells).
- Held-Out 3 modules (``interface_tasks_heldout.py``): ``fixed_arena``, ``ordered_bst``, ``expr_tokenizer``
  (x all 5 langs = 15 cells).
"""

from __future__ import annotations

import dataclasses
import pathlib
import random
import re
import shutil
import sys
import tempfile
from typing import Any

from .algos_multilang import (
    _NONSTANDARD_CPP_HEADER_RE,
    _STRICT_C_WARN_FLAGS,
    SUPPORTED_LANGUAGES,
    count_logical_loc,
    measure_code_readability,
)
from .common import GradeOutcome, SandboxInfrastructureError, SandboxRunner, TaskSpec


@dataclasses.dataclass(frozen=True)
class LangInterfaceBundle:
    """Language-specific public interface, hidden test harness, and clean Linus-style reference."""

    language: str
    candidate_filename: str
    interface_filename: str | None  # e.g. "ringbuf.h" / "ringbuf.hpp" written into sandbox alongside candidate
    interface_content: str          # Shown in prompt (public header/API signatures)
    harness_filename: str           # Hidden test driver compiled/executed with candidate inside bwrap
    harness_content: str
    reference_code: str             # Verified clean Linus-style reference (0 warnings, UBSan clean)


@dataclasses.dataclass(frozen=True)
class InterfaceTaskSpec:
    """One realistic multi-language library engineering task (short natural ticket + existing interface)."""

    task_id: str
    split: str  # "train" | "heldout"
    title: str
    ticket: str  # Short 2-3 sentence realistic user request (NO 2-page professor essay!)
    bundles: dict[str, LangInterfaceBundle]
    time_limit_s: float = 5.0


# ===========================================================================
# Train Module 1: ring_buffer — Fixed-Capacity Byte Ring Buffer
# ===========================================================================

_RB_H = r"""
#ifndef RINGBUF_H
#define RINGBUF_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint8_t *buf;
    size_t cap;
    size_t head;
    size_t tail;
    size_t len;
} RingBuf;

/* Initialize with capacity cap (return 0 on success, -1 on cap==0 or alloc failure). */
int rb_init(RingBuf *rb, size_t cap);
void rb_free(RingBuf *rb);
size_t rb_len(const RingBuf *rb);
size_t rb_cap(const RingBuf *rb);
/* Write up to n bytes without overwriting unread data; return number of bytes actually written. */
size_t rb_write(RingBuf *rb, const uint8_t *src, size_t n);
/* Read up to n bytes into dst in FIFO order; return number of bytes actually read. */
size_t rb_read(RingBuf *rb, uint8_t *dst, size_t n);
/* Peek up to n bytes without consuming; return number of bytes copied. */
size_t rb_peek(const RingBuf *rb, uint8_t *dst, size_t n);

#endif
""".strip() + "\n"

_RB_C_REF = r"""
#include "ringbuf.h"

#include <stdlib.h>
#include <string.h>

/**
 * Computes: initializes a fixed-capacity FIFO byte ring buffer.
 * Takes: rb pointer and positive capacity cap.
 * Assumes: rb is non-null and not currently holding an unfreed buffer.
 * Returns: 0 on success, -1 on invalid arguments or allocation failure.
 */
int rb_init(RingBuf *rb, size_t cap) {
    if (!rb || cap == 0) return -1;
    rb->buf = (uint8_t *)malloc(cap);
    if (!rb->buf) {
        rb->cap = rb->head = rb->tail = rb->len = 0;
        return -1;
    }
    rb->cap = cap;
    rb->head = 0;
    rb->tail = 0;
    rb->len = 0;
    return 0;
}

/**
 * Computes: releases ring buffer storage and resets fields.
 * Takes: rb pointer.
 * Assumes: rb was initialized with rb_init or zero-initialized.
 * Returns: void.
 */
void rb_free(RingBuf *rb) {
    if (!rb) return;
    free(rb->buf);
    rb->buf = NULL;
    rb->cap = rb->head = rb->tail = rb->len = 0;
}

/**
 * Computes: returns current unread byte count.
 * Takes: const rb pointer.
 * Assumes: rb may be null.
 * Returns: number of stored bytes, or 0 if null.
 */
size_t rb_len(const RingBuf *rb) {
    return rb ? rb->len : 0;
}

/**
 * Computes: returns total buffer capacity.
 * Takes: const rb pointer.
 * Assumes: rb may be null.
 * Returns: buffer capacity, or 0 if null.
 */
size_t rb_cap(const RingBuf *rb) {
    return rb ? rb->cap : 0;
}

/**
 * Computes: appends up to n bytes without overwriting unread data.
 * Takes: rb, source pointer src, requested byte count n.
 * Assumes: src is valid for n bytes when n > 0.
 * Returns: actual number of bytes written.
 */
size_t rb_write(RingBuf *rb, const uint8_t *src, size_t n) {
    if (!rb || !rb->buf || !src || n == 0) return 0;
    size_t avail = rb->cap - rb->len;
    size_t todo = n < avail ? n : avail;
    if (todo == 0) return 0;

    size_t first = rb->cap - rb->tail;
    if (first > todo) first = todo;
    memcpy(rb->buf + rb->tail, src, first);
    if (todo > first) {
        memcpy(rb->buf, src + first, todo - first);
    }
    rb->tail = (rb->tail + todo) % rb->cap;
    rb->len += todo;
    return todo;
}

/**
 * Computes: copies up to n unread bytes into dst without consuming them.
 * Takes: const rb, destination dst, requested count n.
 * Assumes: dst has room for at least n bytes when n > 0.
 * Returns: actual number of bytes copied.
 */
size_t rb_peek(const RingBuf *rb, uint8_t *dst, size_t n) {
    if (!rb || !rb->buf || !dst || n == 0) return 0;
    size_t todo = n < rb->len ? n : rb->len;
    if (todo == 0) return 0;

    size_t first = rb->cap - rb->head;
    if (first > todo) first = todo;
    memcpy(dst, rb->buf + rb->head, first);
    if (todo > first) {
        memcpy(dst + first, rb->buf, todo - first);
    }
    return todo;
}

/**
 * Computes: removes and copies up to n bytes in FIFO order into dst.
 * Takes: rb, destination dst, requested count n.
 * Assumes: dst has room for at least n bytes when n > 0.
 * Returns: actual number of bytes read.
 */
size_t rb_read(RingBuf *rb, uint8_t *dst, size_t n) {
    size_t got = rb_peek(rb, dst, n);
    if (got == 0) return 0;
    rb->head = (rb->head + got) % rb->cap;
    rb->len -= got;
    return got;
}
""".strip() + "\n"

_RB_C_HARNESS = r"""
#include "ringbuf.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
    RingBuf rb;
    assert(rb_init(&rb, 0) == -1);
    assert(rb_init(&rb, 8) == 0);
    assert(rb_cap(&rb) == 8 && rb_len(&rb) == 0);

    uint8_t out[16];
    assert(rb_read(&rb, out, 4) == 0);
    assert(rb_peek(&rb, out, 4) == 0);

    const uint8_t a[5] = {10, 20, 30, 40, 50};
    assert(rb_write(&rb, a, 5) == 5);
    assert(rb_len(&rb) == 5);
    assert(rb_peek(&rb, out, 3) == 3 && out[0] == 10 && out[1] == 20 && out[2] == 30);
    assert(rb_len(&rb) == 5);
    assert(rb_read(&rb, out, 3) == 3 && out[0] == 10 && out[2] == 30);
    assert(rb_len(&rb) == 2);

    /* Wrap-around write past end of internal array and cap clamping */
    const uint8_t b[10] = {60, 70, 80, 90, 100, 110, 120, 130, 140, 150};
    assert(rb_write(&rb, b, 10) == 6);
    assert(rb_len(&rb) == 8);
    assert(rb_write(&rb, b, 1) == 0);
    assert(rb_read(&rb, out, 8) == 8);
    const uint8_t exp[8] = {40, 50, 60, 70, 80, 90, 100, 110};
    assert(memcmp(out, exp, 8) == 0);
    assert(rb_len(&rb) == 0);
    rb_free(&rb);

    /* Large wrap-around streaming stress test (100k bytes through cap=257) */
    assert(rb_init(&rb, 257) == 0);
    uint64_t next_w = 0, next_r = 0;
    uint8_t wbuf[113], rbuf[113];
    for (int step = 0; step < 3000; step++) {
        size_t want_w = (size_t)((step * 37 + 13) % 113);
        for (size_t i = 0; i < want_w; i++) wbuf[i] = (uint8_t)((next_w + i) * 131u + 7u);
        size_t w = rb_write(&rb, wbuf, want_w);
        next_w += w;
        size_t want_r = (size_t)((step * 53 + 11) % 113);
        size_t r = rb_read(&rb, rbuf, want_r);
        for (size_t i = 0; i < r; i++) {
            uint8_t expect = (uint8_t)((next_r + i) * 131u + 7u);
            assert(rbuf[i] == expect);
        }
        next_r += r;
        assert(rb_len(&rb) == (size_t)(next_w - next_r));
    }
    while (rb_len(&rb) > 0) {
        size_t r = rb_read(&rb, rbuf, sizeof(rbuf));
        assert(r > 0);
        for (size_t i = 0; i < r; i++) {
            assert(rbuf[i] == (uint8_t)((next_r + i) * 131u + 7u));
        }
        next_r += r;
    }
    assert(next_r == next_w);
    rb_free(&rb);
    puts("OK");
    return 0;
}
""".strip() + "\n"

_RB_HPP = r"""
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

class RingBuffer {
public:
    /* Construct with positive capacity (throw std::invalid_argument if cap == 0). */
    explicit RingBuffer(std::size_t cap);
    std::size_t len() const noexcept;
    std::size_t cap() const noexcept;
    /* Write up to n bytes without overwriting unread data; return bytes written. */
    std::size_t write(const std::uint8_t *src, std::size_t n);
    /* Read up to n bytes in FIFO order into dst; return bytes read. */
    std::size_t read(std::uint8_t *dst, std::size_t n);
    /* Peek up to n bytes without consuming; return bytes copied. */
    std::size_t peek(std::uint8_t *dst, std::size_t n) const;

private:
    std::vector<std::uint8_t> buf_;
    std::size_t head_ = 0;
    std::size_t tail_ = 0;
    std::size_t len_ = 0;
};
""".strip() + "\n"

_RB_CPP_REF = r"""
#include "ringbuf.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

/**
 * Computes: constructs a fixed-capacity ring buffer.
 * Takes: cap buffer size in bytes.
 * Assumes: cap > 0, else throws std::invalid_argument.
 * Returns: initialized RingBuffer.
 */
RingBuffer::RingBuffer(std::size_t cap) : buf_(cap) {
    if (cap == 0) {
        throw std::invalid_argument("capacity must be positive");
    }
}

std::size_t RingBuffer::len() const noexcept { return len_; }
std::size_t RingBuffer::cap() const noexcept { return buf_.size(); }

/**
 * Computes: writes up to n bytes into free buffer space without overwriting unread bytes.
 * Takes: src byte pointer and count n.
 * Assumes: src is non-null whenever n > 0.
 * Returns: number of bytes written.
 */
std::size_t RingBuffer::write(const std::uint8_t *src, std::size_t n) {
    if (!src || n == 0) return 0;
    const std::size_t todo = std::min(n, buf_.size() - len_);
    if (todo == 0) return 0;
    const std::size_t first = std::min(todo, buf_.size() - tail_);
    std::memcpy(buf_.data() + tail_, src, first);
    if (todo > first) {
        std::memcpy(buf_.data(), src + first, todo - first);
    }
    tail_ = (tail_ + todo) % buf_.size();
    len_ += todo;
    return todo;
}

/**
 * Computes: copies up to n unread bytes into dst without advancing head.
 * Takes: dst buffer and requested count n.
 * Assumes: dst is non-null whenever n > 0.
 * Returns: number of bytes copied.
 */
std::size_t RingBuffer::peek(std::uint8_t *dst, std::size_t n) const {
    if (!dst || n == 0) return 0;
    const std::size_t todo = std::min(n, len_);
    if (todo == 0) return 0;
    const std::size_t first = std::min(todo, buf_.size() - head_);
    std::memcpy(dst, buf_.data() + head_, first);
    if (todo > first) {
        std::memcpy(dst + first, buf_.data(), todo - first);
    }
    return todo;
}

/**
 * Computes: reads and consumes up to n bytes into dst in FIFO order.
 * Takes: dst buffer and requested count n.
 * Assumes: dst is non-null whenever n > 0.
 * Returns: number of bytes read.
 */
std::size_t RingBuffer::read(std::uint8_t *dst, std::size_t n) {
    const std::size_t got = peek(dst, n);
    if (got == 0) return 0;
    head_ = (head_ + got) % buf_.size();
    len_ -= got;
    return got;
}
""".strip() + "\n"

_RB_CPP_HARNESS = r"""
#include "ringbuf.hpp"
#include <cassert>
#include <cstring>
#include <iostream>
#include <stdexcept>

int main() {
    bool threw = false;
    try { RingBuffer bad(0); (void)bad; } catch (const std::invalid_argument &) { threw = true; }
    assert(threw);

    RingBuffer rb(8);
    assert(rb.cap() == 8 && rb.len() == 0);
    std::uint8_t out[16];
    assert(rb.read(out, 4) == 0 && rb.peek(out, 4) == 0);
    const std::uint8_t a[5] = {10, 20, 30, 40, 50};
    assert(rb.write(a, 5) == 5 && rb.len() == 5);
    assert(rb.peek(out, 3) == 3 && out[0] == 10 && out[2] == 30 && rb.len() == 5);
    assert(rb.read(out, 3) == 3 && rb.len() == 2);
    const std::uint8_t b[10] = {60, 70, 80, 90, 100, 110, 120, 130, 140, 150};
    assert(rb.write(b, 10) == 6 && rb.len() == 8 && rb.write(b, 1) == 0);
    assert(rb.read(out, 8) == 8);
    const std::uint8_t exp[8] = {40, 50, 60, 70, 80, 90, 100, 110};
    assert(std::memcmp(out, exp, 8) == 0 && rb.len() == 0);

    RingBuffer big(257);
    std::uint64_t nw = 0, nr = 0;
    std::uint8_t wbuf[113], rbuf[113];
    for (int step = 0; step < 3000; ++step) {
        std::size_t ww = static_cast<std::size_t>((step * 37 + 13) % 113);
        for (std::size_t i = 0; i < ww; ++i) wbuf[i] = static_cast<std::uint8_t>((nw + i) * 131u + 7u);
        nw += big.write(wbuf, ww);
        std::size_t wr = static_cast<std::size_t>((step * 53 + 11) % 113);
        std::size_t r = big.read(rbuf, wr);
        for (std::size_t i = 0; i < r; ++i) assert(rbuf[i] == static_cast<std::uint8_t>((nr + i) * 131u + 7u));
        nr += r;
        assert(big.len() == static_cast<std::size_t>(nw - nr));
    }
    std::cout << "OK\n";
    return 0;
}
""".strip() + "\n"

_RB_RS_IFACE = r"""
pub struct RingBuffer { /* private fields */ }

impl RingBuffer {
    /// Create a ring buffer with positive capacity; return None if cap == 0.
    pub fn new(cap: usize) -> Option<Self>;
    pub fn len(&self) -> usize;
    pub fn cap(&self) -> usize;
    /// Write as many bytes from src as fit without overwriting unread bytes; return count written.
    pub fn write(&mut self, src: &[u8]) -> usize;
    /// Read up to dst.len() bytes in FIFO order into dst; return count read.
    pub fn read(&mut self, dst: &mut [u8]) -> usize;
    /// Copy up to dst.len() unread bytes into dst without consuming; return count copied.
    pub fn peek(&self, dst: &mut [u8]) -> usize;
}
""".strip() + "\n"

_RB_RS_REF = r"""
pub struct RingBuffer {
    buf: Vec<u8>,
    head: usize,
    tail: usize,
    len: usize,
}

impl RingBuffer {
    /// Computes: constructs a fixed-capacity byte ring buffer.
    /// Takes: cap capacity in bytes.
    /// Assumes: positive capacity (returns None if cap == 0).
    /// Returns: Option<RingBuffer>.
    pub fn new(cap: usize) -> Option<Self> {
        if cap == 0 {
            return None;
        }
        Some(Self {
            buf: vec![0u8; cap],
            head: 0,
            tail: 0,
            len: 0,
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn cap(&self) -> usize {
        self.buf.len()
    }

    /// Computes: writes up to src.len() bytes into remaining capacity without overwriting.
    /// Takes: src slice.
    /// Assumes: valid byte slice.
    /// Returns: number of bytes written.
    pub fn write(&mut self, src: &[u8]) -> usize {
        let cap = self.buf.len();
        let todo = src.len().min(cap - self.len);
        if todo == 0 {
            return 0;
        }
        let first = todo.min(cap - self.tail);
        self.buf[self.tail..self.tail + first].copy_from_slice(&src[..first]);
        if todo > first {
            self.buf[..todo - first].copy_from_slice(&src[first..todo]);
        }
        self.tail = (self.tail + todo) % cap;
        self.len += todo;
        todo
    }

    /// Computes: copies up to dst.len() unread bytes without consuming them.
    /// Takes: mutable dst slice.
    /// Assumes: valid destination slice.
    /// Returns: number of bytes copied.
    pub fn peek(&self, dst: &mut [u8]) -> usize {
        let cap = self.buf.len();
        let todo = dst.len().min(self.len);
        if todo == 0 {
            return 0;
        }
        let first = todo.min(cap - self.head);
        dst[..first].copy_from_slice(&self.buf[self.head..self.head + first]);
        if todo > first {
            dst[first..todo].copy_from_slice(&self.buf[..todo - first]);
        }
        todo
    }

    /// Computes: consumes up to dst.len() bytes in FIFO order.
    /// Takes: mutable dst slice.
    /// Assumes: valid destination slice.
    /// Returns: number of bytes read.
    pub fn read(&mut self, dst: &mut [u8]) -> usize {
        let got = self.peek(dst);
        if got == 0 {
            return 0;
        }
        self.head = (self.head + got) % self.buf.len();
        self.len -= got;
        got
    }
}
""".strip() + "\n"

_RB_RS_HARNESS = r"""
mod candidate;
use candidate::RingBuffer;

fn main() {
    assert!(RingBuffer::new(0).is_none());
    let mut rb = RingBuffer::new(8).unwrap();
    assert_eq!(rb.cap(), 8);
    assert_eq!(rb.len(), 0);
    let mut out = [0u8; 16];
    assert_eq!(rb.read(&mut out[..4]), 0);
    assert_eq!(rb.peek(&mut out[..4]), 0);
    assert_eq!(rb.write(&[10, 20, 30, 40, 50]), 5);
    assert_eq!(rb.peek(&mut out[..3]), 3);
    assert_eq!(&out[..3], &[10, 20, 30]);
    assert_eq!(rb.read(&mut out[..3]), 3);
    assert_eq!(rb.write(&[60, 70, 80, 90, 100, 110, 120, 130]), 6);
    assert_eq!(rb.len(), 8);
    assert_eq!(rb.write(&[99]), 0);
    assert_eq!(rb.read(&mut out[..8]), 8);
    assert_eq!(&out[..8], &[40, 50, 60, 70, 80, 90, 100, 110]);

    let mut big = RingBuffer::new(257).unwrap();
    let (mut nw, mut nr) = (0u64, 0u64);
    let mut wbuf = [0u8; 113];
    let mut rbuf = [0u8; 113];
    for step in 0..3000usize {
        let ww = (step * 37 + 13) % 113;
        for i in 0..ww { wbuf[i] = ((nw + i as u64).wrapping_mul(131).wrapping_add(7)) as u8; }
        nw += big.write(&wbuf[..ww]) as u64;
        let wr = (step * 53 + 11) % 113;
        let r = big.read(&mut rbuf[..wr]);
        for i in 0..r { assert_eq!(rbuf[i], ((nr + i as u64).wrapping_mul(131).wrapping_add(7)) as u8); }
        nr += r as u64;
        assert_eq!(big.len() as u64, nw - nr);
    }
    println!("OK");
}
""".strip() + "\n"

_RB_GO_IFACE = r"""
package main

// RingBuffer is a fixed-capacity FIFO byte ring buffer (do NOT define func main).
type RingBuffer struct { /* fields */ }

// NewRingBuffer returns an error if cap <= 0.
func NewRingBuffer(cap int) (*RingBuffer, error)
func (r *RingBuffer) Len() int
func (r *RingBuffer) Cap() int
func (r *RingBuffer) Write(src []byte) int
func (r *RingBuffer) Read(dst []byte) int
func (r *RingBuffer) Peek(dst []byte) int
""".strip() + "\n"

_RB_GO_REF = r"""
package main

import "errors"

type RingBuffer struct {
	buf  []byte
	head int
	tail int
	len  int
}

// NewRingBuffer computes a fixed-capacity FIFO byte ring buffer.
// Takes: capacity cap. Assumes: cap > 0. Returns: initialized pointer or error.
func NewRingBuffer(cap int) (*RingBuffer, error) {
	if cap <= 0 {
		return nil, errors.New("capacity must be positive")
	}
	return &RingBuffer{buf: make([]byte, cap)}, nil
}

func (r *RingBuffer) Len() int { return r.len }
func (r *RingBuffer) Cap() int { return len(r.buf) }

// Write computes a non-overwriting append of up to len(src) bytes.
// Takes: source slice src. Assumes: receiver initialized. Returns: bytes written.
func (r *RingBuffer) Write(src []byte) int {
	capN := len(r.buf)
	todo := capN - r.len
	if len(src) < todo {
		todo = len(src)
	}
	if todo == 0 {
		return 0
	}
	first := capN - r.tail
	if first > todo {
		first = todo
	}
	copy(r.buf[r.tail:r.tail+first], src[:first])
	if todo > first {
		copy(r.buf[:todo-first], src[first:todo])
	}
	r.tail = (r.tail + todo) % capN
	r.len += todo
	return todo
}

// Peek computes a non-consuming copy of up to len(dst) unread bytes.
// Takes: destination slice dst. Assumes: receiver initialized. Returns: bytes copied.
func (r *RingBuffer) Peek(dst []byte) int {
	capN := len(r.buf)
	todo := r.len
	if len(dst) < todo {
		todo = len(dst)
	}
	if todo == 0 {
		return 0
	}
	first := capN - r.head
	if first > todo {
		first = todo
	}
	copy(dst[:first], r.buf[r.head:r.head+first])
	if todo > first {
		copy(dst[first:todo], r.buf[:todo-first])
	}
	return todo
}

// Read computes a consuming FIFO read of up to len(dst) bytes.
// Takes: destination slice dst. Assumes: receiver initialized. Returns: bytes read.
func (r *RingBuffer) Read(dst []byte) int {
	got := r.Peek(dst)
	if got == 0 {
		return 0
	}
	r.head = (r.head + got) % len(r.buf)
	r.len -= got
	return got
}
""".strip() + "\n"

_RB_GO_HARNESS = r"""
package main

import (
	"bytes"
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
	_, err := NewRingBuffer(0)
	must(err != nil, "cap 0 must error")
	rb, err := NewRingBuffer(8)
	must(err == nil && rb.Cap() == 8 && rb.Len() == 0, "init")
	out := make([]byte, 16)
	must(rb.Read(out[:4]) == 0 && rb.Peek(out[:4]) == 0, "empty")
	must(rb.Write([]byte{10, 20, 30, 40, 50}) == 5, "w1")
	must(rb.Peek(out[:3]) == 3 && bytes.Equal(out[:3], []byte{10, 20, 30}) && rb.Len() == 5, "peek")
	must(rb.Read(out[:3]) == 3 && rb.Len() == 2, "r1")
	must(rb.Write([]byte{60, 70, 80, 90, 100, 110, 120, 130}) == 6 && rb.Len() == 8, "wrap")
	must(rb.Write([]byte{99}) == 0, "full")
	must(rb.Read(out[:8]) == 8 && bytes.Equal(out[:8], []byte{40, 50, 60, 70, 80, 90, 100, 110}), "r2")

	big, _ := NewRingBuffer(257)
	var nw, nr uint64
	wbuf := make([]byte, 113)
	rbuf := make([]byte, 113)
	for step := 0; step < 3000; step++ {
		ww := (step*37 + 13) % 113
		for i := 0; i < ww; i++ {
			wbuf[i] = byte((nw+uint64(i))*131 + 7)
		}
		nw += uint64(big.Write(wbuf[:ww]))
		wr := (step*53 + 11) % 113
		r := big.Read(rbuf[:wr])
		for i := 0; i < r; i++ {
			must(rbuf[i] == byte((nr+uint64(i))*131+7), "stream")
		}
		nr += uint64(r)
		must(uint64(big.Len()) == nw-nr, "len")
	}
	fmt.Println("OK")
}
""".strip() + "\n"

_RB_PY_IFACE = r"""
class RingBuffer:
    def __init__(self, cap: int) -> None: ...  # Raise ValueError if cap <= 0
    def __len__(self) -> int: ...
    @property
    def cap(self) -> int: ...
    def write(self, data: bytes | bytearray) -> int: ...  # Return bytes written without overwriting
    def read(self, n: int) -> bytes: ...                  # Consume up to n bytes in FIFO order
    def peek(self, n: int) -> bytes: ...                  # Return up to n unread bytes without consuming
""".strip() + "\n"

_RB_PY_REF = r'''
class RingBuffer:
    """Fixed-capacity FIFO byte ring buffer with O(k) wrap-around slice copies."""

    def __init__(self, cap: int) -> None:
        """Computes: initializes ring buffer storage.
        Takes: positive integer cap.
        Assumes: cap > 0, else raises ValueError.
        Returns: None.
        """
        if cap <= 0:
            raise ValueError("capacity must be positive")
        self._buf = bytearray(cap)
        self._cap = cap
        self._head = 0
        self._tail = 0
        self._len = 0

    def __len__(self) -> int:
        return self._len

    @property
    def cap(self) -> int:
        return self._cap

    def write(self, data: bytes | bytearray) -> int:
        """Computes: appends up to len(data) bytes without overwriting unread data.
        Takes: bytes or bytearray data.
        Assumes: valid byte sequence.
        Returns: number of bytes written.
        """
        todo = min(len(data), self._cap - self._len)
        if todo <= 0:
            return 0
        first = min(todo, self._cap - self._tail)
        self._buf[self._tail : self._tail + first] = data[:first]
        if todo > first:
            self._buf[: todo - first] = data[first:todo]
        self._tail = (self._tail + todo) % self._cap
        self._len += todo
        return todo

    def peek(self, n: int) -> bytes:
        """Computes: copies up to n unread bytes without advancing head.
        Takes: integer n.
        Assumes: n may be <= 0.
        Returns: bytes object of length <= n.
        """
        if n <= 0 or self._len == 0:
            return b""
        todo = min(n, self._len)
        first = min(todo, self._cap - self._head)
        if todo == first:
            return bytes(self._buf[self._head : self._head + first])
        return bytes(self._buf[self._head : self._head + first]) + bytes(self._buf[: todo - first])

    def read(self, n: int) -> bytes:
        """Computes: consumes up to n bytes in FIFO order.
        Takes: integer n.
        Assumes: n may be <= 0.
        Returns: bytes read.
        """
        out = self.peek(n)
        got = len(out)
        if got:
            self._head = (self._head + got) % self._cap
            self._len -= got
        return out
'''.strip() + "\n"

_RB_PY_HARNESS = r"""
import candidate
RingBuffer = candidate.RingBuffer
try:
    RingBuffer(0)
    raise AssertionError("cap=0 must raise ValueError")
except ValueError:
    pass
rb = RingBuffer(8)
assert rb.cap == 8 and len(rb) == 0 and rb.read(4) == b"" and rb.peek(4) == b""
assert rb.write(bytes([10, 20, 30, 40, 50])) == 5 and len(rb) == 5
assert rb.peek(3) == bytes([10, 20, 30]) and len(rb) == 5
assert rb.read(3) == bytes([10, 20, 30]) and len(rb) == 2
assert rb.write(bytes([60, 70, 80, 90, 100, 110, 120, 130])) == 6 and len(rb) == 8
assert rb.write(b"x") == 0
assert rb.read(8) == bytes([40, 50, 60, 70, 80, 90, 100, 110]) and len(rb) == 0

big = RingBuffer(257)
nw = nr = 0
for step in range(2500):
    ww = (step * 37 + 13) % 113
    chunk = bytes(((nw + i) * 131 + 7) & 0xFF for i in range(ww))
    nw += big.write(chunk)
    wr = (step * 53 + 11) % 113
    got = big.read(wr)
    exp = bytes(((nr + i) * 131 + 7) & 0xFF for i in range(len(got)))
    assert got == exp
    nr += len(got)
    assert len(big) == nw - nr
print("OK")
""".strip() + "\n"


# ===========================================================================
# Train Module 2: lru_cache — O(1) Bounded 64-bit LRU Cache
# ===========================================================================

_LRU_H = r"""
#ifndef LRUCACHE_H
#define LRUCACHE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct LruCache LruCache;

/* Create an O(1) bounded LRU cache (return NULL if cap == 0 or alloc fails). */
LruCache *lru_create(size_t cap);
void lru_destroy(LruCache *c);
size_t lru_len(const LruCache *c);
/* Look up key; if found, mark MRU, write *out_val, return true; else return false. */
bool lru_get(LruCache *c, int64_t key, int64_t *out_val);
/* Insert or update key->val as MRU, evicting LRU item when full. Return true on success. */
bool lru_put(LruCache *c, int64_t key, int64_t val);

#endif
""".strip() + "\n"

_LRU_C_REF = r"""
#include "lrucache.h"

#include <stdlib.h>

typedef struct Node {
    int64_t key;
    int64_t val;
    struct Node *prev;
    struct Node *next;
    struct Node *hnext;
} Node;

struct LruCache {
    size_t cap;
    size_t len;
    size_t nbuckets;
    Node **buckets;
    Node *head;
    Node *tail;
};

static size_t hash_key(int64_t key, size_t mask) {
    uint64_t x = (uint64_t)key;
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return (size_t)x & mask;
}

static void detach_list(LruCache *c, Node *n) {
    if (n->prev) n->prev->next = n->next;
    else c->head = n->next;
    if (n->next) n->next->prev = n->prev;
    else c->tail = n->prev;
    n->prev = n->next = NULL;
}

static void push_front(LruCache *c, Node *n) {
    n->prev = NULL;
    n->next = c->head;
    if (c->head) c->head->prev = n;
    else c->tail = n;
    c->head = n;
}

static Node *find_node(const LruCache *c, int64_t key) {
    size_t b = hash_key(key, c->nbuckets - 1);
    for (Node *cur = c->buckets[b]; cur; cur = cur->hnext) {
        if (cur->key == key) return cur;
    }
    return NULL;
}

static void hash_remove(LruCache *c, Node *target) {
    size_t b = hash_key(target->key, c->nbuckets - 1);
    Node **pp = &c->buckets[b];
    while (*pp) {
        if (*pp == target) {
            *pp = target->hnext;
            target->hnext = NULL;
            return;
        }
        pp = &(*pp)->hnext;
    }
}

/**
 * Computes: allocates an O(1) bounded LRU cache.
 * Takes: capacity cap.
 * Assumes: cap > 0.
 * Returns: pointer to LruCache or NULL on error.
 */
LruCache *lru_create(size_t cap) {
    if (cap == 0) return NULL;
    size_t nb = 16;
    while (nb < cap * 2) nb <<= 1;
    LruCache *c = (LruCache *)calloc(1, sizeof(LruCache));
    if (!c) return NULL;
    c->buckets = (Node **)calloc(nb, sizeof(Node *));
    if (!c->buckets) {
        free(c);
        return NULL;
    }
    c->cap = cap;
    c->nbuckets = nb;
    return c;
}

/**
 * Computes: frees all nodes and table storage for the cache.
 * Takes: cache pointer c.
 * Assumes: c is valid or NULL.
 * Returns: void.
 */
void lru_destroy(LruCache *c) {
    if (!c) return;
    Node *cur = c->head;
    while (cur) {
        Node *nxt = cur->next;
        free(cur);
        cur = nxt;
    }
    free(c->buckets);
    free(c);
}

size_t lru_len(const LruCache *c) {
    return c ? c->len : 0;
}

/**
 * Computes: retrieves value for key and promotes entry to MRU.
 * Takes: cache c, 64-bit key, output pointer out_val.
 * Assumes: c is initialized.
 * Returns: true if key exists, false otherwise.
 */
bool lru_get(LruCache *c, int64_t key, int64_t *out_val) {
    if (!c) return false;
    Node *n = find_node(c, key);
    if (!n) return false;
    detach_list(c, n);
    push_front(c, n);
    if (out_val) *out_val = n->val;
    return true;
}

/**
 * Computes: inserts or updates key->val as MRU, evicting tail when at capacity.
 * Takes: cache c, 64-bit key, 64-bit val.
 * Assumes: c is initialized.
 * Returns: true on success, false on allocation failure.
 */
bool lru_put(LruCache *c, int64_t key, int64_t val) {
    if (!c) return false;
    Node *n = find_node(c, key);
    if (n) {
        n->val = val;
        detach_list(c, n);
        push_front(c, n);
        return true;
    }
    if (c->len == c->cap) {
        Node *ev = c->tail;
        detach_list(c, ev);
        hash_remove(c, ev);
        ev->key = key;
        ev->val = val;
        n = ev;
    } else {
        n = (Node *)calloc(1, sizeof(Node));
        if (!n) return false;
        n->key = key;
        n->val = val;
        c->len++;
    }
    size_t b = hash_key(key, c->nbuckets - 1);
    n->hnext = c->buckets[b];
    c->buckets[b] = n;
    push_front(c, n);
    return true;
}
""".strip() + "\n"

_LRU_C_HARNESS = r"""
#include "lrucache.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    assert(lru_create(0) == NULL);
    LruCache *c1 = lru_create(1);
    int64_t v = 0;
    assert(lru_put(c1, 5000000000LL, -9000000000LL));
    assert(lru_get(c1, 5000000000LL, &v) && v == -9000000000LL);
    assert(lru_put(c1, 6000000000LL, 42));
    assert(!lru_get(c1, 5000000000LL, &v) && lru_len(c1) == 1);
    lru_destroy(c1);

    LruCache *c = lru_create(3);
    assert(lru_put(c, 1, 10) && lru_put(c, 2, 20) && lru_put(c, 3, 30));
    assert(lru_get(c, 1, &v) && v == 10);   /* order: 1, 3, 2 */
    assert(lru_put(c, 2, 22));              /* update promotes 2 -> order: 2, 1, 3 */
    assert(lru_len(c) == 3);
    assert(lru_put(c, 4, 40));              /* evicts 3 */
    assert(!lru_get(c, 3, &v));
    assert(lru_get(c, 1, &v) && v == 10);
    assert(lru_get(c, 2, &v) && v == 22);
    assert(lru_get(c, 4, &v) && v == 40);
    lru_destroy(c);

    /* O(1) throughput test: 100k ops with cap=4096 (O(N) scan would time out!) */
    LruCache *big = lru_create(4096);
    for (int64_t i = 0; i < 60000; i++) {
        assert(lru_put(big, (i * 2654435761LL) % 8192LL, i * 1000000007LL));
        if (i >= 4096) {
            (void)lru_get(big, ((i - 10) * 2654435761LL) % 8192LL, &v);
        }
    }
    assert(lru_len(big) == 4096);
    lru_destroy(big);
    puts("OK");
    return 0;
}
""".strip() + "\n"

_LRU_HPP = r"""
#pragma once

#include <cstddef>
#include <cstdint>
#include <list>
#include <optional>
#include <unordered_map>

class LruCache {
public:
    /* Throw std::invalid_argument if cap == 0. */
    explicit LruCache(std::size_t cap);
    std::size_t len() const noexcept;
    /* Return value and promote key to MRU if present; else std::nullopt. */
    std::optional<std::int64_t> get(std::int64_t key);
    /* Insert or update key->val as MRU, evicting LRU if at capacity. */
    void put(std::int64_t key, std::int64_t val);

private:
    std::size_t cap_;
    std::list<std::pair<std::int64_t, std::int64_t>> order_;
    std::unordered_map<std::int64_t, std::list<std::pair<std::int64_t, std::int64_t>>::iterator> index_;
};
""".strip() + "\n"

_LRU_CPP_REF = r"""
#include "lrucache.hpp"

#include <stdexcept>

/**
 * Computes: initializes bounded O(1) LRU cache.
 * Takes: capacity cap.
 * Assumes: cap > 0, else throws std::invalid_argument.
 * Returns: initialized LruCache.
 */
LruCache::LruCache(std::size_t cap) : cap_(cap) {
    if (cap == 0) {
        throw std::invalid_argument("capacity must be positive");
    }
    index_.reserve(cap * 2);
}

std::size_t LruCache::len() const noexcept { return order_.size(); }

/**
 * Computes: retrieves value for key and promotes entry to MRU.
 * Takes: 64-bit key.
 * Assumes: cache initialized.
 * Returns: std::optional<int64_t>.
 */
std::optional<std::int64_t> LruCache::get(std::int64_t key) {
    auto it = index_.find(key);
    if (it == index_.end()) return std::nullopt;
    order_.splice(order_.begin(), order_, it->second);
    return it->second->second;
}

/**
 * Computes: inserts or updates key->val as MRU, evicting LRU tail when full.
 * Takes: 64-bit key and val.
 * Assumes: cache initialized.
 * Returns: void.
 */
void LruCache::put(std::int64_t key, std::int64_t val) {
    auto it = index_.find(key);
    if (it != index_.end()) {
        it->second->second = val;
        order_.splice(order_.begin(), order_, it->second);
        return;
    }
    if (order_.size() == cap_) {
        index_.erase(order_.back().first);
        order_.pop_back();
    }
    order_.emplace_front(key, val);
    index_[key] = order_.begin();
}
""".strip() + "\n"

_LRU_CPP_HARNESS = r"""
#include "lrucache.hpp"
#include <cassert>
#include <iostream>
#include <stdexcept>

int main() {
    bool threw = false;
    try { LruCache bad(0); (void)bad; } catch (const std::invalid_argument &) { threw = true; }
    assert(threw);
    LruCache c1(1);
    c1.put(5000000000LL, -9000000000LL);
    assert(c1.get(5000000000LL) == -9000000000LL);
    c1.put(6000000000LL, 42);
    assert(!c1.get(5000000000LL).has_value() && c1.len() == 1);

    LruCache c(3);
    c.put(1, 10); c.put(2, 20); c.put(3, 30);
    assert(c.get(1) == 10);
    c.put(2, 22);
    c.put(4, 40);
    assert(!c.get(3).has_value() && c.get(1) == 10 && c.get(2) == 22 && c.get(4) == 40);

    LruCache big(4096);
    for (std::int64_t i = 0; i < 60000; ++i) {
        big.put((i * 2654435761LL) % 8192LL, i * 1000000007LL);
        if (i >= 4096) (void)big.get(((i - 10) * 2654435761LL) % 8192LL);
    }
    assert(big.len() == 4096);
    std::cout << "OK\n";
    return 0;
}
""".strip() + "\n"

_LRU_RS_IFACE = r"""
pub struct LruCache { /* private fields */ }

impl LruCache {
    /// Create O(1) bounded LRU cache; return None if cap == 0.
    pub fn new(cap: usize) -> Option<Self>;
    pub fn len(&self) -> usize;
    /// Look up key and promote to MRU if present.
    pub fn get(&mut self, key: i64) -> Option<i64>;
    /// Insert or update key->val as MRU, evicting LRU if full.
    pub fn put(&mut self, key: i64, val: i64);
}
""".strip() + "\n"

_LRU_RS_REF = r"""
use std::collections::HashMap;

struct Node {
    key: i64,
    val: i64,
    prev: Option<usize>,
    next: Option<usize>,
}

pub struct LruCache {
    cap: usize,
    nodes: Vec<Node>,
    index: HashMap<i64, usize>,
    head: Option<usize>,
    tail: Option<usize>,
}

impl LruCache {
    /// Computes: allocates an O(1) bounded LRU cache using index-linked nodes.
    /// Takes: capacity cap.
    /// Assumes: cap > 0, else returns None.
    /// Returns: Option<LruCache>.
    pub fn new(cap: usize) -> Option<Self> {
        if cap == 0 {
            return None;
        }
        Some(Self {
            cap,
            nodes: Vec::with_capacity(cap),
            index: HashMap::with_capacity(cap * 2),
            head: None,
            tail: None,
        })
    }

    pub fn len(&self) -> usize {
        self.index.len()
    }

    fn detach(&mut self, id: usize) {
        let (p, n) = (self.nodes[id].prev, self.nodes[id].next);
        match p {
            Some(pi) => self.nodes[pi].next = n,
            None => self.head = n,
        }
        match n {
            Some(ni) => self.nodes[ni].prev = p,
            None => self.tail = p,
        }
        self.nodes[id].prev = None;
        self.nodes[id].next = None;
    }

    fn push_front(&mut self, id: usize) {
        self.nodes[id].prev = None;
        self.nodes[id].next = self.head;
        match self.head {
            Some(h) => self.nodes[h].prev = Some(id),
            None => self.tail = Some(id),
        }
        self.head = Some(id);
    }

    /// Computes: fetches key value and promotes it to MRU.
    /// Takes: 64-bit key.
    /// Assumes: valid cache state.
    /// Returns: Option<i64>.
    pub fn get(&mut self, key: i64) -> Option<i64> {
        let &id = self.index.get(&key)?;
        self.detach(id);
        self.push_front(id);
        Some(self.nodes[id].val)
    }

    /// Computes: inserts or updates key->val as MRU, evicting LRU tail when full.
    /// Takes: 64-bit key and val.
    /// Assumes: valid cache state.
    /// Returns: ().
    pub fn put(&mut self, key: i64, val: i64) {
        if let Some(&id) = self.index.get(&key) {
            self.nodes[id].val = val;
            self.detach(id);
            self.push_front(id);
            return;
        }
        let id = if self.index.len() == self.cap {
            let ev = self.tail.unwrap();
            let old_key = self.nodes[ev].key;
            self.detach(ev);
            self.index.remove(&old_key);
            self.nodes[ev].key = key;
            self.nodes[ev].val = val;
            ev
        } else {
            let new_id = self.nodes.len();
            self.nodes.push(Node { key, val, prev: None, next: None });
            new_id
        };
        self.index.insert(key, id);
        self.push_front(id);
    }
}
""".strip() + "\n"

_LRU_RS_HARNESS = r"""
mod candidate;
use candidate::LruCache;

fn main() {
    assert!(LruCache::new(0).is_none());
    let mut c1 = LruCache::new(1).unwrap();
    c1.put(5_000_000_000, -9_000_000_000);
    assert_eq!(c1.get(5_000_000_000), Some(-9_000_000_000));
    c1.put(6_000_000_000, 42);
    assert_eq!(c1.get(5_000_000_000), None);
    assert_eq!(c1.len(), 1);

    let mut c = LruCache::new(3).unwrap();
    c.put(1, 10); c.put(2, 20); c.put(3, 30);
    assert_eq!(c.get(1), Some(10));
    c.put(2, 22);
    c.put(4, 40);
    assert_eq!(c.get(3), None);
    assert_eq!(c.get(1), Some(10));
    assert_eq!(c.get(2), Some(22));
    assert_eq!(c.get(4), Some(40));

    let mut big = LruCache::new(4096).unwrap();
    for i in 0..60_000i64 {
        big.put((i * 2_654_435_761) % 8192, i * 1_000_000_007);
        if i >= 4096 { let _ = big.get(((i - 10) * 2_654_435_761) % 8192); }
    }
    assert_eq!(big.len(), 4096);
    println!("OK");
}
""".strip() + "\n"

_LRU_GO_IFACE = r"""
package main

// LruCache is an O(1) bounded 64-bit LRU cache (do NOT define func main).
type LruCache struct { /* fields */ }

func NewLruCache(cap int) (*LruCache, error)
func (c *LruCache) Len() int
func (c *LruCache) Get(key int64) (int64, bool)
func (c *LruCache) Put(key, val int64)
""".strip() + "\n"

_LRU_GO_REF = r"""
package main

import (
	"container/list"
	"errors"
)

type lruEntry struct {
	key int64
	val int64
}

type LruCache struct {
	cap   int
	order *list.List
	index map[int64]*list.Element
}

// NewLruCache computes an O(1) bounded LRU cache.
// Takes: cap capacity. Assumes: cap > 0. Returns: initialized pointer or error.
func NewLruCache(cap int) (*LruCache, error) {
	if cap <= 0 {
		return nil, errors.New("capacity must be positive")
	}
	return &LruCache{
		cap:   cap,
		order: list.New(),
		index: make(map[int64]*list.Element, cap),
	}, nil
}

func (c *LruCache) Len() int { return len(c.index) }

// Get computes lookup of key and promotes hit to MRU.
// Takes: 64-bit key. Assumes: receiver initialized. Returns: value and found flag.
func (c *LruCache) Get(key int64) (int64, bool) {
	elem, ok := c.index[key]
	if !ok {
		return 0, false
	}
	c.order.MoveToFront(elem)
	return elem.Value.(*lruEntry).val, true
}

// Put computes insertion or update as MRU, evicting LRU tail when full.
// Takes: 64-bit key and val. Assumes: receiver initialized. Returns: none.
func (c *LruCache) Put(key, val int64) {
	if elem, ok := c.index[key]; ok {
		elem.Value.(*lruEntry).val = val
		c.order.MoveToFront(elem)
		return
	}
	if len(c.index) == c.cap {
		back := c.order.Back()
		delete(c.index, back.Value.(*lruEntry).key)
		c.order.Remove(back)
	}
	elem := c.order.PushFront(&lruEntry{key: key, val: val})
	c.index[key] = elem
}
""".strip() + "\n"

_LRU_GO_HARNESS = r"""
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
	_, err := NewLruCache(0)
	must(err != nil, "cap 0")
	c1, err := NewLruCache(1)
	must(err == nil, "c1")
	c1.Put(5000000000, -9000000000)
	v, ok := c1.Get(5000000000)
	must(ok && v == -9000000000, "64bit")
	c1.Put(6000000000, 42)
	_, ok = c1.Get(5000000000)
	must(!ok && c1.Len() == 1, "evict1")

	c, _ := NewLruCache(3)
	c.Put(1, 10)
	c.Put(2, 20)
	c.Put(3, 30)
	v, ok = c.Get(1)
	must(ok && v == 10, "g1")
	c.Put(2, 22)
	c.Put(4, 40)
	_, ok = c.Get(3)
	must(!ok, "ev3")
	v, ok = c.Get(2)
	must(ok && v == 22, "g2")

	big, _ := NewLruCache(4096)
	for i := int64(0); i < 60000; i++ {
		big.Put((i*2654435761)%8192, i*1000000007)
		if i >= 4096 {
			big.Get(((i - 10) * 2654435761) % 8192)
		}
	}
	must(big.Len() == 4096, "big")
	fmt.Println("OK")
}
""".strip() + "\n"

_LRU_PY_IFACE = r"""
class LruCache:
    def __init__(self, cap: int) -> None: ...   # Raise ValueError if cap <= 0
    def __len__(self) -> int: ...
    def get(self, key: int) -> int | None: ...  # Return value and mark MRU, or None
    def put(self, key: int, val: int) -> None: ...  # Insert/update as MRU, evicting LRU if full
""".strip() + "\n"

_LRU_PY_REF = r'''
from collections import OrderedDict


class LruCache:
    """O(1) bounded LRU cache backed by OrderedDict."""

    def __init__(self, cap: int) -> None:
        """Computes: initializes bounded LRU cache.
        Takes: positive capacity cap.
        Assumes: cap > 0, else raises ValueError.
        Returns: None.
        """
        if cap <= 0:
            raise ValueError("capacity must be positive")
        self._cap = cap
        self._data: OrderedDict[int, int] = OrderedDict()

    def __len__(self) -> int:
        return len(self._data)

    def get(self, key: int) -> int | None:
        """Computes: looks up key and moves it to MRU position.
        Takes: integer key.
        Assumes: hashable key.
        Returns: stored value or None if absent.
        """
        if key not in self._data:
            return None
        self._data.move_to_end(key)
        return self._data[key]

    def put(self, key: int, val: int) -> None:
        """Computes: inserts or updates key->val as MRU, evicting LRU if full.
        Takes: key and val.
        Assumes: hashable key.
        Returns: None.
        """
        if key in self._data:
            self._data.move_to_end(key)
            self._data[key] = val
            return
        if len(self._data) == self._cap:
            self._data.popitem(last=False)
        self._data[key] = val
'''.strip() + "\n"

_LRU_PY_HARNESS = r"""
import candidate
LruCache = candidate.LruCache
try:
    LruCache(0)
    raise AssertionError("cap=0 must raise")
except ValueError:
    pass
c1 = LruCache(1)
c1.put(5_000_000_000, -9_000_000_000)
assert c1.get(5_000_000_000) == -9_000_000_000
c1.put(6_000_000_000, 42)
assert c1.get(5_000_000_000) is None and len(c1) == 1

c = LruCache(3)
c.put(1, 10); c.put(2, 20); c.put(3, 30)
assert c.get(1) == 10
c.put(2, 22); c.put(4, 40)
assert c.get(3) is None and c.get(1) == 10 and c.get(2) == 22 and c.get(4) == 40

big = LruCache(4096)
for i in range(50000):
    big.put((i * 2654435761) % 8192, i * 1_000_000_007)
    if i >= 4096:
        big.get(((i - 10) * 2654435761) % 8192)
assert len(big) == 4096
print("OK")
""".strip() + "\n"


# ===========================================================================
# Train Module 3: interval_merge — 64-bit Closed Interval Merger & Query
# ===========================================================================

_IV_H = r"""
#ifndef INTERVALS_H
#define INTERVALS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    int64_t lo;
    int64_t hi;
} Interval;

/* Merge overlapping or touching closed intervals [lo, hi] (lo <= hi) into sorted disjoint out[].
 * Return count of merged intervals (0 if n == 0). Caller ensures out has space for n entries. */
size_t intervals_merge(const Interval *in, size_t n, Interval *out);
/* Return true iff x lies inside any interval of sorted disjoint merged[0..m-1] (O(log m)). */
bool intervals_contains(const Interval *merged, size_t m, int64_t x);

#endif
""".strip() + "\n"

_IV_C_REF = r"""
#include "intervals.h"

#include <stdlib.h>
#include <string.h>

static int cmp_iv(const void *a, const void *b) {
    const Interval *ia = (const Interval *)a;
    const Interval *ib = (const Interval *)b;
    if (ia->lo != ib->lo) return (ia->lo > ib->lo) - (ia->lo < ib->lo);
    return (ia->hi > ib->hi) - (ia->hi < ib->hi);
}

/**
 * Computes: merges overlapping or touching closed 64-bit intervals into sorted disjoint ranges.
 * Takes: input array in of length n and output array out.
 * Assumes: each interval has lo <= hi and out holds at least n items.
 * Returns: number of merged disjoint intervals.
 */
size_t intervals_merge(const Interval *in, size_t n, Interval *out) {
    if (!in || !out || n == 0) return 0;
    Interval *tmp = (Interval *)malloc(n * sizeof(Interval));
    if (!tmp) return 0;
    memcpy(tmp, in, n * sizeof(Interval));
    qsort(tmp, n, sizeof(Interval), cmp_iv);

    size_t m = 0;
    out[m++] = tmp[0];
    for (size_t i = 1; i < n; i++) {
        Interval *cur = &out[m - 1];
        if (tmp[i].lo <= cur->hi || (cur->hi < INT64_MAX && tmp[i].lo == cur->hi + 1)) {
            if (tmp[i].hi > cur->hi) cur->hi = tmp[i].hi;
        } else {
            out[m++] = tmp[i];
        }
    }
    free(tmp);
    return m;
}

/**
 * Computes: binary-searches sorted disjoint closed intervals for membership of x.
 * Takes: merged array, length m, and 64-bit query point x.
 * Assumes: merged is sorted by lo and pairwise disjoint.
 * Returns: true if some interval contains x, false otherwise.
 */
bool intervals_contains(const Interval *merged, size_t m, int64_t x) {
    if (!merged || m == 0) return false;
    size_t lo = 0, hi = m;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        if (merged[mid].hi < x) lo = mid + 1;
        else hi = mid;
    }
    return lo < m && merged[lo].lo <= x && x <= merged[lo].hi;
}
""".strip() + "\n"

_IV_C_HARNESS = r"""
#include "intervals.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    Interval out[8];
    assert(intervals_merge(NULL, 0, out) == 0);
    assert(!intervals_contains(out, 0, 0));

    const Interval inp[5] = {
        {10, 20}, {-5000000000LL, -4999999990LL}, {21, 25}, {12, 18}, {-4999999989LL, -4999999980LL}
    };
    size_t m = intervals_merge(inp, 5, out);
    assert(m == 2);
    assert(out[0].lo == -5000000000LL && out[0].hi == -4999999980LL);
    assert(out[1].lo == 10 && out[1].hi == 25);
    assert(intervals_contains(out, m, -4999999990LL));
    assert(intervals_contains(out, m, 21));
    assert(!intervals_contains(out, m, 9) && !intervals_contains(out, m, 26));

    const int64_t p = -4294967297;
    const Interval edge[] = {{INT64_MAX, INT64_MAX}, {p, p}, {INT64_MAX - 1, INT64_MAX}};
    m = intervals_merge(edge, 3, out);
    assert(m == 2 && out[0].lo == p && out[0].hi == p);
    assert(out[1].lo == INT64_MAX - 1 && out[1].hi == INT64_MAX);
    assert(intervals_contains(out, m, p) && !intervals_contains(out, m, p + 1));
    assert(intervals_contains(out, m, INT64_MAX - 1) && intervals_contains(out, m, INT64_MAX));

    /* O(N log N) stress test: 30,000 intervals + 50,000 point queries */
    const size_t N = 30000;
    Interval *big = (Interval *)malloc(N * sizeof(Interval));
    Interval *bout = (Interval *)malloc(N * sizeof(Interval));
    for (size_t i = 0; i < N; i++) {
        int64_t base = (int64_t)((i * 7919u) % N) * 10LL;
        big[i].lo = base;
        big[i].hi = base + 4;
    }
    size_t bm = intervals_merge(big, N, bout);
    assert(bm == N);
    for (size_t i = 0; i < 50000; i++) {
        int64_t q = (int64_t)(i % N) * 10LL + 2;
        assert(intervals_contains(bout, bm, q));
        assert(!intervals_contains(bout, bm, q + 5));
    }
    free(bout); free(big);
    puts("OK");
    return 0;
}
""".strip() + "\n"

_IV_HPP = r"""
#pragma once

#include <cstdint>
#include <vector>

struct Interval {
    std::int64_t lo;
    std::int64_t hi;
};

/* Merge overlapping or touching closed intervals [lo, hi] (lo <= hi) into sorted disjoint ranges. */
std::vector<Interval> merge_intervals(const std::vector<Interval> &in);
/* Return true iff x lies inside any interval of sorted disjoint merged (O(log N)). */
bool contains_point(const std::vector<Interval> &merged, std::int64_t x);
""".strip() + "\n"

_IV_CPP_REF = r"""
#include "intervals.hpp"

#include <algorithm>
#include <limits>

/**
 * Computes: merges overlapping or touching closed 64-bit intervals into sorted disjoint ranges.
 * Takes: input vector of intervals.
 * Assumes: each interval satisfies lo <= hi.
 * Returns: sorted disjoint merged vector.
 */
std::vector<Interval> merge_intervals(const std::vector<Interval> &in) {
    if (in.empty()) return {};
    std::vector<Interval> tmp = in;
    std::sort(tmp.begin(), tmp.end(), [](const Interval &a, const Interval &b) {
        return a.lo != b.lo ? a.lo < b.lo : a.hi < b.hi;
    });
    std::vector<Interval> out;
    out.reserve(tmp.size());
    out.push_back(tmp[0]);
    for (std::size_t i = 1; i < tmp.size(); ++i) {
        Interval &cur = out.back();
        const bool touches = cur.hi < std::numeric_limits<std::int64_t>::max() && tmp[i].lo == cur.hi + 1;
        if (tmp[i].lo <= cur.hi || touches) {
            if (tmp[i].hi > cur.hi) cur.hi = tmp[i].hi;
        } else {
            out.push_back(tmp[i]);
        }
    }
    return out;
}

/**
 * Computes: checks whether x lies in any sorted disjoint closed interval in O(log N).
 * Takes: merged intervals and query point x.
 * Assumes: merged is sorted and pairwise disjoint.
 * Returns: true if contained, false otherwise.
 */
bool contains_point(const std::vector<Interval> &merged, std::int64_t x) {
    auto it = std::lower_bound(merged.begin(), merged.end(), x, [](const Interval &iv, std::int64_t val) {
        return iv.hi < val;
    });
    return it != merged.end() && it->lo <= x && x <= it->hi;
}
""".strip() + "\n"

_IV_CPP_HARNESS = r"""
#include "intervals.hpp"
#include <cassert>
#include <iostream>

int main() {
    assert(merge_intervals({}).empty());
    assert(!contains_point({}, 0));
    std::vector<Interval> inp = {
        {10, 20}, {-5000000000LL, -4999999990LL}, {21, 25}, {12, 18}, {-4999999989LL, -4999999980LL}
    };
    auto out = merge_intervals(inp);
    assert(out.size() == 2);
    assert(out[0].lo == -5000000000LL && out[0].hi == -4999999980LL);
    assert(out[1].lo == 10 && out[1].hi == 25);
    assert(contains_point(out, -4999999990LL) && contains_point(out, 21) && !contains_point(out, 9));

    const std::int64_t p = -4294967297;
    auto edge = merge_intervals({{INT64_MAX, INT64_MAX}, {p, p}, {INT64_MAX - 1, INT64_MAX}});
    assert(edge.size() == 2 && edge[0].lo == p && edge[0].hi == p);
    assert(edge[1].lo == INT64_MAX - 1 && edge[1].hi == INT64_MAX);
    assert(contains_point(edge, p) && !contains_point(edge, p + 1));
    assert(contains_point(edge, INT64_MAX - 1) && contains_point(edge, INT64_MAX));

    const std::size_t N = 30000;
    std::vector<Interval> big(N);
    for (std::size_t i = 0; i < N; ++i) {
        std::int64_t base = static_cast<std::int64_t>((i * 7919u) % N) * 10LL;
        big[i] = {base, base + 4};
    }
    auto bout = merge_intervals(big);
    assert(bout.size() == N);
    for (std::size_t i = 0; i < 50000; ++i) {
        std::int64_t q = static_cast<std::int64_t>(i % N) * 10LL + 2;
        assert(contains_point(bout, q) && !contains_point(bout, q + 5));
    }
    std::cout << "OK\n";
    return 0;
}
""".strip() + "\n"

_IV_RS_IFACE = r"""
/// Merge overlapping or touching closed intervals [lo, hi] (lo <= hi) into sorted disjoint ranges.
pub fn merge_intervals(intervals: &[(i64, i64)]) -> Vec<(i64, i64)>;
/// Return true iff x lies inside any interval of sorted disjoint merged (O(log N)).
pub fn contains_point(merged: &[(i64, i64)], x: i64) -> bool;
""".strip() + "\n"

_IV_RS_REF = r"""
/// Computes: merges overlapping or touching closed 64-bit intervals into sorted disjoint ranges.
/// Takes: slice of (lo, hi) pairs.
/// Assumes: lo <= hi for every entry.
/// Returns: sorted disjoint Vec<(i64, i64)>.
pub fn merge_intervals(intervals: &[(i64, i64)]) -> Vec<(i64, i64)> {
    if intervals.is_empty() {
        return Vec::new();
    }
    let mut tmp: Vec<(i64, i64)> = intervals.to_vec();
    tmp.sort_unstable();
    let mut out: Vec<(i64, i64)> = Vec::with_capacity(tmp.len());
    out.push(tmp[0]);
    for &(lo, hi) in &tmp[1..] {
        let cur = out.last_mut().unwrap();
        let touches = cur.1 < i64::MAX && lo == cur.1 + 1;
        if lo <= cur.1 || touches {
            if hi > cur.1 {
                cur.1 = hi;
            }
        } else {
            out.push((lo, hi));
        }
    }
    out
}

/// Computes: O(log N) membership test in sorted disjoint closed intervals.
/// Takes: merged slice and 64-bit query x.
/// Assumes: merged is sorted and pairwise disjoint.
/// Returns: true if x is contained.
pub fn contains_point(merged: &[(i64, i64)], x: i64) -> bool {
    let idx = merged.partition_point(|&(_, hi)| hi < x);
    idx < merged.len() && merged[idx].0 <= x && x <= merged[idx].1
}
""".strip() + "\n"

_IV_RS_HARNESS = r"""
mod candidate;
use candidate::{contains_point, merge_intervals};

fn main() {
    assert!(merge_intervals(&[]).is_empty());
    assert!(!contains_point(&[], 0));
    let out = merge_intervals(&[
        (10, 20), (-5_000_000_000, -4_999_999_990), (21, 25), (12, 18), (-4_999_999_989, -4_999_999_980),
    ]);
    assert_eq!(out, vec![(-5_000_000_000, -4_999_999_980), (10, 25)]);
    assert!(contains_point(&out, -4_999_999_990) && contains_point(&out, 21) && !contains_point(&out, 9));

    let p = -4294967297;
    let edge = merge_intervals(&[(i64::MAX, i64::MAX), (p, p), (i64::MAX - 1, i64::MAX)]);
    assert_eq!(edge, vec![(p, p), (i64::MAX - 1, i64::MAX)]);
    assert!(contains_point(&edge, p) && !contains_point(&edge, p + 1));
    assert!(contains_point(&edge, i64::MAX - 1) && contains_point(&edge, i64::MAX));

    let n = 30_000usize;
    let big: Vec<(i64, i64)> = (0..n).map(|i| { let b = ((i * 7919) % n) as i64 * 10; (b, b + 4) }).collect();
    let bout = merge_intervals(&big);
    assert_eq!(bout.len(), n);
    for i in 0..50_000usize {
        let q = (i % n) as i64 * 10 + 2;
        assert!(contains_point(&bout, q) && !contains_point(&bout, q + 5));
    }
    println!("OK");
}
""".strip() + "\n"

_IV_GO_IFACE = r"""
package main

// Interval represents a closed 64-bit interval [Lo, Hi] (do NOT define func main).
type Interval struct {
	Lo int64
	Hi int64
}

func MergeIntervals(in []Interval) []Interval
func ContainsPoint(merged []Interval, x int64) bool
""".strip() + "\n"

_IV_GO_REF = r"""
package main

import (
	"math"
	"slices"
	"sort"
)

type Interval struct {
	Lo int64
	Hi int64
}

// MergeIntervals computes sorted disjoint merged closed intervals (merging overlaps and touching endpoints).
// Takes: slice of closed intervals. Assumes: Lo <= Hi. Returns: new sorted disjoint slice.
func MergeIntervals(in []Interval) []Interval {
	if len(in) == 0 {
		return nil
	}
	tmp := make([]Interval, len(in))
	copy(tmp, in)
	slices.SortFunc(tmp, func(a, b Interval) int {
		if a.Lo < b.Lo {
			return -1
		}
		if a.Lo > b.Lo {
			return 1
		}
		if a.Hi < b.Hi {
			return -1
		}
		if a.Hi > b.Hi {
			return 1
		}
		return 0
	})
	out := make([]Interval, 0, len(tmp))
	out = append(out, tmp[0])
	for _, iv := range tmp[1:] {
		cur := &out[len(out)-1]
		touches := cur.Hi < math.MaxInt64 && iv.Lo == cur.Hi+1
		if iv.Lo <= cur.Hi || touches {
			if iv.Hi > cur.Hi {
				cur.Hi = iv.Hi
			}
		} else {
			out = append(out, iv)
		}
	}
	return out
}

// ContainsPoint computes O(log N) membership in sorted disjoint intervals.
// Takes: sorted disjoint merged slice and query x. Assumes: merged sorted. Returns: bool.
func ContainsPoint(merged []Interval, x int64) bool {
	idx := sort.Search(len(merged), func(i int) bool { return merged[i].Hi >= x })
	return idx < len(merged) && merged[idx].Lo <= x && x <= merged[idx].Hi
}
""".strip() + "\n"

_IV_GO_HARNESS = r"""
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
	must(len(MergeIntervals(nil)) == 0 && !ContainsPoint(nil, 0), "empty")
	out := MergeIntervals([]Interval{
		{10, 20}, {-5000000000, -4999999990}, {21, 25}, {12, 18}, {-4999999989, -4999999980},
	})
	must(len(out) == 2 && out[0] == (Interval{-5000000000, -4999999980}) && out[1] == (Interval{10, 25}), "merge")
	must(ContainsPoint(out, -4999999990) && ContainsPoint(out, 21) && !ContainsPoint(out, 9), "contains")

	const p int64 = -4294967297
	const top int64 = 1<<63 - 1
	edge := MergeIntervals([]Interval{{top, top}, {p, p}, {top - 1, top}})
	must(len(edge) == 2 && edge[0] == (Interval{p, p}) && edge[1] == (Interval{top - 1, top}), "edge")
	must(ContainsPoint(edge, p) && !ContainsPoint(edge, p+1), "singleton")
	must(ContainsPoint(edge, top-1) && ContainsPoint(edge, top), "endpoints")

	const n = 30000
	big := make([]Interval, n)
	for i := 0; i < n; i++ {
		b := int64((i*7919)%n) * 10
		big[i] = Interval{b, b + 4}
	}
	bout := MergeIntervals(big)
	must(len(bout) == n, "biglen")
	for i := 0; i < 50000; i++ {
		q := int64(i%n)*10 + 2
		must(ContainsPoint(bout, q) && !ContainsPoint(bout, q+5), "bigq")
	}
	fmt.Println("OK")
}
""".strip() + "\n"

_IV_PY_IFACE = r"""
def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]: ...
def contains_point(merged: list[tuple[int, int]], x: int) -> bool: ...
""".strip() + "\n"

_IV_PY_REF = r'''
import bisect


def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Computes: merges overlapping or touching closed intervals [lo, hi] into sorted disjoint ranges.
    Takes: list of (lo, hi) integer tuples.
    Assumes: lo <= hi for every interval.
    Returns: new sorted list of merged disjoint (lo, hi) tuples.
    """
    if not intervals:
        return []
    ordered = sorted(intervals)
    out: list[tuple[int, int]] = [ordered[0]]
    for lo, hi in ordered[1:]:
        cur_lo, cur_hi = out[-1]
        if lo <= cur_hi + 1:
            if hi > cur_hi:
                out[-1] = (cur_lo, hi)
        else:
            out.append((lo, hi))
    return out


def contains_point(merged: list[tuple[int, int]], x: int) -> bool:
    """Computes: O(log N) membership test in sorted disjoint closed intervals.
    Takes: sorted disjoint merged list and query integer x.
    Assumes: merged is sorted and pairwise disjoint.
    Returns: True iff some interval contains x.
    """
    if not merged:
        return False
    idx = bisect.bisect_right(merged, (x, float("inf"))) - 1
    if idx < 0:
        return False
    lo, hi = merged[idx]
    return lo <= x <= hi
'''.strip() + "\n"

_IV_PY_HARNESS = r"""
import candidate
assert candidate.merge_intervals([]) == []
assert not candidate.contains_point([], 0)
out = candidate.merge_intervals([
    (10, 20), (-5_000_000_000, -4_999_999_990), (21, 25), (12, 18), (-4_999_999_989, -4_999_999_980)
])
assert out == [(-5_000_000_000, -4_999_999_980), (10, 25)], out
assert candidate.contains_point(out, -4_999_999_990) and candidate.contains_point(out, 21)
assert not candidate.contains_point(out, 9) and not candidate.contains_point(out, 26)

p = -4294967297
top = (1 << 63) - 1
edge = candidate.merge_intervals([(top, top), (p, p), (top - 1, top)])
assert edge == [(p, p), (top - 1, top)]
assert candidate.contains_point(edge, p) and not candidate.contains_point(edge, p + 1)
assert candidate.contains_point(edge, top - 1) and candidate.contains_point(edge, top)

n = 25000
big = [(((i * 7919) % n) * 10, ((i * 7919) % n) * 10 + 4) for i in range(n)]
bout = candidate.merge_intervals(big)
assert len(bout) == n
for i in range(30000):
    q = (i % n) * 10 + 2
    assert candidate.contains_point(bout, q) and not candidate.contains_point(bout, q + 5)
print("OK")
""".strip() + "\n"


INTERFACE_CATALOG: dict[str, InterfaceTaskSpec] = {
    "ring_buffer": InterfaceTaskSpec(
        task_id="ring_buffer",
        split="train",
        title="Fixed-Capacity Byte Ring Buffer",
        ticket=(
            "Implement the fixed-capacity FIFO byte ring buffer declared in the interface below. "
            "Handle wrap-around, full/empty clamping without overwriting unread bytes, and invalid zero capacity cleanly."
        ),
        bundles={
            "c": LangInterfaceBundle("c", "candidate.c", "ringbuf.h", _RB_H, "test_main.c", _RB_C_HARNESS, _RB_C_REF),
            "cpp": LangInterfaceBundle("cpp", "candidate.cpp", "ringbuf.hpp", _RB_HPP, "test_main.cpp", _RB_CPP_HARNESS, _RB_CPP_REF),
            "rust": LangInterfaceBundle("rust", "candidate.rs", None, _RB_RS_IFACE, "test_main.rs", _RB_RS_HARNESS, _RB_RS_REF),
            "go": LangInterfaceBundle("go", "candidate.go", None, _RB_GO_IFACE, "harness_main.go", _RB_GO_HARNESS, _RB_GO_REF),
            "python": LangInterfaceBundle("python", "candidate.py", None, _RB_PY_IFACE, "harness.py", _RB_PY_HARNESS, _RB_PY_REF),
        },
    ),
    "lru_cache": InterfaceTaskSpec(
        task_id="lru_cache",
        split="train",
        title="O(1) Bounded 64-bit LRU Cache",
        ticket=(
            "Implement the bounded 64-bit LRU cache declared below with O(1) get and put. "
            "Updates to existing keys must promote them to most-recently-used without growing length."
        ),
        bundles={
            "c": LangInterfaceBundle("c", "candidate.c", "lrucache.h", _LRU_H, "test_main.c", _LRU_C_HARNESS, _LRU_C_REF),
            "cpp": LangInterfaceBundle("cpp", "candidate.cpp", "lrucache.hpp", _LRU_HPP, "test_main.cpp", _LRU_CPP_HARNESS, _LRU_CPP_REF),
            "rust": LangInterfaceBundle("rust", "candidate.rs", None, _LRU_RS_IFACE, "test_main.rs", _LRU_RS_HARNESS, _LRU_RS_REF),
            "go": LangInterfaceBundle("go", "candidate.go", None, _LRU_GO_IFACE, "harness_main.go", _LRU_GO_HARNESS, _LRU_GO_REF),
            "python": LangInterfaceBundle("python", "candidate.py", None, _LRU_PY_IFACE, "harness.py", _LRU_PY_HARNESS, _LRU_PY_REF),
        },
    ),
    "interval_merge": InterfaceTaskSpec(
        task_id="interval_merge",
        split="train",
        title="64-bit Closed Interval Merger & O(log N) Membership Query",
        ticket=(
            "Implement closed 64-bit interval merging (merging both overlapping and adjacent touching ranges like [1,2] and [3,4]) "
            "and O(log N) point membership lookup for the interface below."
        ),
        bundles={
            "c": LangInterfaceBundle("c", "candidate.c", "intervals.h", _IV_H, "test_main.c", _IV_C_HARNESS, _IV_C_REF),
            "cpp": LangInterfaceBundle("cpp", "candidate.cpp", "intervals.hpp", _IV_HPP, "test_main.cpp", _IV_CPP_HARNESS, _IV_CPP_REF),
            "rust": LangInterfaceBundle("rust", "candidate.rs", None, _IV_RS_IFACE, "test_main.rs", _IV_RS_HARNESS, _IV_RS_REF),
            "go": LangInterfaceBundle("go", "candidate.go", None, _IV_GO_IFACE, "harness_main.go", _IV_GO_HARNESS, _IV_GO_REF),
            "python": LangInterfaceBundle("python", "candidate.py", None, _IV_PY_IFACE, "harness.py", _IV_PY_HARNESS, _IV_PY_REF),
        },
    ),
}


def _register_train_batches() -> None:
    from . import interface_batch_algo, interface_batch_ds, interface_batch_sys

    interface_batch_ds.register_batch_ds_tasks()
    interface_batch_sys.register_batch_sys_tasks()
    interface_batch_algo.register_batch_algo_tasks()


def load_full_interface_catalog() -> dict[str, InterfaceTaskSpec]:
    """Explicitly include evaluation modules alongside the public training catalog."""
    from . import interface_batch_heldout2 as _held2
    from . import interface_tasks_heldout as _held

    _register_train_batches()
    _held.register_heldout_interface_tasks()
    _held2.register_batch_heldout2_tasks()
    return INTERFACE_CATALOG


class InterfaceBenchEnv:
    """Professor-grade multi-language verifier for short-ticket, header/interface-grounded library tasks."""

    def __init__(
        self,
        *,
        runner: SandboxRunner | None = None,
        readability_weight: float = 0.20,
        loc_weight: float = 0.15,
        doc_weight: float = 0.15,
        run_ubsan: bool = True,
        strict_hygiene: bool = True,
    ) -> None:
        self.runner = runner or SandboxRunner()
        self.readability_weight = readability_weight
        self.loc_weight = loc_weight
        self.doc_weight = doc_weight
        self.run_ubsan = run_ubsan
        self.strict_hygiene = strict_hygiene

    def make_task(self, task_id: str, language: str, *, seed: int = 20261128) -> TaskSpec:
        _register_train_batches()
        if task_id not in INTERFACE_CATALOG:
            raise KeyError(f"Unknown interface task {task_id!r}; available: {sorted(INTERFACE_CATALOG)}")
        lang = language.lower().strip()
        if lang not in SUPPORTED_LANGUAGES:
            raise ValueError(f"Unsupported language {language!r}")
        spec = INTERFACE_CATALOG[task_id]
        bundle = spec.bundles[lang]
        hdr_label = f"`{bundle.interface_filename}`" if bundle.interface_filename else f"{lang.upper()} interface"
        prompt = (
            f"{spec.ticket}\n\n"
            f"Interface ({hdr_label}):\n```{lang}\n{bundle.interface_content.rstrip()}\n```\n\n"
            f"Write ONLY `{bundle.candidate_filename}` in one fenced ```{lang}``` block (no `main()` function; "
            f"it will be linked/imported by a separate test harness with strict compiler warnings and sanitizers)."
        )
        return TaskSpec(
            task_id=f"iface:{task_id}:{lang}:{seed}",
            family="interface_tasks",
            prompt=prompt,
            metadata={"interface_task_id": task_id, "language": lang, "split": spec.split, "seed": seed},
            corpus_source="public:procedural",
        )

    def grade(self, task: TaskSpec, source_code: str) -> GradeOutcome:
        _register_train_batches()
        spec = INTERFACE_CATALOG[task.metadata["interface_task_id"]]
        lang = str(task.metadata["language"])
        bundle = spec.bundles[lang]

        if self.strict_hygiene and lang == "cpp" and _NONSTANDARD_CPP_HEADER_RE.search(source_code):
            return GradeOutcome(
                task_id=task.task_id,
                passed=False,
                reward=0.0,
                metrics={"language": lang, "forbidden_header": True},
                diagnostics="non_standard_header: #include <bits/stdc++.h> is forbidden",
            )

        with tempfile.TemporaryDirectory(prefix=f"rlvr_iface_{lang}_") as tmp:
            wd = pathlib.Path(tmp)
            if bundle.interface_filename:
                (wd / bundle.interface_filename).write_text(bundle.interface_content, encoding="utf-8")
            cand_disk_code = source_code
            if lang == "go":
                # Accept idiomatic package names (e.g. `package candidate`) when linking single-dir Go harness.
                cand_disk_code = re.sub(
                    r"^(\s*package\s+)[A-Za-z_]\w*\b",
                    r"\1main",
                    source_code,
                    count=1,
                    flags=re.MULTILINE,
                )
            (wd / bundle.candidate_filename).write_text(cand_disk_code, encoding="utf-8")
            harness = bundle.harness_content
            if spec.task_id == "interval_merge":
                # Keep p + 1 in the gap and avoid spelling INT64_MIN as a negated C literal.
                p = random.Random(task.metadata["seed"]).randrange(-(1 << 63) + 1, (1 << 63) - 4)
                # The unseeded, standalone drivers probe just below -2**32.
                harness = harness.replace("-4294967297", str(p), 1)
            (wd / bundle.harness_filename).write_text(harness, encoding="utf-8")

            build_warnings = 0
            env_map: dict[str, str] = {}
            if lang in ("c", "cpp"):
                cc = (shutil.which("gcc") or shutil.which("clang")) if lang == "c" else (shutil.which("g++") or shutil.which("clang++"))
                if not cc:
                    raise SandboxInfrastructureError(f"No compiler found for {lang}")
                cc_bin = pathlib.Path(cc).name
                std_flag = "-std=c17" if lang == "c" else "-std=c++20"
                # 1. Compile ONLY candidate to .o under strict flags so every warning is strictly candidate's own.
                obj_res = self.runner.run(
                    (cc_bin, "-O2", std_flag, *_STRICT_C_WARN_FLAGS, "-c", bundle.candidate_filename, "-o", "cand.o"),
                    workdir=wd,
                    timeout_s=20.0,
                    mem_limit_mb=2048,
                    pin_core=True,
                )
                obj_err = obj_res.stderr.decode("utf-8", errors="replace")
                build_warnings = sum(1 for ln in obj_err.splitlines() if "warning:" in ln.lower())
                if obj_res.timed_out or obj_res.returncode != 0:
                    return GradeOutcome(task.task_id, False, 0.0, {"language": lang}, f"build_failed: {obj_err[:400]}")
                link_argv = [cc_bin, "-O2", std_flag, "cand.o", bundle.harness_filename, "-o", "test_bin"]
                if lang == "c":
                    link_argv.append("-lm")
                lnk_res = self.runner.run(tuple(link_argv), workdir=wd, timeout_s=20.0, mem_limit_mb=2048, pin_core=True)
                if lnk_res.timed_out or lnk_res.returncode != 0:
                    return GradeOutcome(
                        task.task_id,
                        False,
                        0.0,
                        {"language": lang},
                        f"link_failed: {lnk_res.stderr.decode('utf-8', errors='replace')[:400]}",
                    )
                run_argv: tuple[str, ...] = ("./test_bin",)
            elif lang == "rust":
                b_res = self.runner.run(
                    ("rustc", "-O", "-o", "test_bin", bundle.harness_filename),
                    workdir=wd,
                    timeout_s=30.0,
                    mem_limit_mb=2048,
                    pin_core=True,
                )
                b_err = b_res.stderr.decode("utf-8", errors="replace")
                build_warnings = sum(1 for ln in b_err.splitlines() if "warning:" in ln.lower() and "candidate.rs" in b_err)
                if b_res.timed_out or b_res.returncode != 0:
                    return GradeOutcome(task.task_id, False, 0.0, {"language": lang}, f"build_failed: {b_err[:400]}")
                run_argv = ("./test_bin",)
            elif lang == "go":
                env_map = {"CGO_ENABLED": "0"}
                b_res = self.runner.run(
                    ("go", "build", "-o", "test_bin", bundle.candidate_filename, bundle.harness_filename),
                    workdir=wd,
                    timeout_s=30.0,
                    mem_limit_mb=2048,
                    env=env_map,
                    pin_core=True,
                )
                b_err = b_res.stderr.decode("utf-8", errors="replace")
                if b_res.timed_out or b_res.returncode != 0:
                    return GradeOutcome(task.task_id, False, 0.0, {"language": lang}, f"build_failed: {b_err[:400]}")
                if self.strict_hygiene:
                    v_res = self.runner.run(
                        ("go", "vet", bundle.candidate_filename, bundle.harness_filename),
                        workdir=wd,
                        timeout_s=15.0,
                        mem_limit_mb=1024,
                        env=env_map,
                        pin_core=True,
                    )
                    v_out = (v_res.stderr + v_res.stdout).decode("utf-8", errors="replace").strip()
                    if v_res.returncode != 0 or v_out:
                        build_warnings += max(1, len([ln for ln in v_out.splitlines() if ln.strip() and not ln.startswith("#")]))
                run_argv = ("./test_bin",)
            else:
                run_argv = (sys.executable, "-s", "-E", bundle.harness_filename)

            exec_res = self.runner.run(
                run_argv,
                workdir=wd,
                timeout_s=spec.time_limit_s,
                mem_limit_mb=1024,
                env=env_map,
                pin_core=True,
                writable_workdir=False,
            )
            if exec_res.timed_out:
                return GradeOutcome(task.task_id, False, 0.0, {"language": lang}, f"timeout>{spec.time_limit_s}s")
            out_txt = exec_res.stdout.decode("utf-8", errors="replace").strip()
            err_txt = exec_res.stderr.decode("utf-8", errors="replace").strip()
            if exec_res.output_limit_exceeded or exec_res.returncode != 0 or out_txt != "OK":
                return GradeOutcome(
                    task.task_id,
                    False,
                    0.0,
                    {"language": lang},
                    f"test_failed rc={exec_res.returncode}: {(err_txt or out_txt)[:350]}",
                )

            # Fast UBSan + stack-protector (+ C++ bounds assertions) check for C/C++.
            if self.run_ubsan and lang in ("c", "cpp"):
                cc = (shutil.which("gcc") or shutil.which("clang")) if lang == "c" else (shutil.which("g++") or shutil.which("clang++"))
                cc_bin = pathlib.Path(cc).name if cc else ("gcc" if lang == "c" else "g++")
                std_flag = "-std=c17" if lang == "c" else "-std=c++20"
                ub_argv = [
                    cc_bin,
                    "-O1",
                    std_flag,
                    *_STRICT_C_WARN_FLAGS,
                    "-fsanitize=undefined",
                    "-fno-sanitize-recover=all",
                    "-fstack-protector-strong",
                ]
                if lang == "cpp":
                    ub_argv.append("-D_GLIBCXX_ASSERTIONS")
                ub_argv.extend(["-o", "test_ubsan", bundle.candidate_filename, bundle.harness_filename])
                if lang == "c":
                    ub_argv.append("-lm")
                ub_b = self.runner.run(tuple(ub_argv), workdir=wd, timeout_s=20.0, mem_limit_mb=2048, pin_core=True)
                if ub_b.returncode == 0 and (wd / "test_ubsan").is_file():
                    ub_r = self.runner.run(
                        ("./test_ubsan",),
                        workdir=wd,
                        timeout_s=spec.time_limit_s,
                        mem_limit_mb=1024,
                        pin_core=True,
                        writable_workdir=False,
                    )
                    ub_err = ub_r.stderr.decode("utf-8", errors="replace").strip()
                    if ub_r.timed_out or ub_r.returncode != 0 or "runtime error:" in ub_err:
                        return GradeOutcome(
                            task.task_id,
                            False,
                            0.0,
                            {"language": lang, "sanitizer": "ubsan"},
                            f"sanitizer_ub: {ub_err[:350]}",
                        )

        ref_loc = max(1, count_logical_loc(bundle.reference_code, lang))
        read_stats = measure_code_readability(
            source_code,
            lang,
            build_warnings=build_warnings,
            ref_logical_loc=ref_loc,
            library_mode=True,
        )
        doc_q = 0.5 * float(read_stats["doc_coverage"]) + 0.5 * float(read_stats["structured_doc_coverage"])
        base_exact = max(0.50, 1.0 - self.readability_weight - self.loc_weight - self.doc_weight)
        reward = round(
            base_exact
            + self.readability_weight * float(read_stats["readability_score"])
            + self.loc_weight * float(read_stats["loc_score"])
            + self.doc_weight * doc_q,
            6,
        )
        return GradeOutcome(
            task_id=task.task_id,
            passed=True,
            reward=reward,
            metrics={
                **read_stats,
                "language": lang,
                "interface_task_id": spec.task_id,
                "split": spec.split,
                "exec_wall_s": round(exec_res.wall_s, 5),
            },
            diagnostics="ok",
        )


__all__ = [
    "INTERFACE_CATALOG",
    "InterfaceBenchEnv",
    "InterfaceTaskSpec",
    "LangInterfaceBundle",
    "load_full_interface_catalog",
]

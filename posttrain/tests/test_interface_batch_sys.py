"""End-to-end strict bwrap tests for all 15 systems batch interface cells (3 modules x 5 langs)."""

from __future__ import annotations

import pathlib
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from posttrain.rlvr.algos_multilang import SUPPORTED_LANGUAGES
from posttrain.rlvr.interface_batch_sys import BATCH_SYS_TASKS, register_batch_sys_tasks
from posttrain.rlvr.interface_tasks import INTERFACE_CATALOG, InterfaceBenchEnv

BATCH_SYS_IDS = ("bloom_filter", "varint_codec", "rate_limiter_token")


@pytest.mark.parametrize("task_id", BATCH_SYS_IDS)
@pytest.mark.parametrize("language", SUPPORTED_LANGUAGES)
def test_batch_sys_reference_passes_strict_bwrap_all5(task_id: str, language: str) -> None:
    register_batch_sys_tasks()
    assert task_id in BATCH_SYS_TASKS and task_id in INTERFACE_CATALOG
    spec = BATCH_SYS_TASKS[task_id]
    assert spec.split == "train"
    bundle = spec.bundles[language]

    env = InterfaceBenchEnv()
    task = env.make_task(task_id, language, seed=20261128)
    assert len(spec.ticket) < 350, f"Ticket too long ({len(spec.ticket)} >= 350)"
    assert len(task.prompt) < 1600, f"Prompt too long ({len(task.prompt)} >= 1600)"

    res = env.grade(task, bundle.reference_code)
    assert res.passed, f"{task_id}/{language} failed: {res.diagnostics} | {res.metrics}"
    assert res.metrics["build_warnings"] == 0, f"Reference had build warnings: {res.metrics}"
    assert res.metrics["static_warnings"] == 0, f"Reference had static warnings: {res.metrics}"
    assert res.metrics["max_nesting_depth"] <= 4, f"Reference nesting too deep: {res.metrics}"
    assert res.reward >= 0.85, res


def test_batch_sys_harnesses_catch_key_defects() -> None:
    register_batch_sys_tasks()
    env = InterfaceBenchEnv()

    # 1. Signed-shift UB on INT64_MIN in C varint_codec must fail UBSan.
    t_vi = env.make_task("varint_codec", "c")
    ub_c = (
        '#include "varint.h"\n'
        "size_t encode_u64(uint64_t v, uint8_t *o, size_t c) {\n"
        "    if (!o || !c) return 0;\n"
        "    size_t n = 0;\n"
        "    while (v >= 0x80ULL) { if (n >= c) return 0; o[n++] = (uint8_t)((v & 0x7FULL) | 0x80ULL); v >>= 7; }\n"
        "    if (n >= c) return 0; o[n++] = (uint8_t)v; return n;\n"
        "}\n"
        "size_t decode_u64(const uint8_t *b, size_t l, uint64_t *ov) {\n"
        "    if (!b || !l || !ov) return 0;\n"
        "    uint64_t a = 0; unsigned s = 0;\n"
        "    for (size_t i = 0; i < l; i++) {\n"
        "        uint8_t x = b[i];\n"
        "        if (s == 63u) { if (x > 1u) return 0; a |= (uint64_t)x << 63; *ov = a; return i + 1; }\n"
        "        a |= (uint64_t)(x & 0x7Fu) << s; if (!(x & 0x80u)) { *ov = a; return i + 1; } s += 7u;\n"
        "    }\n"
        "    return 0;\n"
        "}\n"
        "size_t encode_i64(int64_t v, uint8_t *o, size_t c) {\n"
        "    uint64_t zz = (uint64_t)((v << 1) ^ (v >> 63));\n"
        "    return encode_u64(zz, o, c);\n"
        "}\n"
        "size_t decode_i64(const uint8_t *b, size_t l, int64_t *ov) {\n"
        "    uint64_t zz = 0; size_t u = decode_u64(b, l, &zz);\n"
        "    if (!u) return 0; *ov = (int64_t)((zz >> 1) ^ (0ULL - (zz & 1ULL))); return u;\n"
        "}\n"
    )
    r_ub = env.grade(t_vi, ub_c)
    assert not r_ub.passed and r_ub.reward == 0.0 and "sanitizer_ub" in r_ub.diagnostics

    # 2. Naive float64 accumulation in Python rate_limiter_token fails exact milli-token test.
    t_rl = env.make_task("rate_limiter_token", "python")
    float_py = (
        "class RateLimiter:\n"
        "    def __init__(self, cap_tokens: int, rate_per_sec: int) -> None:\n"
        "        if cap_tokens <= 0 or rate_per_sec <= 0: raise ValueError('bad')\n"
        "        self.cap = float(cap_tokens)\n"
        "        self.rate = float(rate_per_sec)\n"
        "        self.b = {}\n"
        "    def allow(self, key: int, now_ms: int, cost: int) -> bool:\n"
        "        st = self.b.get(key)\n"
        "        if st is None: st = [self.cap, now_ms]; self.b[key] = st\n"
        "        elif now_ms > st[1]:\n"
        "            st[0] = min(self.cap, st[0] + (now_ms - st[1]) * self.rate / 1000.0)\n"
        "            st[1] = now_ms\n"
        "        if st[0] < cost: return False\n"
        "        st[0] -= cost\n"
        "        return True\n"
    )
    r_flt = env.grade(t_rl, float_py)
    assert not r_flt.passed and r_flt.reward == 0.0

    # 3. 32-bit key truncation in Python bloom_filter fails the 64-bit FP test.
    t_bf = env.make_task("bloom_filter", "python")
    trunc_bf = BATCH_SYS_TASKS["bloom_filter"].bundles["python"].reference_code.replace(
        "u = key & _MASK64", "u = key & 0xFFFFFFFF"
    )
    r_bf = env.grade(t_bf, trunc_bf)
    assert not r_bf.passed and r_bf.reward == 0.0

    # 4. Exact HashSet<u64> cheat in Rust bloom_filter must fail the 8-bit saturation test.
    t_bf_rs = env.make_task("bloom_filter", "rust")
    hashset_rs = (
        "use std::collections::HashSet;\n"
        "pub struct BloomFilter { set: HashSet<u64> }\n"
        "impl BloomFilter {\n"
        "    pub fn new(nbits: usize, k_hashes: usize) -> Option<Self> {\n"
        "        if nbits == 0 || k_hashes == 0 { return None; }\n"
        "        Some(Self { set: HashSet::new() })\n"
        "    }\n"
        "    pub fn add(&mut self, key: u64) { self.set.insert(key); }\n"
        "    pub fn might_contain(&self, key: u64) -> bool { self.set.contains(&key) }\n"
        "    pub fn clear(&mut self) { self.set.clear(); }\n"
        "}\n"
    )
    r_cheat = env.grade(t_bf_rs, hashset_rs)
    assert not r_cheat.passed and r_cheat.reward == 0.0, f"HashSet cheat should fail: {r_cheat}"

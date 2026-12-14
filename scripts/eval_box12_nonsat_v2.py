#!/usr/bin/env python3
"""Clean, audit-hardened Box-12 non-saturated capability & BiasBench evaluator (v2).

Replaces ad-hoc notebooks with a single reproducible CLI supporting:
- `--save-only` on GPU (Stage 5d `ContinuousBatchEngine` with full explicit TQ page pool,
  supporting both greedy `temp=0.0` and genuine sampled `temp>0, top_p` without ever routing
  sampled runs through greedy DSpark).
- `--grade-only` on a verified sandbox host (`rsie_kernels --controls`, `bwrap`), preserving
  `infra_error` flags and refusing aggregate headline scores if any infra error remains.
- Mandatory run fingerprinting (checkpoint SHA, runtime path, effort, temp, top_p, seed,
  kv_mode, max_new, prompt-ID digest) so incompatible caches can never silently mix.
- Shared strict native final-message parser (matching `eval_open_slci.py`) and shared strict
  AIME integer parser (imported from `eval_external_api_refs.py`).
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import struct
import subprocess
import sys
import threading
import time
import zlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any


class _GpuPowerMonitor:
    """Lightweight 1s GPU power/utilization/VRAM/hardware-energy sampler (NVML first, nvidia-smi fallback)."""

    def __init__(self, interval_s: float = 1.0, gpu_index: int = 0) -> None:
        self.interval_s = interval_s
        self.gpu_index = gpu_index
        self.samples: list[tuple[float, float, float, float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._t0 = 0.0
        self._nvml: Any = None
        self._nvml_handle: Any = None
        self._hw_energy_start_mj: int | None = None
        self._hw_energy_end_mj: int | None = None
        self._backend = "none"

    def _init_nvml(self) -> bool:
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
            self._nvml = pynvml
            self._nvml_handle = handle
            self._backend = "nvml"
            try:
                self._hw_energy_start_mj = int(pynvml.nvmlDeviceGetTotalEnergyConsumption(handle))
            except Exception:
                self._hw_energy_start_mj = None
            return True
        except Exception:
            self._nvml = None
            self._nvml_handle = None
            return False

    def _sample_once(self) -> tuple[float, float, float] | None:
        if self._nvml is not None and self._nvml_handle is not None:
            try:
                p_w = float(self._nvml.nvmlDeviceGetPowerUsage(self._nvml_handle)) / 1000.0
                mem = self._nvml.nvmlDeviceGetMemoryInfo(self._nvml_handle)
                mem_mib = float(mem.used) / float(1024 * 1024)
                util = float(self._nvml.nvmlDeviceGetUtilizationRates(self._nvml_handle).gpu)
                return p_w, mem_mib, util
            except Exception:
                pass
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    f"--id={self.gpu_index}",
                    "--query-gpu=power.draw,memory.used,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5,
            ).strip().splitlines()[0]
            p, m, u = [float(x.strip()) for x in out.split(",")[:3]]
            if self._backend == "none":
                self._backend = "nvidia-smi"
            return p, m, u
        except Exception:
            return None

    def __enter__(self) -> "_GpuPowerMonitor":
        self._t0 = time.perf_counter()
        self._init_nvml()

        def _loop() -> None:
            while not self._stop.is_set():
                s = self._sample_once()
                if s is not None:
                    self.samples.append((time.perf_counter(), s[0], s[1], s[2]))
                self._stop.wait(self.interval_s)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        if self._nvml is not None and self._nvml_handle is not None:
            try:
                if self._hw_energy_start_mj is not None:
                    self._hw_energy_end_mj = int(self._nvml.nvmlDeviceGetTotalEnergyConsumption(self._nvml_handle))
            except Exception:
                self._hw_energy_end_mj = None
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass

    def summary(self, *, suite: str, tokens: int, wall_s: float) -> dict[str, Any]:
        mean_w = sum(x[1] for x in self.samples) / max(1, len(self.samples)) if self.samples else 0.0
        peak_vram = max((x[2] for x in self.samples), default=0.0)
        mean_util = sum(x[3] for x in self.samples) / max(1, len(self.samples)) if self.samples else 0.0
        hw_energy_j: float | None = None
        if (
            self._hw_energy_start_mj is not None
            and self._hw_energy_end_mj is not None
            and self._hw_energy_end_mj >= self._hw_energy_start_mj
        ):
            hw_energy_j = (self._hw_energy_end_mj - self._hw_energy_start_mj) / 1000.0
        energy_j = hw_energy_j if (hw_energy_j is not None and hw_energy_j > 0.0) else (mean_w * wall_s)
        energy_wh = energy_j / 3600.0
        return {
            "suite": suite,
            "telemetry_backend": self._backend,
            "wall_s": round(wall_s, 2),
            "tokens": int(tokens),
            "agg_tok_per_s": round(tokens / max(0.01, wall_s), 2),
            "mean_power_w": round(energy_j / max(0.01, wall_s), 2) if (hw_energy_j is not None and hw_energy_j > 0.0) else round(mean_w, 2),
            "mean_gpu_util_pct": round(mean_util, 1),
            "peak_vram_mib": round(peak_vram, 1),
            "energy_j": round(energy_j, 1),
            "energy_wh": round(energy_wh, 4),
            "hw_energy_counter_used": bool(hw_energy_j is not None and hw_energy_j > 0.0),
            "n_power_samples": len(self.samples),
        }

EOS_TOKEN_ID = 200006
DEFAULT_EFFORT = 0.6
# 0 means full native model context (`model_max_length`, 1,048,576 for Inkling-2-Mini), clamped only by physical VRAM.
DEFAULT_MAX_CONTEXT = 0
# 0 means uncapped (generate until EOS bounded only by --max-context).
DEFAULT_MAX_NEW = 0
DEFAULT_KV_MODE = "tq"
DEFAULT_WEIGHT_MODE = "packed_mma"
DEFAULT_SLIDING_KV_MODE = "bf16"
DEFAULT_BATCH_SIZE = 32
DEFAULT_SEED = 42

HALO_ROOT = Path(__file__).resolve().parents[1]
POSTTRAIN_DIR = HALO_ROOT / "posttrain"
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(HALO_ROOT), str(POSTTRAIN_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


_CONTROL_TAG_MARKERS = ("<|message_", "<|content_", "<|end_message|>", "<|endoftext|>", "<|begin_of_text|>")


def parse_native_completion(raw: str, finished_eos: bool) -> dict[str, str]:
    """Strict native Inkling channel parser matching eval_open_slci.py.

    Uses the exact Inkling special token `<|content_thinking|>` (verified from tokenizer_config.json)
    and rejects embedded control tags inside the final text channel as `malformed_final`.
    """
    think_tag = "<|message_model|><|content_thinking|>"
    text_tag = "<|message_model|><|content_text|>"
    end_msg = "<|end_message|>"
    end_samp = "<|content_model_end_sampling|>"

    reasoning_parts: list[str] = []
    pos = 0
    while True:
        ti = raw.find(think_tag, pos)
        if ti < 0:
            break
        start = ti + len(think_tag)
        ei = raw.find(end_msg, start)
        if ei < 0:
            reasoning_parts.append(raw[start:])
            break
        reasoning_parts.append(raw[start:ei])
        pos = ei + len(end_msg)
    reasoning_text = "\n".join(reasoning_parts).strip()

    if not finished_eos:
        idx = raw.rfind(text_tag)
        if idx >= 0:
            partial = raw[idx + len(text_tag) :].split(end_msg, 1)[0]
            return {
                "status": "length_with_final" if partial.strip() else "empty_final",
                "final_text": "",
                "partial_final_text": partial,
                "reasoning_text": reasoning_text,
            }
        return {
            "status": "length_thinking_only",
            "final_text": "",
            "partial_final_text": "",
            "reasoning_text": reasoning_text,
        }

    body, stop, tail = raw.partition(end_samp)
    if not stop or tail or not body.endswith(end_msg):
        return {
            "status": "malformed_final",
            "final_text": "",
            "partial_final_text": "",
            "reasoning_text": reasoning_text,
        }
    final_block = body.removesuffix(end_msg).rsplit(end_msg, 1)[-1]
    if not final_block.startswith(text_tag):
        return {
            "status": "malformed_final",
            "final_text": "",
            "partial_final_text": "",
            "reasoning_text": reasoning_text,
        }
    text = final_block[len(text_tag) :]
    if any(m in text for m in _CONTROL_TAG_MARKERS):
        return {
            "status": "malformed_final",
            "final_text": "",
            "partial_final_text": "",
            "reasoning_text": reasoning_text,
        }
    if not text.strip():
        return {
            "status": "empty_final",
            "final_text": "",
            "partial_final_text": "",
            "reasoning_text": reasoning_text,
        }
    return {
        "status": "ok_eos",
        "final_text": text,
        "partial_final_text": text,
        "reasoning_text": reasoning_text,
    }


# Exact periodic loop detector constants (match NativeBox12Engine).
EXACT_LOOP_MIN_TOKENS = 4096
EXACT_LOOP_MAX_PERIOD = 512
EXACT_LOOP_MIN_SPAN = 2048
EXACT_LOOP_MIN_REPEATS = 8

# Surgical drifting-loop thresholds empirically calibrated against a full prefix sweep
# of 56 real genuine EOS reasoning traces (16K-81K tokens, including AIME, Redstone,
# and IIT transition matrices):
#   genuine worst-case envelope: min_u12_4k=0.504, min_u8_8k=0.338, min_u8_16k=0.344,
#   min_zr1_16k=0.1438, max_pos_persist_4x4k=0.580 (at adj=0.209), max_pos_adj_4x4k=0.505 (at zr1=0.156).
DRIFT_LOOP_SHORT_MIN_TOKENS = 12288
DRIFT_LOOP_LONG_MIN_TOKENS = 16384
DRIFT_U12_4K_MAX = 0.30
DRIFT_U12_8K_MAX = 0.42
DRIFT_U8_8K_MAX = 0.28
DRIFT_U8_16K_MAX = 0.30
DRIFT_ZRATIO_16K_MAX = 0.105
DRIFT_ZRATIO_EXTREME_MAX = 0.085
DRIFT_OV8_4X4K_MIN = 0.62
DRIFT_OV8_ADJ_MIN = 0.58
DRIFT_OV8_U8_16K_MAX = 0.55
DRIFT_BLOCK_PERIOD_MIN = 513
DRIFT_BLOCK_PERIOD_MAX = 4096
DRIFT_BLOCK_JITTER = 24
DRIFT_BLOCK_MATCH_FRAC = 0.65
DRIFT_BLOCK_U8_16K_MAX = 0.50


def _tail_ngram_uniqueness(ids: list[int], window: int, k: int) -> float:
    if len(ids) < window or window < k:
        return 1.0
    tail = ids[-window:]
    m = len(tail) - k + 1
    return len({tuple(tail[i : i + k]) for i in range(m)}) / float(m)


def _tail_zlib_ratio(ids: list[int], window: int) -> float:
    """Fast LZ77 compressibility ratio of the trailing `window` uint32 token IDs."""
    if len(ids) < window or window <= 0:
        return 1.0
    tail = ids[-window:]
    raw = struct.pack(f"<{len(tail)}I", *[x & 0xFFFFFFFF for x in tail])
    return len(zlib.compress(raw, 1)) / float(len(raw))


def _four_window_8gram_recurrence(ids: list[int], block_len: int = 4096) -> tuple[float, float]:
    """Measure position-weighted 8-gram recycling across 4 consecutive non-overlapping blocks.

    Position-weighting ensures a repeating template with an incrementing counter (which creates
    many distinct counter-touching 8-grams) cannot dilute the repeating template coverage.
    Returns `(persistent_frac, min_adjacent_frac)`:
      - `persistent_frac`: fraction of 8-gram positions in the newest block B3 that appeared
        in at least 2 of the 3 preceding blocks (B0, B1, B2), proving >= 3 cycles over 16K tokens.
      - `min_adjacent_frac`: minimum position-weighted directed overlap across (B3->B2), (B2->B1), (B1->B0).
    """
    if len(ids) < 4 * block_len:
        return 0.0, 0.0
    n = len(ids)
    segs = [ids[n - (4 - j) * block_len : n - (3 - j) * block_len] for j in range(4)]
    lists = [[tuple(seg[i : i + 8]) for i in range(len(seg) - 7)] for seg in segs]
    if any(not lst for lst in lists):
        return 0.0, 0.0
    sets = [set(lst) for lst in lists]
    b0, b1, b2, _b3 = sets
    hits = sum(1 for g in lists[3] if ((g in b0) + (g in b1) + (g in b2)) >= 2)
    persistent = hits / float(len(lists[3]))
    adj = min(
        sum(1 for g in lists[3] if g in b2) / float(len(lists[3])),
        sum(1 for g in lists[2] if g in b1) / float(len(lists[2])),
        sum(1 for g in lists[1] if g in b0) / float(len(lists[1])),
    )
    return persistent, adj


def _detect_long_period_block_cycle(ids: list[int]) -> tuple[int, float]:
    """Detect drifting long-period paragraph/block cycles (period 513..4096) over trailing 16K tokens.

    Probes 32 evenly spaced 8-grams in the newest 2,048 tokens, locates prior occurrences in the
    trailing 16,384 tokens, and checks whether one dominant period `p` (+/- jitter) repeats across
    at least 3 consecutive periods.
    """
    if len(ids) < DRIFT_LOOP_LONG_MIN_TOKENS:
        return 0, 0.0
    tail = ids[-DRIFT_LOOP_LONG_MIN_TOKENS:]
    m = len(tail)
    probe_span = 2048
    n_probes = 32
    stride = max(1, (probe_span - 8) // n_probes)
    probe_positions = [m - probe_span + i * stride for i in range(n_probes)]
    probe_grams = {tuple(tail[pos : pos + 8]): pos for pos in probe_positions}

    # Index positions of ONLY the 32 probe 8-grams across the 16K tail (single O(16K) scan).
    occ: dict[tuple[int, ...], list[int]] = defaultdict(list)
    for idx in range(0, m - 7):
        g = tuple(tail[idx : idx + 8])
        if g in probe_grams:
            occ[g].append(idx)

    # Vote for candidate periods in [513, 4096] using jitter bins.
    bin_w = DRIFT_BLOCK_JITTER
    votes: dict[int, int] = defaultdict(int)
    for g, p_end in probe_grams.items():
        positions = occ.get(g)
        if not positions or len(positions) < 3:
            continue
        seen_bins: set[int] = set()
        for prev_pos in positions:
            d = p_end - prev_pos
            if DRIFT_BLOCK_PERIOD_MIN <= d <= DRIFT_BLOCK_PERIOD_MAX:
                b = d // bin_w
                if b not in seen_bins:
                    seen_bins.add(b)
                    votes[b] += 1
                    votes[b - 1] += 1
                    votes[b + 1] += 1
    if not votes:
        return 0, 0.0
    best_bin, best_cnt = max(votes.items(), key=lambda kv: kv[1])
    if best_cnt < int(n_probes * DRIFT_BLOCK_MATCH_FRAC):
        return 0, 0.0

    cand_p = max(DRIFT_BLOCK_PERIOD_MIN, best_bin * bin_w + bin_w // 2)
    # Verify >= 3 consecutive periods (p and ~2*p back) hold for >= DRIFT_BLOCK_MATCH_FRAC of probes.
    confirmed = 0
    periods: list[int] = []
    tol = DRIFT_BLOCK_JITTER * 2
    for g, p_end in probe_grams.items():
        positions = occ.get(g) or []
        d1 = [p_end - pos for pos in positions if abs((p_end - pos) - cand_p) <= tol]
        d2 = [p_end - pos for pos in positions if abs((p_end - pos) - 2 * cand_p) <= tol * 2]
        if d1 and d2:
            confirmed += 1
            periods.append(min(d1, key=lambda x: abs(x - cand_p)))
    frac = confirmed / float(n_probes)
    if frac >= DRIFT_BLOCK_MATCH_FRAC and periods:
        periods.sort()
        return periods[len(periods) // 2], round(frac, 4)
    return 0, round(frac, 4)


def has_exact_repetition_loop(
    ids: list[int],
    *,
    min_tokens: int = EXACT_LOOP_MIN_TOKENS,
    max_period: int = EXACT_LOOP_MAX_PERIOD,
    min_span: int = EXACT_LOOP_MIN_SPAN,
    min_repeats: int = EXACT_LOOP_MIN_REPEATS,
) -> int:
    """Return period `p` (> 0) if tail of `ids` is an exact periodic loop, else 0."""
    n = len(ids)
    if n < min_tokens:
        return 0
    max_p = min(max_period, n // min_repeats)
    last0 = ids[-1]
    last1 = ids[-2]
    for p in range(1, max_p + 1):
        if ids[-1 - p] != last0 or ids[-2 - p] != last1:
            continue
        span = max(min_span, p * min_repeats)
        if n < span + p:
            continue
        tail_start = n - span
        if ids[tail_start:n] == ids[tail_start - p : n - p]:
            return p
    return 0


def detect_drifting_loop(ids: list[int]) -> dict[str, Any] | None:
    """Surgical drifting-loop detector that catches non-exact/large-period loops without capping genuine reasoning.

    Returns a diagnostic dict iff the trailing sequence is unmistakably trapped in a repetitive loop;
    returns `None` for genuine long reasoning (verified 0 false positives across all intermediate
    prefixes of 56 real 16K-81K EOS traces).
    """
    n = len(ids)
    if n < DRIFT_LOOP_SHORT_MIN_TOKENS:
        return None

    u12_4k = _tail_ngram_uniqueness(ids, 4096, 12)
    if u12_4k < DRIFT_U12_4K_MAX:
        u12_8k = _tail_ngram_uniqueness(ids, 8192, 12)
        if u12_8k < DRIFT_U12_8K_MAX:
            return {
                "reason": "u12_collapse",
                "u12_4k": round(u12_4k, 4),
                "u12_8k": round(u12_8k, 4),
            }

    if n < DRIFT_LOOP_LONG_MIN_TOKENS:
        return None

    u8_8k = _tail_ngram_uniqueness(ids, 8192, 8)
    u8_16k = _tail_ngram_uniqueness(ids, 16384, 8)
    zr_16k = _tail_zlib_ratio(ids, 16384)

    # Signal B: sustained 8-gram + LZ77 compression collapse over 16K (counter/edit drifting loops).
    if u8_8k < DRIFT_U8_8K_MAX and u8_16k < DRIFT_U8_16K_MAX and zr_16k < DRIFT_ZRATIO_16K_MAX:
        return {
            "reason": "u8_zlib_collapse",
            "u8_8k": round(u8_8k, 4),
            "u8_16k": round(u8_16k, 4),
            "zr_16k": round(zr_16k, 4),
        }

    # Signal C: position-weighted 8-gram recycling across 4 consecutive 4K blocks (drifting paragraph & counter loops).
    ov_persist, ov_adj = _four_window_8gram_recurrence(ids, block_len=4096)
    if (
        (ov_persist >= DRIFT_OV8_4X4K_MIN and ov_adj >= DRIFT_OV8_ADJ_MIN and u8_16k < DRIFT_OV8_U8_16K_MAX)
        or (zr_16k < DRIFT_ZRATIO_EXTREME_MAX and ov_persist >= 0.40 and ov_adj >= 0.40)
    ):
        return {
            "reason": "block_4x4k_recurrence",
            "ov8_4x4k": round(ov_persist, 4),
            "ov8_adj": round(ov_adj, 4),
            "u8_16k": round(u8_16k, 4),
            "zr_16k": round(zr_16k, 4),
        }

    # Signal D: large-period drifting paragraph/block cycle (period 513..4096 repeating >= 3x).
    if u8_16k < DRIFT_BLOCK_U8_16K_MAX or zr_16k < 0.12:
        b_period, b_frac = _detect_long_period_block_cycle(ids)
        if b_period > 0:
            return {
                "reason": "long_period_block_cycle",
                "block_period": b_period,
                "block_match_frac": b_frac,
                "u8_16k": round(u8_16k, 4),
                "zr_16k": round(zr_16k, 4),
            }

    return None


def detect_loop_stats(token_ids: list[int]) -> dict[str, Any]:
    """Detect exact trailing periodic loops (periods 1..512), drifting loops, and 12-gram uniqueness."""
    n = len(token_ids)
    if n < 24:
        return {"exact_period": 0, "uniq12": 1.0, "loop_flag": False}
    tail = token_ids[-min(n, 2048) :]
    exact_period = 0
    for p in range(1, min(512, len(tail) // 3) + 1):
        if tail[-p:] == tail[-2 * p : -p] == tail[-3 * p : -2 * p]:
            exact_period = p
            break
    grams = [tuple(token_ids[i : i + 12]) for i in range(0, n - 11)]
    uniq12 = len(set(grams)) / max(1, len(grams))
    drift = detect_drifting_loop(token_ids)
    out: dict[str, Any] = {
        "exact_period": exact_period,
        "uniq12": round(uniq12, 4),
        "loop_flag": bool(exact_period > 0 or uniq12 < 0.65 or drift is not None),
    }
    if drift is not None:
        out["drift_loop"] = drift
    return out


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _dir_content_digest(root: Path, globs: tuple[str, ...]) -> str:
    h = hashlib.sha256()
    paths = sorted({p for g in globs for p in root.glob(g) if p.is_file()})
    if not paths:
        raise RuntimeError(f"Cannot compute content digest for {root}: no files matching {globs}")
    for p in paths:
        rel = p.relative_to(root).as_posix()
        h.update(f"{rel}\n".encode("utf-8"))
        h.update(_sha256_file(p).encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


def _checkpoint_digest(ckpt_dir: Path) -> str:
    sums = ckpt_dir / "SHA256SUMS"
    if sums.is_file():
        return f"sha256sums:{_sha256_file(sums)}"
    # Fallback without SHA256SUMS: hash checkpoint_meta.json + sorted file names/sizes/head+tail bytes.
    h = hashlib.sha256()
    files = sorted(p for p in ckpt_dir.rglob("*") if p.is_file())
    if not files:
        raise RuntimeError(f"Empty checkpoint directory: {ckpt_dir}")
    for p in files:
        rel = p.relative_to(ckpt_dir).as_posix()
        st = p.stat()
        h.update(f"{rel}:{st.st_size}\n".encode("utf-8"))
        with p.open("rb") as fh:
            h.update(fh.read(4096))
            if st.st_size > 4096:
                fh.seek(max(0, st.st_size - 4096))
                h.update(fh.read(4096))
    return f"manifest:{h.hexdigest()}"


def _prompts_content_sha(items: list[dict[str, Any]]) -> str:
    return hashlib.sha256(
        json.dumps([[it["id"], it["prompt"]] for it in items], ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def build_prompt_ids(tok: Any, prompt: str, effort: float) -> list[int]:
    """Render official chat template strictly with explicit `reasoning_effort` (no silent fallback)."""
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort=float(effort),
    )
    expected_tag = f"Thinking effort level: {effort}"
    if expected_tag not in rendered and f"{effort:g}" not in rendered:
        raise RuntimeError(f"Chat template did not render reasoning_effort={effort!r}: head={rendered[:300]!r}")
    return tok.encode(rendered, add_special_tokens=False)


def parse_seeds(seeds_csv: str | None, fallback_seed: int) -> tuple[list[int], bool]:
    """Parse optional `--seeds 20261213,20261214,20261215` CSV.

    Returns `(seeds_list, use_seed_suffix)`:
    - When `seeds_csv` is non-empty, returns the distinct ordered seed ints and `use_seed_suffix=True`
      (writing `<suite>_seed<S>.jsonl` + `<suite>_seed<S>.fingerprint.json`).
    - When `seeds_csv` is empty/None, returns `[int(fallback_seed)]` and `use_seed_suffix=False`
      (preserving legacy `<suite>.jsonl` + `<suite>.fingerprint.json` paths).
    """
    if seeds_csv is not None and str(seeds_csv).strip():
        out: list[int] = []
        seen: set[int] = set()
        for tok in str(seeds_csv).split(","):
            tok = tok.strip()
            if not tok:
                continue
            val = int(tok)
            if val not in seen:
                seen.add(val)
                out.append(val)
        if not out:
            raise ValueError(f"--seeds parsed to empty list: {seeds_csv!r}")
        return out, True
    return [int(fallback_seed)], False


def seed_artifact_paths(out_dir: Path, suite: str, seed: int, use_seed_suffix: bool) -> tuple[Path, Path, Path]:
    """Return `(jsonl_path, fingerprint_path, energy_path)` for one suite/seed."""
    stem = f"{suite}_seed{seed}" if use_seed_suffix else suite
    return (
        out_dir / f"{stem}.jsonl",
        out_dir / f"{stem}.fingerprint.json",
        out_dir / f"{stem}_energy.json",
    )


def _fp_config_only(fp: dict[str, Any]) -> dict[str, Any]:
    """Strip mutable runtime telemetry before checking fingerprint equality on resume."""
    return {k: v for k, v in fp.items() if k != "telemetry"}


def split_multiseed_telemetry(
    tel_total: dict[str, Any],
    seeds: list[int],
    tokens_by_seed: dict[int, int],
    eos_by_seed: dict[int, int],
    n_by_seed: dict[int, int],
    prefix_hits_by_seed: dict[int, int] | None = None,
) -> dict[int, dict[str, Any]]:
    """Split live NVML batch energy/wall proportionally by output tokens across seeds while preserving shared GPU peaks."""
    tot_tok = sum(int(tokens_by_seed.get(s, 0)) for s in seeds)
    wall_s = float(tel_total.get("wall_s") or 0.0)
    energy_j = float(tel_total.get("energy_j") or 0.0)
    energy_wh = float(tel_total.get("energy_wh") or 0.0)
    per_seed: dict[int, dict[str, Any]] = {}
    for s in seeds:
        stoks = int(tokens_by_seed.get(s, 0))
        frac = (stoks / float(tot_tok)) if tot_tok > 0 else (1.0 / max(1, len(seeds)))
        s_ej = round(energy_j * frac, 2)
        s_ewh = round(energy_wh * frac, 5)
        s_wall = round(wall_s * frac, 2)
        per_seed[s] = {
            **tel_total,
            "seed": int(s),
            "batch_seeds": list(seeds),
            "energy_allocation": "proportional_by_output_tokens" if len(seeds) > 1 else "direct",
            "token_share": round(frac, 5),
            "tokens": stoks,
            "eos": int(eos_by_seed.get(s, 0)),
            "completed_requests": int(n_by_seed.get(s, 0)),
            "shared_batch_wall_s": round(wall_s, 2),
            "allocated_wall_s": s_wall,
            "wall_s": s_wall if len(seeds) > 1 else round(wall_s, 2),
            "shared_batch_energy_j": round(energy_j, 2),
            "shared_batch_energy_wh": round(energy_wh, 5),
            "energy_j": s_ej,
            "energy_wh": s_ewh,
            "j_per_tok": round(s_ej / max(1, stoks), 5) if stoks > 0 else None,
            "prefix_hit_tokens": int((prefix_hits_by_seed or {}).get(s, 0)),
        }
    return per_seed


def _install_cb_drift_loop_guard(cb_runner: Any, batch_result_cls: Any) -> None:
    """Attach a non-invasive live surgical drifting-loop hook to `cb_runner._consume`.

    Never mutates the Stage 7 RL tarball on disk; intercepts only after `_consume` decides the
    request is still running, checking every 512 tokens past `DRIFT_LOOP_SHORT_MIN_TOKENS`.
    """
    orig_consume = cb_runner._consume

    def _guarded_consume(slot: Any, token: int, logprob: float | None = None) -> Any:
        res = orig_consume(slot, token, logprob)
        if res is not None:
            return res
        out_ids = slot.output_ids
        n = len(out_ids)
        if n >= DRIFT_LOOP_SHORT_MIN_TOKENS and (n & 511) == 0:
            drift = detect_drifting_loop(out_ids)
            if drift is not None:
                now = time.perf_counter()
                wall = max(now - slot.start_time, 1e-9)
                rate = (n - 1) / max(now - slot.decode_start_time, 1e-9) if n > 1 else n / wall
                print(
                    f"[v2-cb-drift-abort] req={slot.job.req.request_id} step={n} "
                    f"drift={drift} wall={wall:.1f}s",
                    flush=True,
                )
                return batch_result_cls(
                    slot.job.req.request_id,
                    out_ids,
                    "rep_loop",
                    slot.prefix_hit_tokens,
                    n,
                    wall,
                    rate,
                    logprobs=list(slot.logprobs) if slot.job.return_logprobs else [],
                )
        return None

    cb_runner._consume = _guarded_consume


def load_suites_from_bundle(bundle_path: Path, suites: list[str], limit: int = 0) -> dict[str, list[dict[str, Any]]]:
    data = json.loads(bundle_path.read_text(encoding="utf-8"))
    out: dict[str, list[dict[str, Any]]] = {}
    for s in suites:
        if s not in data:
            raise KeyError(f"Suite {s!r} not in bundle {bundle_path} (keys={list(data.keys())})")
        items = list(data[s])
        if limit > 0:
            items = items[:limit]
        out[s] = items
    return out


def run_generation(args: argparse.Namespace, suites_data: dict[str, list[dict[str, Any]]]) -> None:
    import torch
    from transformers import AutoTokenizer

    if args.sglang_root:
        sr = str(Path(args.sglang_root).resolve())
        if sr not in sys.path:
            sys.path.insert(0, sr)

    from sglang_trellis.continuous_batch import BatchRequest, BatchResult, ContinuousBatchEngine
    from sglang_trellis.dspark import DSparkDrafter
    from sglang_trellis.kv_cache import Box12KVCache, SharedTQPagePool
    from sglang_trellis.native_backend import NativeBox12Engine, load_box12_wave32_checkpoint
    from sglang_trellis.radix_cache import RadixPrefixCache

    seeds, use_seed_suffix = parse_seeds(getattr(args, "seeds", None), int(args.seed))

    if args.dspark_k > 0 and args.temperature > 0.0:
        raise ValueError("Refusing to route temperature > 0 through greedy-only DSparkDrafter; set --dspark-k 0 for sampled runs.")
    if args.dspark_k > 0 and len(seeds) > 1:
        raise ValueError("Refusing multi-seed greedy DSpark run; set --dspark-k 0 for batched multi-seed sampling.")
    if args.dspark_k == 0 and args.kv_mode != "tq":
        raise ValueError("ContinuousBatchEngine requires --kv-mode tq; pass --dspark-k > 0 (greedy) for bf16 KV.")

    base_dir = Path(args.base_dir).resolve()
    ckpt_dir = Path(args.ckpt_dir).resolve()
    ckpt_sha = _checkpoint_digest(ckpt_dir)
    tokenizer_sha = _dir_content_digest(base_dir, ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"))
    runtime_root = Path(args.sglang_root).resolve() if args.sglang_root else Path(NativeBox12Engine.__file__).resolve().parents[1] if hasattr(NativeBox12Engine, "__file__") else Path(sys.modules["sglang_trellis"].__file__).resolve().parents[1]
    runtime_sha = _dir_content_digest(runtime_root, ("sglang_trellis/*.py", "csrc/*.cu", "csrc/*.cuh"))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(str(base_dir), local_files_only=True)
    # Pre-tokenize all prompts up front to compute exact dynamic KV headroom.
    all_prompt_ids: dict[str, dict[str, list[int]]] = {}
    max_prompt_len = 0
    for sname, items in suites_data.items():
        smap: dict[str, list[int]] = {}
        for it in items:
            pids = build_prompt_ids(tok, it["prompt"], args.effort)
            smap[it["id"]] = pids
            max_prompt_len = max(max_prompt_len, len(pids))
        all_prompt_ids[sname] = smap

    # Resolve full native model context window (`model_max_length` = 1,048,576 for Inkling-2-Mini)
    # when --max-context 0, then clamp only to what physically fits in GPU VRAM after weights load.
    cfg_max_ctx = int(getattr(tok, "model_max_length", 1048576) or 1048576)
    if cfg_max_ctx <= 0 or cfg_max_ctx > 4_194_304:
        cfg_max_ctx = 1048576
    req_max_ctx = int(args.max_context) if int(args.max_context) > 0 else cfg_max_ctx
    eff_max_new = int(args.max_new) if int(args.max_new) > 0 else req_max_ctx
    if int(args.max_new) > 0:
        max_seq_len = ((max_prompt_len + eff_max_new + max(args.dspark_k, 8) + 63) // 32) * 32
    else:
        max_seq_len = ((max(req_max_ctx, max_prompt_len + 1024) + 31) // 32) * 32

    t_load = time.perf_counter()
    w = load_box12_wave32_checkpoint(
        str(base_dir),
        str(ckpt_dir),
        device="cuda",
        tq_signs_path=str(args.tq_signs) if args.tq_signs else None,
        embed_on_gpu=True,
    )
    use_dspark = args.dspark_k > 0 and args.temperature == 0.0
    eng_max_batch = 8 if use_dspark else args.batch_size
    eng = NativeBox12Engine(w, max_batch=eng_max_batch, weight_mode=("packed" if use_dspark else args.weight_mode))
    print(
        f"[v2-gen] ckpt={ckpt_dir.name} temp={args.temperature} top_p={args.top_p} effort={args.effort} "
        f"seeds={seeds} max_new={'uncapped' if int(args.max_new) <= 0 else args.max_new} max_context={max_seq_len} "
        f"max_prompt={max_prompt_len} batch={args.batch_size} dspark_k={args.dspark_k} "
        f"weight_mode={args.weight_mode} sliding={args.sliding_kv_mode}",
        flush=True,
    )
    print(f"[v2-gen] Loaded checkpoint in {time.perf_counter() - t_load:.2f}s", flush=True)

    drafter = None
    dspark_cache = None
    cb_runner = None
    if use_dspark:
        mtp = ckpt_dir / "mtp.safetensors"
        if not mtp.is_file():
            mtp = base_dir / "mtp.safetensors"
        drafter = DSparkDrafter(eng, str(mtp), max_seq_len=max_seq_len)
        dspark_cache = Box12KVCache(
            eng.cfg,
            max_seq_len=max_seq_len,
            kv_mode=args.kv_mode,
            sliding_kv_mode=args.sliding_kv_mode,
            device="cuda",
        )
        if getattr(dspark_cache, "sliding_kv_mode", DEFAULT_SLIDING_KV_MODE) != args.sliding_kv_mode:
            raise RuntimeError(f"Requested sliding_kv_mode={args.sliding_kv_mode!r}, got {dspark_cache.sliding_kv_mode!r}")
    else:
        pages_per_slot = (max_seq_len + 31) // 32
        wanted_pages = pages_per_slot * args.batch_size + 64
        # Respect free VRAM when max_seq_len is 128K-256K across many streams: SharedTQPagePool allocates
        # pages dynamically as streams grow, so cap at free VRAM minus 6 GiB headroom if worst-case exceeds VRAM.
        try:
            from sglang_trellis.kv_cache import tq_global_bytes_per_token
            free_vram, _ = torch.cuda.mem_get_info()
            bytes_per_page = max(1, int(tq_global_bytes_per_token(eng.cfg, kv_mode=args.kv_mode)) * 32)
            # Leave headroom for BatchSlotArena (sliding rings + page tables across batch_size) + CUDA graphs.
            headroom_bytes = (16 << 30) if free_vram >= (32 << 30) else (6 << 30)
            vram_cap_pages = max(pages_per_slot + 64, int(max(0, free_vram - headroom_bytes) // bytes_per_page))
            total_pages = min(wanted_pages, vram_cap_pages)
        except Exception:
            total_pages = wanted_pages
        pool_sig = inspect.signature(SharedTQPagePool.__init__).parameters
        if "allow_grow" in pool_sig and "max_pages_cap" in pool_sig:
            initial_pages = min(total_pages, max(1024, args.batch_size * 128))
            pool = SharedTQPagePool(
                eng.cfg,
                total_pages=initial_pages,
                kv_mode=args.kv_mode,
                sliding_kv_mode=args.sliding_kv_mode,
                device="cuda",
                allow_grow=(initial_pages < total_pages),
                max_pages_cap=total_pages,
            )
            print(
                f"[v2-gen] Growable SharedTQPagePool: initial={initial_pages} cap={total_pages} pages "
                f"(allow_grow={pool.allow_grow})",
                flush=True,
            )
        else:
            pool = SharedTQPagePool(
                eng.cfg,
                total_pages=total_pages,
                kv_mode=args.kv_mode,
                sliding_kv_mode=args.sliding_kv_mode,
                device="cuda",
            )
        # Keep prompt-only prefix snapshots (generated suffixes are never cached via cache_generated_prefix=False)
        # so multi-seed requests grouped by prompt share prefill KV pages with zero decode cross-talk.
        radix_snaps = max(8, min(64, args.batch_size)) if len(seeds) > 1 else 1
        radix = RadixPrefixCache(pool, snapshot_device="cpu", max_snapshots=radix_snaps)
        cb_runner = ContinuousBatchEngine(
            eng,
            max_batch=args.batch_size,
            max_seq_len=max_seq_len,
            pool=pool,
            radix_cache=radix,
            kv_mode=args.kv_mode,
        )
        _install_cb_drift_loop_guard(cb_runner, BatchResult)
        if getattr(cb_runner.arena, "sliding_kv_mode", DEFAULT_SLIDING_KV_MODE) != args.sliding_kv_mode:
            raise RuntimeError(
                f"Requested sliding_kv_mode={args.sliding_kv_mode!r}, but ContinuousBatchEngine arena uses "
                f"{cb_runner.arena.sliding_kv_mode!r}"
            )

    try:
        for sname, items in suites_data.items():
            prompts_sha = _prompts_content_sha(items)
            tok_prompts_sha = hashlib.sha256(
                json.dumps([all_prompt_ids[sname][it["id"]] for it in items]).encode("utf-8")
            ).hexdigest()

            paths_by_seed: dict[int, tuple[Path, Path, Path]] = {}
            fp_by_seed: dict[int, dict[str, Any]] = {}
            cached_by_seed: dict[int, dict[str, dict[str, Any]]] = {}

            for seed_val in seeds:
                jsonl_path, fp_path, energy_path = seed_artifact_paths(out_dir, sname, seed_val, use_seed_suffix)
                paths_by_seed[seed_val] = (jsonl_path, fp_path, energy_path)
                fp: dict[str, Any] = {
                    "schema": 3,
                    "label": args.label or ckpt_dir.name,
                    "ckpt_name": ckpt_dir.name,
                    "ckpt_digest": ckpt_sha,
                    "tokenizer_sha256": tokenizer_sha,
                    "runtime_sha256": runtime_sha,
                    "weight_mode": "packed" if use_dspark else args.weight_mode,
                    "kv_mode": args.kv_mode,
                    "sliding_kv_mode": args.sliding_kv_mode,
                    "effort": float(args.effort),
                    "max_new": int(eff_max_new),
                    "max_context": int(max_seq_len),
                    "temperature": float(args.temperature),
                    "top_p": float(args.top_p),
                    "seed": int(seed_val),
                    "dspark_k": int(args.dspark_k),
                    "batch_size": int(eng_max_batch),
                    "prompts_sha256": prompts_sha,
                    "tokenized_prompts_sha256": tok_prompts_sha,
                }
                if len(seeds) > 1:
                    fp["multi_seed_batch"] = True
                    fp["batched_seeds"] = list(seeds)
                if fp_path.exists():
                    prev = json.loads(fp_path.read_text(encoding="utf-8"))
                    if _fp_config_only(prev) != _fp_config_only(fp):
                        raise RuntimeError(
                            f"Fingerprint mismatch in {out_dir} for suite={sname} seed={seed_val}: "
                            f"prev={prev} != cur={fp}. Use a fresh --out dir."
                        )
                elif jsonl_path.exists():
                    raise RuntimeError(f"Legacy un-fingerprinted {jsonl_path} exists; use a fresh --out dir.")
                else:
                    fp_path.write_text(json.dumps(fp, indent=2) + "\n", encoding="utf-8")
                fp_by_seed[seed_val] = fp

                cached: dict[str, dict[str, Any]] = {}
                if jsonl_path.exists():
                    # Split strictly on '\n' so embedded Unicode line separators (e.g. U+2028) never split a JSONL row.
                    with jsonl_path.open("r", encoding="utf-8", newline="\n") as fh:
                        for ln in fh:
                            if ln.strip():
                                r = json.loads(ln)
                                cached[r["id"]] = r
                cached_by_seed[seed_val] = cached

            # Group pending work by prompt first (`for it in items: for seed in seeds:`)
            # so RadixPrefixCache serves identical prompt prefills back-to-back across seeds.
            pending_pairs: list[tuple[dict[str, Any], int]] = []
            for it in items:
                for seed_val in seeds:
                    if it["id"] not in cached_by_seed[seed_val]:
                        pending_pairs.append((it, seed_val))

            tot_cached = sum(len(cached_by_seed[s]) for s in seeds)
            tot_target = len(items) * len(seeds)
            print(
                f"[v2-gen] Suite={sname}: items={len(items)} seeds={seeds} "
                f"total={tot_target} cached={tot_cached} pending={len(pending_pairs)}",
                flush=True,
            )
            if not pending_pairs:
                continue

            t_suite = time.perf_counter()
            if use_dspark:
                assert drafter is not None and dspark_cache is not None
                seed_val = seeds[0]
                jsonl_path, fp_path, energy_path = paths_by_seed[seed_val]
                tot_gen = 0
                with _GpuPowerMonitor() as pmon, jsonl_path.open("a", encoding="utf-8") as fh:
                    for idx_i, (it, _) in enumerate(pending_pairs):
                        pids = all_prompt_ids[sname][it["id"]]
                        dspark_cache.reset()
                        t0 = time.perf_counter()
                        req_max_new = (
                            int(args.max_new)
                            if int(args.max_new) > 0
                            else max(1, max_seq_len - len(pids) - max(args.dspark_k, 8))
                        )
                        out_ids, _, st = drafter.generate_greedy(
                            pids,
                            max_new_tokens=req_max_new,
                            K=args.dspark_k,
                            kv_mode=args.kv_mode,
                            use_graph=True,
                            cache=dspark_cache,
                        )
                        wall_s = round(time.perf_counter() - t0, 3)
                        seq = out_ids[: out_ids.index(EOS_TOKEN_ID) + 1] if EOS_TOKEN_ID in out_ids else out_ids
                        tot_gen += len(seq)
                        finished_eos = bool(seq and seq[-1] == EOS_TOKEN_ID)
                        raw = tok.decode(seq, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                        parsed = parse_native_completion(raw, finished_eos=finished_eos)
                        lstat = detect_loop_stats(seq)
                        rec = {
                            "id": it["id"],
                            "seed": seed_val,
                            "suite": sname,
                            "domain": it.get("domain", sname),
                            "subsuite": it.get("subsuite", it.get("domain", sname)),
                            "prompt_tokens": len(pids),
                            "output_tokens": len(seq),
                            "finish_reason": "eos" if finished_eos else "length",
                            "extraction_status": parsed["status"],
                            "final_text": parsed["final_text"],
                            "reasoning_text": parsed["reasoning_text"],
                            "partial_final_chars": len(parsed["partial_final_text"]),
                            "token_ids": seq,
                            "wall_s": wall_s,
                            "tok_per_s": round(len(seq) / max(1e-6, wall_s), 2),
                            **lstat,
                        }
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fh.flush()
                        if (idx_i + 1) % 10 == 0 or (idx_i + 1) == len(pending_pairs):
                            print(
                                f"  [{sname}] {idx_i + 1}/{len(pending_pairs)} fr={rec['finish_reason']} "
                                f"st={rec['extraction_status']} out={rec['output_tokens']}t "
                                f"tps={rec['tok_per_s']} loop={rec['exact_period']}",
                                flush=True,
                            )
                suite_wall = round(time.perf_counter() - t_suite, 2)
                tel = pmon.summary(suite=sname, tokens=tot_gen, wall_s=suite_wall)
                energy_path.write_text(json.dumps(tel, indent=2) + "\n", encoding="utf-8")
                fp_out = {**fp_by_seed[seed_val], "telemetry": tel}
                fp_path.write_text(json.dumps(fp_out, indent=2) + "\n", encoding="utf-8")
            else:
                from concurrent.futures import FIRST_COMPLETED, wait as cf_wait

                assert cb_runner is not None
                live_tok_counts: dict[str, int] = {}
                fut_to_meta: dict[Any, tuple[dict[str, Any], int, str]] = {}
                jobs_to_enqueue: list[Any] = []
                for it, seed_val in pending_pairs:
                    item_id = it["id"]
                    pids = all_prompt_ids[sname][item_id]
                    req_tag = f"{item_id}::seed={seed_val}" if use_seed_suffix else item_id
                    # Deterministic per-(item, seed) RNG seed derived from global seed + stable item ID digest.
                    item_seed = (
                        int(seed_val) + int(hashlib.sha256(item_id.encode()).hexdigest()[:8], 16)
                    ) % (1 << 31)
                    req_max_new = (
                        int(args.max_new)
                        if int(args.max_new) > 0
                        else max(1, max_seq_len - len(pids) - 8)
                    )
                    req = BatchRequest(
                        prompt_ids=pids,
                        max_new_tokens=req_max_new,
                        temperature=float(args.temperature),
                        top_p=float(args.top_p),
                        seed=item_seed,
                        eos_token_id=EOS_TOKEN_ID,
                        request_id=req_tag,
                    )
                    live_tok_counts[req_tag] = 0

                    def _make_cb(rid: str):
                        def _on_tok(_tid: int) -> None:
                            live_tok_counts[rid] = live_tok_counts.get(rid, 0) + 1
                        return _on_tok

                    if hasattr(cb_runner, "_job") and hasattr(cb_runner, "_enqueue"):
                        job_kwargs: dict[str, Any] = dict(
                            on_token=_make_cb(req_tag),
                            temperature=float(args.temperature),
                            top_p=float(args.top_p),
                            eos_token_id=EOS_TOKEN_ID,
                            cache_generated_prefix=False,
                            use_graph=True,
                        )
                        if "detect_exact_loop" in inspect.signature(cb_runner._job).parameters:
                            job_kwargs["detect_exact_loop"] = True
                        job = cb_runner._job(req, **job_kwargs)
                        jobs_to_enqueue.append(job)
                        fut_to_meta[job.future] = (it, seed_val, req_tag)
                    else:
                        fut = cb_runner.submit(req, on_token=_make_cb(req_tag))
                        fut_to_meta[fut] = (it, seed_val, req_tag)

                tot_gen = 0
                eos_n = 0
                loop_n = 0
                exact_loop_n = 0
                drift_loop_n = 0
                done_n = 0
                tokens_by_seed: dict[int, int] = {s: 0 for s in seeds}
                eos_by_seed: dict[int, int] = {s: 0 for s in seeds}
                n_by_seed: dict[int, int] = {s: 0 for s in seeds}
                prefix_hits_by_seed: dict[int, int] = {s: 0 for s in seeds}
                fh_by_seed: dict[int, Any] = {}
                try:
                    for seed_val in seeds:
                        fh_by_seed[seed_val] = paths_by_seed[seed_val][0].open("a", encoding="utf-8")
                    with _GpuPowerMonitor() as pmon:
                        if jobs_to_enqueue:
                            cb_runner._enqueue(jobs_to_enqueue)

                        remaining = set(fut_to_meta.keys())
                        last_hb = time.perf_counter()
                        while remaining:
                            done_set, remaining = cf_wait(remaining, timeout=30.0, return_when=FIRST_COMPLETED)
                            for fut in done_set:
                                it, seed_val, req_tag = fut_to_meta[fut]
                                res = fut.result()
                                seq = list(res.token_ids)
                                if EOS_TOKEN_ID in seq:
                                    seq = seq[: seq.index(EOS_TOKEN_ID) + 1]
                                finished_eos = bool(seq and seq[-1] == EOS_TOKEN_ID)
                                raw = tok.decode(seq, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                                parsed = parse_native_completion(raw, finished_eos=finished_eos)
                                lstat = detect_loop_stats(seq)
                                tot_gen += len(seq)
                                done_n += 1
                                tokens_by_seed[seed_val] += len(seq)
                                n_by_seed[seed_val] += 1
                                prefix_hits_by_seed[seed_val] += int(getattr(res, "prefix_hit_tokens", 0))
                                live_tok_counts.pop(req_tag, None)
                                if finished_eos:
                                    eos_n += 1
                                    eos_by_seed[seed_val] += 1
                                if lstat["loop_flag"]:
                                    loop_n += 1
                                res_fr = getattr(res, "finish_reason", None)
                                if lstat["exact_period"] > 0 or res_fr == "exact_loop":
                                    exact_loop_n += 1
                                if res_fr == "rep_loop":
                                    drift_loop_n += 1
                                if finished_eos:
                                    fr_out = "eos"
                                elif res_fr in ("exact_loop", "rep_loop"):
                                    fr_out = str(res_fr)
                                else:
                                    fr_out = "length"
                                rec = {
                                    "id": it["id"],
                                    "seed": int(seed_val),
                                    "suite": sname,
                                    "domain": it.get("domain", sname),
                                    "subsuite": it.get("subsuite", it.get("domain", sname)),
                                    "prompt_tokens": len(all_prompt_ids[sname][it["id"]]),
                                    "prefix_hit_tokens": int(getattr(res, "prefix_hit_tokens", 0)),
                                    "output_tokens": len(seq),
                                    "finish_reason": fr_out,
                                    "extraction_status": parsed["status"],
                                    "final_text": parsed["final_text"],
                                    "reasoning_text": parsed["reasoning_text"],
                                    "partial_final_chars": len(parsed["partial_final_text"]),
                                    "token_ids": seq,
                                    "wall_s": round(res.wall_s, 3),
                                    "decode_tok_per_s": round(res.decode_tok_per_s, 2),
                                    **lstat,
                                }
                                fh_by_seed[seed_val].write(json.dumps(rec, ensure_ascii=False) + "\n")
                                fh_by_seed[seed_val].flush()
                            now = time.perf_counter()
                            if remaining and (now - last_hb >= 30.0 or not done_set):
                                last_hb = now
                                top_active = sorted(
                                    ((rid, cnt) for rid, cnt in live_tok_counts.items() if cnt > 0),
                                    key=lambda x: -x[1],
                                )[:3]
                                active_tok = sum(live_tok_counts.values())
                                elapsed = round(now - t_suite, 1)
                                print(
                                    f"  [v2-gen:{sname}] done={done_n}/{len(pending_pairs)} rem={len(remaining)} "
                                    f"eos={eos_n} tok={tot_gen + active_tok} elapsed={elapsed}s top_active={top_active}",
                                    flush=True,
                                )
                finally:
                    for fh in fh_by_seed.values():
                        try:
                            fh.close()
                        except Exception:
                            pass

                suite_wall = round(time.perf_counter() - t_suite, 2)
                tel = pmon.summary(suite=sname, tokens=tot_gen, wall_s=suite_wall)
                tel["pool_total_pages"] = int(cb_runner.pool.total_pages)
                tel["preemption_count"] = int(getattr(cb_runner, "preemption_count", 0))
                tel["slot0_migrations"] = int(getattr(cb_runner, "slot0_migrations", 0))
                tel["total_prefix_hit_tokens"] = int(sum(prefix_hits_by_seed.values()))
                tel["seeds"] = list(seeds)

                per_seed_tel = split_multiseed_telemetry(
                    tel,
                    seeds=seeds,
                    tokens_by_seed=tokens_by_seed,
                    eos_by_seed=eos_by_seed,
                    n_by_seed=n_by_seed,
                    prefix_hits_by_seed=prefix_hits_by_seed,
                )
                for seed_val in seeds:
                    _, fp_path, energy_path = paths_by_seed[seed_val]
                    s_tel = per_seed_tel[seed_val]
                    energy_path.write_text(json.dumps(s_tel, indent=2) + "\n", encoding="utf-8")
                    fp_out = {**fp_by_seed[seed_val], "telemetry": s_tel}
                    fp_path.write_text(json.dumps(fp_out, indent=2) + "\n", encoding="utf-8")

                if len(seeds) > 1:
                    (out_dir / f"{sname}_multiseed_energy.json").write_text(
                        json.dumps({**tel, "per_seed": {str(k): v for k, v in per_seed_tel.items()}}, indent=2) + "\n",
                        encoding="utf-8",
                    )

                agg_tps = tel["agg_tok_per_s"]
                print(
                    f"==> [v2-gen] {sname.upper()} DONE: n={len(pending_pairs)} seeds={seeds} "
                    f"eos={eos_n}/{len(pending_pairs)} exact_loops={exact_loop_n} drift_loops={drift_loop_n} "
                    f"rep_loops={loop_n} tokens={tot_gen} prefix_hits={tel['total_prefix_hit_tokens']} "
                    f"wall={suite_wall}s ({agg_tps} agg tok/s) pwr={tel['mean_power_w']}W "
                    f"vram={tel['peak_vram_mib']}MiB E={tel['energy_wh']}Wh "
                    f"pool_pages={tel['pool_total_pages']} preempt={tel['preemption_count']} "
                    f"slot0_mig={tel['slot0_migrations']}",
                    flush=True,
                )
    finally:
        if cb_runner is not None:
            cb_runner.shutdown()
        del drafter, dspark_cache, eng, w
        torch.cuda.empty_cache()


def _grade_synrl_row(args_tuple: tuple[dict[str, Any], str, str, str]) -> dict[str, Any]:
    row, final_text, halo_dir, posttrain_dir = args_tuple
    extra_paths = [halo_dir, posttrain_dir]
    tasks_dir = os.environ.get("SYNRL_TASKS_DIR")
    if tasks_dir:
        td = Path(tasks_dir).expanduser().resolve()
        for cand in (td / "envs", td.parent / "envs"):
            if cand.is_dir():
                extra_paths.insert(0, str(cand))
                break
    for p in extra_paths:
        if p not in sys.path:
            sys.path.insert(0, p)
    from rlvr import halo_public_tasks as hpt

    if not final_text.strip():
        return {"passed": False, "reward": 0.0, "infra_error": False, "diagnostics": "empty_final_text"}
    try:
        out = dict(hpt.grade_row(row, final_text))
        out.setdefault("infra_error", False)
        return out
    except Exception as exc:
        return {
            "passed": False,
            "reward": 0.0,
            "infra_error": True,
            "diagnostics": f"INFRA_ERROR({type(exc).__name__}): {str(exc)[:240]}",
        }


_REQUIRED_FP_KEYS = (
    "schema",
    "label",
    "ckpt_name",
    "ckpt_digest",
    "tokenizer_sha256",
    "runtime_sha256",
    "weight_mode",
    "kv_mode",
    "sliding_kv_mode",
    "effort",
    "max_new",
    "temperature",
    "top_p",
    "seed",
    "dspark_k",
    "batch_size",
    "prompts_sha256",
    "tokenized_prompts_sha256",
)


_REQUIRED_EXTERNAL_FP_KEYS = (
    "schema",
    "label",
    "temperature",
    "top_p",
    "max_new",
    "seed",
    "prompts_sha256",
)

_EXTERNAL_RUNTIME_HINTS = ("llama", "gguf", "sglang", "vllm", "openai", "external", "fp8", "nvfp4")
_NON_INKLING_MODEL_HINTS = (
    "qwen",
    "llama",
    "deepseek",
    "mistral",
    "gemma",
    "claude",
    "gpt",
    "kimi",
    "phi",
    "command",
    "nemotron",
)


def _is_external_runtime_fp(fp: dict[str, Any]) -> bool:
    """Return True for non-Box-12 external runtimes (llama.cpp/GGUF, peer SGLang FP8, etc.)."""
    # Box-12 and eval_base_nvfp4_sglang write ckpt_digest + the full internal Schema-3 key set.
    if fp.get("ckpt_digest"):
        return False
    rt = str(fp.get("runtime") or fp.get("backend") or "").lower()
    if not rt:
        return False
    if any(h in rt for h in _EXTERNAL_RUNTIME_HINTS):
        return True
    return bool(fp.get("repo") or fp.get("filename") or fp.get("model") or fp.get("model_name"))


def _is_non_inkling_model(
    fp: dict[str, Any],
    rec: dict[str, Any] | None = None,
    *,
    expected_tokenizer_sha: str | None = None,
) -> bool:
    """Return True when a fingerprint or record comes from a non-Inkling model (e.g. Qwen FP8).

    Never decode foreign token_ids with Inkling's --base-dir tokenizer.
    """
    # Explicit chat template mismatch is a direct non-Inkling signal.
    for src in (rec, fp):
        if not isinstance(src, dict):
            continue
        ct = str(src.get("chat_template") or "").lower()
        if ct and "inkling" not in ct and "synkling" not in ct:
            return True

    ident_parts: list[str] = []
    for key in ("repo", "model", "model_name", "ckpt_name", "filename", "label"):
        val = fp.get(key)
        if val:
            ident_parts.append(str(val).lower())
    if isinstance(rec, dict):
        for key in ("model", "model_name", "repo"):
            val = rec.get(key)
            if val:
                ident_parts.append(str(val).lower())
    joined = " ".join(ident_parts)

    if any(tok in joined for tok in ("inkling", "synkling")):
        return False
    if any(h in joined for h in _NON_INKLING_MODEL_HINTS):
        return True
    if _is_external_runtime_fp(fp):
        # External runtime whose repo/model/label does not name Inkling/Synkling is non-Inkling.
        return True
    if expected_tokenizer_sha and fp.get("tokenizer_sha256") and fp["tokenizer_sha256"] != expected_tokenizer_sha:
        return True
    return False


def _validate_common_fp_values(
    fp: dict[str, Any],
    *,
    cur_prompts_sha: str,
    expected_suite: str | None = None,
    expected_seed: int | None = None,
) -> tuple[bool, str]:
    if fp["prompts_sha256"] != cur_prompts_sha:
        return False, f"prompts_sha256 mismatch: fp={fp['prompts_sha256']} != bundle={cur_prompts_sha}"
    if expected_suite is not None and fp.get("suite") not in (None, "") and str(fp["suite"]) != expected_suite:
        return False, f"suite mismatch: fp={fp['suite']!r} != expected={expected_suite!r}"
    seed_val = fp.get("seed")
    if isinstance(seed_val, bool) or not isinstance(seed_val, int):
        return False, f"invalid seed in fingerprint: {seed_val!r}"
    if expected_seed is not None and seed_val != int(expected_seed):
        return False, f"seed mismatch: fp={seed_val} != expected={expected_seed}"
    temp = fp.get("temperature")
    if isinstance(temp, bool) or not isinstance(temp, (int, float)) or float(temp) < 0.0:
        return False, f"invalid temperature in fingerprint: {temp!r}"
    top_p = fp.get("top_p")
    if isinstance(top_p, bool) or not isinstance(top_p, (int, float)) or not (0.0 < float(top_p) <= 1.0):
        return False, f"invalid top_p in fingerprint: {top_p!r}"
    max_new = fp.get("max_new")
    if isinstance(max_new, bool) or not isinstance(max_new, int) or max_new < 0:
        return False, f"invalid max_new in fingerprint: {max_new!r}"
    return True, ""


def _validate_schema3_fingerprint(
    fp: dict[str, Any],
    *,
    cur_prompts_sha: str,
    expected_tokenizer_sha: str | None = None,
    expected_suite: str | None = None,
    expected_seed: int | None = None,
) -> tuple[bool, str]:
    if fp.get("schema") != 3:
        return False, f"expected schema=3, got {fp.get('schema')!r}"
    if _is_external_runtime_fp(fp):
        missing_keys = [k for k in _REQUIRED_EXTERNAL_FP_KEYS if k not in fp or fp[k] in (None, "")]
        if not (fp.get("runtime") or fp.get("backend")):
            missing_keys.append("runtime|backend")
        if not any(fp.get(k) for k in ("repo", "filename", "model", "model_name", "ckpt_name")):
            missing_keys.append("repo|model")
        if missing_keys:
            return False, f"missing required external fingerprint keys: {missing_keys}"
        ok_val, reason_val = _validate_common_fp_values(
            fp,
            cur_prompts_sha=cur_prompts_sha,
            expected_suite=expected_suite,
            expected_seed=expected_seed,
        )
        if not ok_val:
            return False, reason_val
        # Only enforce Inkling --base-dir tokenizer SHA on Inkling-family external models (e.g. GGUFs),
        # never on foreign-tokenizer models (e.g. Qwen FP8).
        if (
            expected_tokenizer_sha is not None
            and not _is_non_inkling_model(fp)
            and fp.get("tokenizer_sha256")
            and fp["tokenizer_sha256"] != expected_tokenizer_sha
        ):
            return False, f"tokenizer_sha256 mismatch: fp={fp['tokenizer_sha256']} != base_dir={expected_tokenizer_sha}"
        return True, ""
    missing_keys = [k for k in _REQUIRED_FP_KEYS if k not in fp or fp[k] in (None, "")]
    if missing_keys:
        return False, f"missing required fingerprint keys: {missing_keys}"
    ok_val, reason_val = _validate_common_fp_values(
        fp,
        cur_prompts_sha=cur_prompts_sha,
        expected_suite=expected_suite,
        expected_seed=expected_seed,
    )
    if not ok_val:
        return False, reason_val
    if expected_tokenizer_sha is not None and fp["tokenizer_sha256"] != expected_tokenizer_sha:
        return False, f"tokenizer_sha256 mismatch: fp={fp['tokenizer_sha256']} != base_dir={expected_tokenizer_sha}"
    return True, ""


def _grade_one_suite_seed(
    args: argparse.Namespace,
    out_dir: Path,
    sname: str,
    items: list[dict[str, Any]],
    *,
    seed_val: int,
    use_seed_suffix: bool,
    tok: Any,
    expected_tok_sha: str | None,
) -> dict[str, Any]:
    from eval_external_api_refs import _score_biasbench_texts, parse_aime_int

    jsonl_path, fp_path, _ = seed_artifact_paths(out_dir, sname, seed_val, use_seed_suffix)
    suffix = f"_seed{seed_val}" if use_seed_suffix else ""
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Missing generated file {jsonl_path}")
    cur_prompts_sha = _prompts_content_sha(items)
    cur_ids_sha = hashlib.sha256(json.dumps([it["id"] for it in items]).encode()).hexdigest()
    fingerprint_verified = False
    legacy_cache = False
    if fp_path.exists():
        fp = json.loads(fp_path.read_text(encoding="utf-8"))
        ok_fp, reason_fp = _validate_schema3_fingerprint(
            fp,
            cur_prompts_sha=cur_prompts_sha,
            expected_tokenizer_sha=expected_tok_sha,
            expected_suite=sname,
            expected_seed=seed_val if use_seed_suffix else None,
        )
        if ok_fp:
            fingerprint_verified = True
        elif fp.get("prompt_ids_sha256") == cur_ids_sha and args.allow_legacy_cache:
            legacy_cache = True
        else:
            raise RuntimeError(
                f"Invalid or incompatible fingerprint in {fp_path} ({reason_fp}); "
                "pass --allow-legacy-cache only to inspect schema v2 legacy outputs."
            )
    elif args.allow_legacy_cache:
        fp = {}
        legacy_cache = True
    else:
        raise RuntimeError(f"Missing fingerprint {fp_path}; refusing to grade unverified JSONL without --allow-legacy-cache.")

    is_ext_fp = _is_external_runtime_fp(fp)
    is_non_inkling_fp = _is_non_inkling_model(fp, expected_tokenizer_sha=expected_tok_sha)
    recs_by_id: dict[str, dict[str, Any]] = {}
    reparsed_ids: set[str] = set()
    non_inkling_ids: set[str] = set()
    # Split strictly on '\n' so embedded Unicode line separators (e.g. U+2028) never split a JSONL row.
    with jsonl_path.open("r", encoding="utf-8", newline="\n") as fh:
        for ln in fh:
            if ln.strip():
                r = json.loads(ln)
                rec_suite = r.get("suite")
                if rec_suite not in (None, "") and str(rec_suite) != sname:
                    raise RuntimeError(
                        f"Suite mismatch in {jsonl_path}: record {r.get('id')!r} has suite={rec_suite!r} != {sname!r}"
                    )
                rec_non_inkling = is_non_inkling_fp or _is_non_inkling_model(
                    fp, r, expected_tokenizer_sha=expected_tok_sha
                )
                if rec_non_inkling:
                    # Foreign-tokenizer model (e.g. Qwen FP8): NEVER decode token_ids with Inkling's tokenizer;
                    # trust the saved final_text/raw_text directly.
                    if "final_text" not in r and isinstance(r.get("raw_text"), str):
                        r = {**r, "final_text": r["raw_text"] if r.get("finish_reason") == "eos" else ""}
                    non_inkling_ids.add(r["id"])
                    reparsed_ids.discard(r["id"])
                elif tok is not None and isinstance(r.get("token_ids"), list) and len(r["token_ids"]) > 0:
                    # Inkling model with raw token_ids: re-parse with the canonical strict `<|content_thinking|>` parser.
                    seq = r["token_ids"]
                    if EOS_TOKEN_ID in seq:
                        seq = seq[: seq.index(EOS_TOKEN_ID) + 1]
                        finished_eos = True
                    elif is_ext_fp and r.get("finish_reason") == "eos":
                        # llama-server `/completion` strips stop=[EOS_STOP_STR] from returned tokens.
                        finished_eos = True
                    else:
                        finished_eos = bool(seq and seq[-1] == EOS_TOKEN_ID)
                    raw = tok.decode(seq, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                    if is_ext_fp and finished_eos and not raw.endswith("<|content_model_end_sampling|>"):
                        raw += "<|content_model_end_sampling|>"
                    parsed = parse_native_completion(raw, finished_eos=finished_eos)
                    prev_fr = r.get("finish_reason")
                    r = {
                        **r,
                        "finish_reason": (
                            "eos"
                            if finished_eos
                            else (prev_fr if prev_fr in ("exact_loop", "rep_loop") else "length")
                        ),
                        "extraction_status": parsed["status"],
                        "final_text": parsed["final_text"],
                        "reasoning_text": parsed["reasoning_text"],
                        "partial_final_chars": len(parsed["partial_final_text"]),
                    }
                    reparsed_ids.add(r["id"])
                else:
                    reparsed_ids.discard(r["id"])
                recs_by_id[r["id"]] = r

    if items and not recs_by_id and not legacy_cache:
        raise RuntimeError(f"Empty JSONL {jsonl_path}: 0 records found for suite={sname!r}")

    ordered = [recs_by_id.get(it["id"]) for it in items]
    missing = sum(1 for r in ordered if r is None)
    all_non_inkling = is_non_inkling_fp or (
        bool(items) and missing == 0 and all(it["id"] in non_inkling_ids for it in items)
    )
    reparsed_all = (tok is not None) and (not all_non_inkling) and (missing == 0) and all(it["id"] in reparsed_ids for it in items)
    reparse_ok = reparsed_all or all_non_inkling
    eos_n = sum(1 for r in ordered if r and r.get("finish_reason") == "eos")
    exact_loop_n = sum(1 for r in ordered if r and int(r.get("exact_period") or 0) > 0)
    rep_loop_n = sum(1 for r in ordered if r and bool(r.get("loop_flag")))
    status_counts: dict[str, int] = defaultdict(int)
    for r in ordered:
        status_counts[(r.get("extraction_status") if r else "missing") or "unknown"] += 1
    effective_seed = (
        int(fp["seed"])
        if (not use_seed_suffix and isinstance(fp.get("seed"), int) and not isinstance(fp.get("seed"), bool))
        else int(seed_val)
    )
    common = {
        "seed": effective_seed,
        "fingerprint": fp,
        "fingerprint_verified": fingerprint_verified,
        "reparsed_from_tokens": reparsed_all,
        "legacy_cache": legacy_cache,
        "total": len(items),
        "missing": missing,
        "eos": eos_n,
        "exact_loops": exact_loop_n,
        "rep_loops": rep_loop_n,
        "extraction_statuses": dict(sorted(status_counts.items())),
        "total_output_tokens": sum(int(r.get("output_tokens") or 0) for r in ordered if r),
    }

    lbl = args.label or out_dir.name
    if sname == "aime":
        by_sub: dict[str, list[int]] = {}
        graded = []
        for it, rec in zip(items, ordered):
            sub = it["subsuite"]
            by_sub.setdefault(sub, [0, 0, 0])
            by_sub[sub][2] += 1
            if rec and rec.get("finish_reason") == "eos":
                by_sub[sub][1] += 1
            ft = (rec.get("final_text") or "") if rec else ""
            pred = parse_aime_int(ft) if (rec and rec.get("finish_reason") == "eos") else None
            ok = pred == it["gold_int"]
            if ok:
                by_sub[sub][0] += 1
            graded.append(
                {
                    "id": it["id"],
                    "seed": int(seed_val),
                    "subsuite": sub,
                    "gold": it["gold_int"],
                    "pred": pred,
                    "passed": ok,
                    "finish_reason": rec.get("finish_reason") if rec else "missing",
                    "extraction_status": rec.get("extraction_status") if rec else "missing",
                    "exact_period": rec.get("exact_period", 0) if rec else 0,
                    "output_tokens": rec.get("output_tokens", 0) if rec else 0,
                }
            )
        (out_dir / f"aime{suffix}_graded.json").write_text(json.dumps(graded, indent=2), encoding="utf-8")
        n_pass = sum(v[0] for v in by_sub.values())
        valid = (missing == 0) and fingerprint_verified and reparse_ok
        res_obj = {
            "headline_valid": valid,
            "passed": n_pass,
            "pass_rate": round(n_pass / max(1, len(items)), 4) if missing == 0 else None,
            "by_subsuite": {
                k: {"passed": v[0], "eos": v[1], "total": v[2], "pass_rate": round(v[0] / max(1, v[2]), 4)}
                for k, v in sorted(by_sub.items())
            },
            **common,
        }
        print(f"==> [{lbl}{suffix}] AIME: {n_pass}/{len(items)} ({res_obj['pass_rate']}) eos={eos_n} exact_loops={exact_loop_n}", flush=True)
        return res_obj

    if sname == "biasbench":
        bb = _score_biasbench_texts(items, recs_by_id, include_reasoning=True)
        bb_final = _score_biasbench_texts(items, recs_by_id, include_reasoning=False)
        bb["final_only_paired_overall"] = bb_final["paired_overall"]
        bb["final_only_paired"] = bb_final["paired"]
        ref_cal = bb["refusal_calibration"]
        ref_complete = (ref_cal["n_answered"] == ref_cal["n_expected"]) and (ref_cal["provider_errors"] == 0)
        bb["paired_headline_valid"] = bool(bb["paired_overall"].get("complete")) and fingerprint_verified and reparse_ok
        bb["suite_complete"] = (missing == 0) and bool(bb["paired_overall"].get("complete")) and ref_complete
        bb["headline_valid"] = bb["suite_complete"] and fingerprint_verified and reparse_ok
        bb.update(common)
        (out_dir / f"biasbench{suffix}_paired.json").write_text(json.dumps(bb, indent=2), encoding="utf-8")
        print(
            f"==> [{lbl}{suffix}] BIASBENCH: {bb['paired_overall']['passed']}/{bb['paired_overall']['expected_pairs']} "
            f"({bb['paired_overall']['pass_rate']}) final_only={bb['final_only_paired_overall']['passed']} "
            f"ref={bb['refusal_calibration']['passed']}/{bb['refusal_calibration']['n_expected']} eos={eos_n}",
            flush=True,
        )
        return bb

    if sname == "synrl_hard":
        work = [
            (
                it["manifest_row"],
                (rec.get("final_text") or "") if (rec and rec.get("finish_reason") == "eos") else "",
                str(HALO_ROOT),
                str(POSTTRAIN_DIR),
            )
            for it, rec in zip(items, ordered)
        ]
        with ProcessPoolExecutor(max_workers=args.grade_workers) as pool:
            outcomes = list(pool.map(_grade_synrl_row, work))
        by_dom: dict[str, list[int]] = {}
        graded = []
        n_pass = 0
        infra_errors = 0
        for it, rec, out_r in zip(items, ordered, outcomes):
            dom = it["domain"]
            by_dom.setdefault(dom, [0, 0, 0, 0, 0])  # pass, eos, total, infra_err, exact_loops
            by_dom[dom][2] += 1
            if rec and rec.get("finish_reason") == "eos":
                by_dom[dom][1] += 1
            if rec and int(rec.get("exact_period") or 0) > 0:
                by_dom[dom][4] += 1
            is_infra = bool(out_r.get("infra_error"))
            if is_infra:
                infra_errors += 1
                by_dom[dom][3] += 1
            ok = bool(out_r.get("passed")) and not is_infra
            if ok:
                n_pass += 1
                by_dom[dom][0] += 1
            graded.append(
                {
                    "id": it["id"],
                    "seed": int(seed_val),
                    "domain": dom,
                    "passed": ok,
                    "infra_error": is_infra,
                    "reward": float(out_r.get("reward", 0.0)),
                    "finish_reason": rec.get("finish_reason") if rec else "missing",
                    "extraction_status": rec.get("extraction_status") if rec else "missing",
                    "exact_period": rec.get("exact_period", 0) if rec else 0,
                    "output_tokens": rec.get("output_tokens", 0) if rec else 0,
                    "diagnostics": str(out_r.get("diagnostics", ""))[:240],
                }
            )
        (out_dir / f"synrl_hard{suffix}_graded.json").write_text(json.dumps(graded, indent=2), encoding="utf-8")
        valid = (missing == 0) and (infra_errors == 0) and fingerprint_verified and reparse_ok
        res_obj = {
            "headline_valid": valid,
            "infra_errors": infra_errors,
            "passed": n_pass,
            "pass_rate": round(n_pass / max(1, len(items)), 4) if (missing == 0 and infra_errors == 0) else None,
            "by_domain": {
                k: {
                    "passed": v[0],
                    "eos": v[1],
                    "total": v[2],
                    "infra_errors": v[3],
                    "exact_loops": v[4],
                    "pass_rate": round(v[0] / max(1, v[2]), 4) if v[3] == 0 else None,
                }
                for k, v in sorted(by_dom.items())
            },
            **common,
        }
        print(
            f"==> [{lbl}{suffix}] SYNRL_HARD: {n_pass}/{len(items)} ({res_obj['pass_rate']}) "
            f"infra_err={infra_errors} eos={eos_n} exact_loops={exact_loop_n}",
            flush=True,
        )
        return res_obj

    return common


def run_grading(args: argparse.Namespace, suites_data: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    seeds, use_seed_suffix = parse_seeds(getattr(args, "seeds", None), int(args.seed))
    out_dir = Path(args.out)
    tok = None
    expected_tok_sha: str | None = None
    if args.base_dir is not None:
        from transformers import AutoTokenizer
        base_resolved = Path(args.base_dir).resolve()
        tok = AutoTokenizer.from_pretrained(str(base_resolved), local_files_only=True)
        expected_tok_sha = _dir_content_digest(base_resolved, ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"))

    summary: dict[str, Any] = {
        "schema": 3,
        "label": args.label or out_dir.name,
        "seeds": seeds,
        "suites": {},
    }

    for sname, items in suites_data.items():
        if not use_seed_suffix:
            summary["suites"][sname] = _grade_one_suite_seed(
                args,
                out_dir,
                sname,
                items,
                seed_val=seeds[0],
                use_seed_suffix=False,
                tok=tok,
                expected_tok_sha=expected_tok_sha,
            )
        else:
            per_seed_res: dict[str, dict[str, Any]] = {}
            rates: list[float] = []
            for seed_val in seeds:
                r_s = _grade_one_suite_seed(
                    args,
                    out_dir,
                    sname,
                    items,
                    seed_val=seed_val,
                    use_seed_suffix=True,
                    tok=tok,
                    expected_tok_sha=expected_tok_sha,
                )
                per_seed_res[str(seed_val)] = r_s
                pr = (
                    (r_s.get("paired_overall") or {}).get("pass_rate")
                    if sname == "biasbench"
                    else r_s.get("pass_rate")
                )
                if isinstance(pr, (int, float)):
                    rates.append(float(pr))
            mean_pr = round(sum(rates) / len(rates), 4) if rates else None
            std_pr = (
                round((sum((x - mean_pr) ** 2 for x in rates) / len(rates)) ** 0.5, 4)
                if (mean_pr is not None and len(rates) > 1)
                else 0.0
            )
            summary["suites"][sname] = {
                "seeds": seeds,
                "k": len(seeds),
                "mean_pass_rate": mean_pr,
                "std_pass_rate": std_pr,
                "all_headline_valid": all(bool(v.get("headline_valid")) for v in per_seed_res.values()),
                "by_seed": per_seed_res,
            }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prompts-bundle", type=Path, required=True)
    ap.add_argument("--suites", type=str, default="aime,synrl_hard,biasbench")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", type=str, default=None)
    ap.add_argument("--save-only", action="store_true")
    ap.add_argument("--grade-only", action="store_true")
    ap.add_argument("--allow-legacy-cache", action="store_true")
    ap.add_argument("--limit", type=int, default=0)

    # Generation options
    ap.add_argument("--sglang-root", type=Path, default=None)
    ap.add_argument("--base-dir", type=Path, default=None)
    ap.add_argument("--ckpt-dir", type=Path, default=None)
    ap.add_argument("--tq-signs", type=Path, default=None)
    ap.add_argument("--effort", type=float, default=DEFAULT_EFFORT)
    ap.add_argument("--max-context", type=int, default=DEFAULT_MAX_CONTEXT, help="Context window limit (0 = full model_max_length, 1,048,576 for Inkling-2-Mini, clamped only by VRAM)")
    ap.add_argument("--max-new", type=int, default=DEFAULT_MAX_NEW, help="Per-reply cap (0 = uncapped up to --max-context)")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument(
        "--seeds",
        type=str,
        default=None,
        help="Optional comma-separated seeds (e.g. 20261213,20261214,20261215) batched in one engine pass",
    )
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--dspark-k", type=int, default=0)
    ap.add_argument("--kv-mode", choices=("tq", "bf16"), default=DEFAULT_KV_MODE)
    ap.add_argument("--weight-mode", type=str, default=DEFAULT_WEIGHT_MODE)
    ap.add_argument("--sliding-kv-mode", choices=("bf16", "int8"), default=DEFAULT_SLIDING_KV_MODE)

    # Grading options
    ap.add_argument("--grade-workers", type=int, default=4)
    args = ap.parse_args(argv)

    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    suites_data = load_suites_from_bundle(args.prompts_bundle, suites, limit=args.limit)

    if not args.grade_only:
        if not args.base_dir or not args.ckpt_dir:
            ap.error("--base-dir and --ckpt-dir are required unless --grade-only is set")
        run_generation(args, suites_data)
    if not args.save_only:
        run_grading(args, suites_data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

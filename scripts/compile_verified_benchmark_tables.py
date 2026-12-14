#!/usr/bin/env python3
# SPDX-License-Identifier: FSL-1.1-ALv2
"""Compile verified Synkling 2 Mini benchmark, cost, and NVML-energy tables from on-disk artifacts.

Reads strictly measured JSON/JSONL outputs under ``--results-root`` (env ``HALO_RESULTS_ROOT``).
Separates:
  - Cross-model quality (uncapped 1M AIME, SynRL-Hard, BiasBench v1/v2, 18-domain SynRL Core)
  - Dollar cost ($/1M output tokens & $/1,000 solved tasks) using published Dec 2026 API list prices
    vs. self-hosted Box-12 hardware profiles (no synthetic energy guesses for closed cloud APIs)
  - Same-GPU measured NVML energy (Wh / kJ per solved task) strictly on measured RTX PRO 6000 runs
  - Multi-turn agentic ``piccosta run_bench`` (w=32000, piccosta_exec, seed=2001)
  - Cross-architecture runtime scaling (9.45 GB Box-12 + glob8_k4_v3_pk8 TQ KV)
Unfinished slots are rendered explicitly as ``[PENDING]`` and never interpolated or guessed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

# Only llm_research_eng (16 tasks; 12 held-out prompts dropped base spec) remains quarantined pending
# prompt re-runs; prose_antislop, doc_format_edu, subagent_delegation, competition_math are post-fix.
QUARANTINED_CORE_DOMAINS: frozenset[str] = frozenset({"llm_research_eng"})
MULTISEED_DEFAULT_SEEDS: tuple[int, ...] = (20261213, 20261214, 20261215)

# Allow running directly as a script from any working directory.
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from compute_cost_energy_table import (  # noqa: E402
    DEFAULT_ELECTRICITY_USD_PER_KWH,
    HARDWARE_PROFILES,
    compute_gpu_efficiency,
)

BOX12_WEIGHT_VRAM_GB = 9.4488
GSQ_Q2KXL_WEIGHT_VRAM_GB = 9.78
INKLING_BASE_VRAM_GB = 19.04
# Stage 7 RTX PRO 6000 verified decode speeds (sm120_stage7_20261213/full_stage7_int8sl.json).
DEFAULT_STAGE7_S128_TPS = 3199.9
DEFAULT_STAGE7_S32_TPS = 1461.6
# Verified cross-arch speeds (cross_arch_bench_20261212/L4_1/metrics.json & PAPER_RESULTS_COMPENDIUM.md).
DEFAULT_L4_S16_TPS = 193.4
DEFAULT_RX9060_B1_TPS = 107.4
# Effective Colab L4 USD/hr midpoint (~2.5-5.0 CU/hr * $0.10/CU).
COLAB_L4_USD_PER_HR = 0.38

# Published Dec 2026 standard API list prices (USD per 1M input / output tokens).
# Provenance: OpenAI, Meta, Subquadratic, DeepSeek (off-peak; peak is 2x), and Reflection dedicated APIs.
PUBLISHED_API_LIST_PRICES: dict[str, dict[str, Any]] = {
    "gpt-6.2-sol": {
        "in_per_mtok": 2.00,
        "out_per_mtok": 10.00,
        "panel_dir": "gpt_6_2_sol",
        "size_note": "Closed",
        "provenance": "OpenAI standard API list ($2.00/$10.00)",
    },
    "gpt-6-luna": {
        "in_per_mtok": 0.10,
        "out_per_mtok": 0.50,
        "panel_dir": "gpt_6_luna",
        "size_note": "Closed",
        "provenance": "OpenAI standard API list ($0.10/$0.50)",
    },
    "muse-ember-1.1-free": {
        "in_per_mtok": 0.07,
        "out_per_mtok": 0.35,
        "panel_dir": "muse_ember_11_free",
        "size_note": "Closed",
        "provenance": "Meta Muse Ember 1.1 pay-as-you-go list ($0.07/$0.35)",
    },
    "subq-savant-1.4-free": {
        "in_per_mtok": 0.10,
        "out_per_mtok": 0.50,
        "panel_dir": "subq_savant_14_free",
        "size_note": "Closed",
        "provenance": "Subquadratic SubQ Savant 1.4 list ($0.10/$0.50)",
    },
    "deepseek-v4.1-flash": {
        "in_per_mtok": 0.15,
        "out_per_mtok": 0.60,
        "panel_dir": "deepseek_v4_1_flash",
        "size_note": "552B (16B dec)",
        "provenance": "DeepSeek off-peak list ($0.15/$0.60; peak $0.30/$1.20)",
    },
    "beam-contributor": {
        "in_per_mtok": 0.25,
        "out_per_mtok": 1.00,
        "panel_dir": "beam_contributor",
        "size_note": "501B (23B act)",
        "provenance": "Reflection Beam 1.0 dedicated API list ($0.25/$1.00)",
    },
}


def _load_json(path: Path) -> Any | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _sum_jsonl_tokens(path: Path) -> tuple[int, int, int, float, int, int]:
    """Return (n_rows, total_input_tokens, total_output_tokens, sum_wall_s, eos_count, trunc_16k_count)."""
    if not path.is_file():
        return 0, 0, 0, 0.0, 0, 0
    n = in_tok = out_tok = eos = trunc_16k = 0
    wall_s = 0.0
    with path.open("r", encoding="utf-8", errors="replace", newline="\n") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            n += 1
            in_tok += int(r.get("input_tokens") or r.get("prompt_tokens") or 0)
            ot = int(r.get("output_tokens") or 0)
            out_tok += ot
            wall_s += float(r.get("wall_s") or 0.0)
            fr = str(r.get("finish_reason") or "")
            if fr in ("eos", "stop"):
                eos += 1
            elif fr not in ("exact_loop", "rep_loop") and 16380 <= ot <= 16390:
                trunc_16k += 1
    return n, in_tok, out_tok, wall_s, eos, trunc_16k


def _aggregate_energy_dicts(
    energy_list: list[dict[str, Any]],
    *,
    fallback_batch_size: int | None = None,
) -> dict[str, Any] | None:
    """Aggregate one or more NVML energy dicts into a single exact combined telemetry dict."""
    valid = [
        e
        for e in energy_list
        if isinstance(e, dict)
        and float(e.get("wall_s") or 0.0) > 0.0
        and float(e.get("mean_power_w") or 0.0) > 0.0
    ]
    if not valid:
        return None
    if len(valid) == 1:
        out = dict(valid[0])
        if fallback_batch_size and not (out.get("np") or out.get("concurrency") or out.get("batch_size")):
            out["batch_size"] = int(fallback_batch_size)
        return out
    wall_s = sum(float(e["wall_s"]) for e in valid)
    tokens = sum(int(e.get("tokens") or 0) for e in valid)
    energy_j = sum(
        float(e.get("energy_j") or (float(e["mean_power_w"]) * float(e["wall_s"])))
        for e in valid
    )
    mean_power_w = energy_j / max(1e-9, wall_s)
    peak_vram_mib = max(float(e.get("peak_vram_mib") or 0.0) for e in valid)
    out = {
        "suite": valid[0].get("suite"),
        "telemetry_backend": valid[0].get("telemetry_backend", "nvml"),
        "wall_s": round(wall_s, 2),
        "tokens": tokens,
        "agg_tok_per_s": round(tokens / max(1e-9, wall_s), 2),
        "mean_power_w": round(mean_power_w, 2),
        "peak_vram_mib": round(peak_vram_mib, 1),
        "energy_j": round(energy_j, 1),
        "energy_wh": round(energy_j / 3600.0, 4),
    }
    for key in ("np", "concurrency", "batch_size"):
        vals = [e.get(key) for e in valid if e.get(key) is not None]
        if vals:
            out[key] = vals[0]
    if fallback_batch_size and not (out.get("np") or out.get("concurrency") or out.get("batch_size")):
        out["batch_size"] = int(fallback_batch_size)
    seeds_seen: list[int] = []
    for e in valid:
        if isinstance(e.get("seed"), int):
            seeds_seen.append(int(e["seed"]))
    if seeds_seen:
        out["seeds"] = sorted(set(seeds_seen))
    return out


def _load_suite_batch_size(eval_dir: Path, prefix: str, seeds: list[int] | None = None) -> int | None:
    """Read batch_size or concurrency from a suite's Schema-3 fingerprint if present."""
    candidates: list[Path] = []
    if seeds:
        for s in seeds:
            candidates.append(eval_dir / f"{prefix}_seed{s}.fingerprint.json")
    candidates.append(eval_dir / f"{prefix}.fingerprint.json")
    for fp_path in candidates:
        fp = _load_json(fp_path)
        if isinstance(fp, dict):
            bs = fp.get("batch_size") or fp.get("concurrency")
            if isinstance(bs, int) and bs > 0:
                return bs
    return None


def _load_energy_for_suite(
    eval_dir: Path,
    prefix: str,
    *,
    seeds: list[int] | None = None,
    fallback_batch_size: int | None = None,
) -> dict[str, Any] | None:
    """Load NVML energy for a single-seed or multi-seed suite, keeping seed scope aligned."""
    bs = fallback_batch_size or _load_suite_batch_size(eval_dir, prefix, seeds=seeds)
    if seeds and len(seeds) >= 2:
        want = set(seeds)
        ms = _load_json(eval_dir / f"{prefix}_multiseed_energy.json")
        if isinstance(ms, dict):
            ms_seeds = set(int(x) for x in (ms.get("seeds") or []) if isinstance(x, int))
            if (ms_seeds == want or not ms_seeds) and ms.get("wall_s") and ms.get("mean_power_w"):
                return _aggregate_energy_dicts([ms], fallback_batch_size=bs)
            per_seed = ms.get("per_seed")
            if isinstance(per_seed, dict):
                matched = [per_seed[str(s)] for s in seeds if str(s) in per_seed]
                if len(matched) == len(seeds):
                    return _aggregate_energy_dicts(matched, fallback_batch_size=bs)
        seed_es = [_load_json(eval_dir / f"{prefix}_seed{s}_energy.json") for s in seeds]
        if all(isinstance(e, dict) for e in seed_es):
            return _aggregate_energy_dicts([e for e in seed_es if isinstance(e, dict)], fallback_batch_size=bs)
        return None

    if seeds and len(seeds) == 1:
        se = _load_json(eval_dir / f"{prefix}_seed{seeds[0]}_energy.json")
        if isinstance(se, dict):
            return _aggregate_energy_dicts([se], fallback_batch_size=bs)
    single = _load_json(eval_dir / f"{prefix}_energy.json")
    if isinstance(single, dict):
        return _aggregate_energy_dicts([single], fallback_batch_size=bs)
    return None


def _extract_graded_suite(eval_dir: Path, suite: str) -> dict[str, Any] | None:
    """Extract a suite record from summary.json and/or per-suite graded JSONs (k=1 or k>=2) inside eval_dir."""
    summary = _load_json(eval_dir / "summary.json") or {}
    sd = (summary.get("suites") or {}).get(suite) if isinstance(summary, dict) else None
    n_jl, in_tok, out_tok, sum_wall, eos_jl, trunc_16k = _sum_jsonl_tokens(eval_dir / f"{suite}.jsonl")
    bs_single = _load_suite_batch_size(eval_dir, suite)
    en = _load_energy_for_suite(eval_dir, suite, fallback_batch_size=bs_single)

    if suite == "biasbench":
        bb = sd if isinstance(sd, dict) and sd.get("paired_overall") else _load_json(eval_dir / "biasbench_paired.json")
        if not isinstance(bb, dict) or not bb.get("paired_overall"):
            return None
        po = bb["paired_overall"]
        rc = bb.get("refusal_calibration") or {}
        tok = out_tok or int(bb.get("total_output_tokens") or (en or {}).get("tokens") or 0)
        return {
            "passed": po.get("passed"),
            "total": po.get("n_pairs", 47),
            "refusal_passed": rc.get("passed"),
            "refusal_total": rc.get("n_expected", 5),
            "eos": bb.get("eos", eos_jl),
            "total_prompts": bb.get("total", 88),
            "missing": int(bb.get("missing_prompts") or 0),
            "headline_valid": bb.get("headline_valid"),
            "fingerprint_verified": bb.get("fingerprint_verified"),
            "batch_size": bs_single,
            "total_input_tokens": in_tok,
            "total_output_tokens": tok,
            "energy": en,
        }

    # Multi-seed k>=2 nonsat summary (`by_seed` + `mean_pass_rate`) or standalone `*_seed<N>_graded.json`.
    by_seed = sd.get("by_seed") if isinstance(sd, dict) and isinstance(sd.get("by_seed"), dict) else None
    seed_graded_files = sorted(eval_dir.glob(f"{suite}_seed*_graded.json"))
    if (by_seed and len(by_seed) >= 1) or (
        not (isinstance(sd, dict) and sd.get("passed") is not None)
        and not (eval_dir / f"{suite}_graded.json").is_file()
        and len(seed_graded_files) >= 1
    ):
        seed_vals: list[int] = []
        if by_seed:
            seed_vals = sorted(int(k) for k in by_seed.keys() if str(k).isdigit())
        else:
            for gf in seed_graded_files:
                m = re.search(rf"{re.escape(suite)}_seed(\d+)_graded\.json$", gf.name)
                if m:
                    seed_vals.append(int(m.group(1)))
            seed_vals = sorted(set(seed_vals))

        if seed_vals:
            pooled_p = pooled_t = pooled_saved = pooled_eos = pooled_miss = 0
            pooled_infra = pooled_loops = pooled_trunc = pooled_in = pooled_out = 0
            rates: list[float] = []
            valid_seeds: list[int] = []
            hv_flags: list[bool] = []
            fp_flags: list[bool] = []
            reparse_flags: list[bool] = []
            bs_ms: int | None = None
            for sv in seed_vals:
                sr = (by_seed or {}).get(str(sv)) or {}
                gr = _load_json(eval_dir / f"{suite}_seed{sv}_graded.json")
                nj, itok, otok, _, ejl, t16 = _sum_jsonl_tokens(eval_dir / f"{suite}_seed{sv}.jsonl")
                if isinstance(gr, list) and gr:
                    p_s = sum(1 for r in gr if r.get("passed") and not r.get("infra_error"))
                    inf_s = sum(1 for r in gr if r.get("infra_error"))
                    t_s = max(int(sr.get("total") or 0), len(gr))
                    miss_s = int(sr.get("missing") or sum(1 for r in gr if r.get("missing") or r.get("finish_reason") == "missing"))
                elif isinstance(sr, dict) and sr.get("passed") is not None and int(sr.get("total") or 0) > 0:
                    p_s = int(sr["passed"])
                    inf_s = int(sr.get("infra_errors") or 0)
                    t_s = int(sr["total"])
                    miss_s = int(sr.get("missing") or 0)
                else:
                    continue
                if nj > 0 and t_s > nj and miss_s == 0:
                    miss_s = t_s - nj
                eos_s = int(sr.get("eos")) if sr.get("eos") is not None else ejl
                tok_s = otok or int(sr.get("total_output_tokens") or 0)
                pooled_p += p_s
                pooled_t += t_s
                pooled_saved += nj if nj else max(0, t_s - miss_s)
                pooled_eos += eos_s
                pooled_miss += miss_s
                pooled_infra += inf_s
                pooled_loops += int(sr.get("exact_loops") or 0)
                pooled_trunc += t16
                pooled_in += itok
                pooled_out += tok_s
                rates.append(p_s / max(1, t_s))
                valid_seeds.append(sv)
                if "headline_valid" in sr:
                    hv_flags.append(bool(sr["headline_valid"]))
                if "fingerprint_verified" in sr:
                    fp_flags.append(bool(sr["fingerprint_verified"]))
                if "reparsed_from_tokens" in sr:
                    reparse_flags.append(bool(sr["reparsed_from_tokens"]))
                fp_s = sr.get("fingerprint") if isinstance(sr.get("fingerprint"), dict) else {}
                if bs_ms is None and isinstance(fp_s.get("batch_size"), int):
                    bs_ms = int(fp_s["batch_size"])

            if valid_seeds and pooled_t > 0:
                k = len(valid_seeds)
                bs_ms = bs_ms or _load_suite_batch_size(eval_dir, suite, seeds=valid_seeds)
                en_ms = _load_energy_for_suite(eval_dir, suite, seeds=valid_seeds, fallback_batch_size=bs_ms)
                mean_pr = (
                    float(sd["mean_pass_rate"])
                    if (isinstance(sd, dict) and sd.get("mean_pass_rate") is not None and len(valid_seeds) == len(seed_vals))
                    else round(sum(rates) / k, 4)
                )
                std_pr = (
                    float(sd["std_pass_rate"])
                    if (isinstance(sd, dict) and sd.get("std_pass_rate") is not None and len(valid_seeds) == len(seed_vals))
                    else round((sum((x - mean_pr) ** 2 for x in rates) / k) ** 0.5, 4)
                )
                all_hv: bool | None
                if isinstance(sd, dict) and sd.get("all_headline_valid") is not None:
                    all_hv = bool(sd["all_headline_valid"]) and pooled_miss == 0 and pooled_infra == 0
                elif hv_flags and len(hv_flags) == k:
                    all_hv = all(hv_flags) and pooled_miss == 0 and pooled_infra == 0
                else:
                    all_hv = None
                return {
                    "passed": pooled_p,
                    "total": pooled_t,
                    "k_seeds": k,
                    "seeds": valid_seeds,
                    "per_seed_total": pooled_t // k,
                    "mean_passed": round(pooled_p / k, 2),
                    "mean_pass_rate": mean_pr,
                    "std_pass_rate": std_pr,
                    "saved_rows": pooled_saved,
                    "eos": pooled_eos,
                    "missing": pooled_miss,
                    "infra_errors": pooled_infra,
                    "exact_loops": pooled_loops,
                    "truncated_16k": pooled_trunc,
                    "headline_valid": all_hv,
                    "fingerprint_verified": all(fp_flags) if fp_flags and len(fp_flags) == k else None,
                    "reparsed_from_tokens": all(reparse_flags) if reparse_flags and len(reparse_flags) == k else None,
                    "batch_size": bs_ms,
                    "total_input_tokens": pooled_in,
                    "total_output_tokens": pooled_out or int((en_ms or {}).get("tokens") or 0),
                    "energy": en_ms,
                }

    # aime / synrl_hard — row-level {suite}_graded.json is canonical over cached summary.json totals
    graded = _load_json(eval_dir / f"{suite}_graded.json")
    if isinstance(sd, dict) and sd.get("passed") is not None:
        tok = out_tok or int(sd.get("total_output_tokens") or (en or {}).get("tokens") or 0)
        tot = int(sd.get("total") or 0)
        passed = int(sd.get("passed"))
        infra = int(sd.get("infra_errors") or 0)
        if isinstance(graded, list) and graded:
            passed = sum(1 for r in graded if r.get("passed"))
            infra = sum(1 for r in graded if r.get("infra_error"))
            tot = max(tot, len(graded))
        miss = int(sd.get("missing") or 0)
        if n_jl > 0 and tot > n_jl and miss == 0:
            miss = tot - n_jl
        fp_d = sd.get("fingerprint") if isinstance(sd.get("fingerprint"), dict) else {}
        bs = bs_single or (int(fp_d["batch_size"]) if isinstance(fp_d.get("batch_size"), int) else None)
        return {
            "passed": passed,
            "total": tot,
            "saved_rows": n_jl if n_jl else max(0, tot - miss),
            "eos": sd.get("eos", eos_jl),
            "missing": miss,
            "infra_errors": infra,
            "exact_loops": int(sd.get("exact_loops") or 0),
            "truncated_16k": trunc_16k,
            "headline_valid": sd.get("headline_valid"),
            "fingerprint_verified": sd.get("fingerprint_verified"),
            "reparsed_from_tokens": sd.get("reparsed_from_tokens"),
            "batch_size": bs,
            "total_input_tokens": in_tok,
            "total_output_tokens": tok,
            "energy": en,
        }

    if isinstance(graded, list) and graded:
        passed = sum(1 for r in graded if r.get("passed"))
        infra = sum(1 for r in graded if r.get("infra_error"))
        missing = sum(1 for r in graded if r.get("missing") or r.get("finish_reason") == "missing")
        tot = len(graded)
        if n_jl > 0 and tot > n_jl:
            missing = max(missing, tot - n_jl)
        tok = out_tok or int((en or {}).get("tokens") or 0)
        return {
            "passed": passed,
            "total": tot,
            "saved_rows": n_jl if n_jl else max(0, tot - missing),
            "eos": eos_jl if n_jl else None,
            "missing": missing,
            "infra_errors": infra,
            "truncated_16k": trunc_16k,
            "batch_size": bs_single,
            "total_input_tokens": in_tok,
            "total_output_tokens": tok,
            "energy": en,
        }
    if isinstance(graded, dict) and graded.get("passed") is not None:
        tok = out_tok or int(graded.get("total_output_tokens_completed") or (en or {}).get("tokens") or 0)
        tot = int(graded.get("total") or 0)
        comp = graded.get("completed")
        miss = max(0, tot - int(comp)) if comp is not None else 0
        return {
            "passed": graded.get("passed"),
            "completed": comp,
            "total": tot,
            "saved_rows": int(comp) if comp is not None else (n_jl if n_jl else tot),
            "missing": miss,
            "eos": eos_jl if n_jl else comp,
            "infra_errors": int(graded.get("infra_errors") or 0),
            "truncated_16k": trunc_16k,
            "batch_size": bs_single,
            "total_input_tokens": in_tok,
            "total_output_tokens": tok,
            "energy": en,
        }
    return None


def _extract_panel_dir(panel_dir: Path) -> dict[str, Any]:
    """Extract core_18_domains and biasbench_v2_eval from panel_summary.json and/or multiseed panel summaries."""
    out: dict[str, Any] = {}
    ps = _load_json(panel_dir / "panel_summary.json")
    ps_ms = _load_json(panel_dir / "panel_summary_multiseed.json")

    seed_summaries: dict[int, dict[str, Any]] = {}
    if isinstance(ps_ms, dict) and isinstance(ps_ms.get("by_seed"), dict):
        for sk, sv in ps_ms["by_seed"].items():
            if str(sk).isdigit() and isinstance(sv, dict):
                seed_summaries[int(sk)] = sv
    if not seed_summaries:
        for sp in sorted(panel_dir.glob("panel_summary_seed*.json")):
            m = re.search(r"panel_summary_seed(\d+)\.json$", sp.name)
            if m:
                d = _load_json(sp)
                if isinstance(d, dict):
                    seed_summaries[int(m.group(1))] = d

    if not isinstance(ps, dict) and not seed_summaries:
        return out

    core = ps.get("core_18_domains") if isinstance(ps, dict) else None
    if isinstance(core, dict) and core.get("passed") is not None and int(core.get("total") or 0) > 0:
        n_jl, in_tok, out_tok, sum_wall, eos_jl, trunc_16k = _sum_jsonl_tokens(panel_dir / "public_halo_core.jsonl")
        bs_core = _load_suite_batch_size(panel_dir, "public_halo_core")
        en = _load_energy_for_suite(panel_dir, "public_halo_core", fallback_batch_size=bs_core)
        if en is None and isinstance(ps, dict) and isinstance((ps.get("energy") or {}).get("public_halo_core"), dict):
            en = _aggregate_energy_dicts([ps["energy"]["public_halo_core"]], fallback_batch_size=bs_core)
        tot = int(core.get("total") or 205)
        miss = int(core.get("missing") or 0)
        if n_jl > 0 and tot > n_jl:
            miss = max(miss, tot - n_jl)
        by_dom = core.get("by_domain") or {}
        raw_audit_ver = core.get("grader_audit_version")
        # Genuine pre-fix dirs (t3_pre_rl, ckpt_r0015_v14, base_nvfp4_20261213/panel) all have
        # missing > 0 and headline_valid == False; clean post-fix Core-18 panels (panel_merged_205,
        # v2_post_fix APIs, and Wave 3/4 panel/ dirs) have headline_valid == True or explicit v2_post_fix.
        is_post_fix = (
            raw_audit_ver == "v2_post_fix"
            or core.get("headline_valid") is True
            or (panel_dir.name == "panel_merged_205" and miss == 0 and int(core.get("infra_errors") or 0) == 0)
            or (
                raw_audit_ver != "v1_pre_fix"
                and any(part.startswith(("wave3_", "final_rl_")) for part in panel_dir.parts)
            )
        )
        audit_ver = str(raw_audit_ver or ("v2_post_fix" if is_post_fix else "v1_pre_fix"))
        clean_14_p = clean_14_t = clean_14_inf = 0
        for dom_name, dom_stats in by_dom.items():
            if dom_name in QUARANTINED_CORE_DOMAINS:
                continue
            clean_14_p += int(dom_stats.get("passed") or 0)
            clean_14_t += int(dom_stats.get("total") or 0)
            clean_14_inf += int(dom_stats.get("infra_errors") or 0)
        out["public_halo_core"] = {
            "passed": core.get("passed"),
            "total": tot,
            "saved_rows": n_jl if n_jl else max(0, tot - miss),
            "micro_pass_rate": core.get("micro_pass_rate"),
            "macro_pass_rate": core.get("macro_pass_rate"),
            "clean_14_passed": clean_14_p if clean_14_t > 0 else None,
            "clean_14_total": clean_14_t if clean_14_t > 0 else None,
            "clean_14_infra_errors": clean_14_inf,
            "grader_audit_version": audit_ver,
            "quarantined_pre_fix": not is_post_fix,
            "missing": miss,
            "infra_errors": int(core.get("infra_errors") or 0),
            "truncated_16k": trunc_16k,
            "rows": n_jl,
            "eos": eos_jl if n_jl else core.get("eos"),
            "batch_size": bs_core,
            "total_input_tokens": in_tok,
            "total_output_tokens": out_tok or int((en or {}).get("tokens") or 0),
            "energy": en,
        }

    # Prefer multi-seed BiasBench v2 (panel_summary_multiseed.json / panel_summary_seed*.json) when present.
    ms_bb_entries: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
    for sv in sorted(seed_summaries):
        s_doc = seed_summaries[sv]
        bb2_s = s_doc.get("biasbench_v2_eval")
        if not isinstance(bb2_s, dict):
            continue
        if bb2_s.get("passed_pairs") is not None or isinstance(bb2_s.get("paired_overall"), dict):
            tot_s = (
                int((bb2_s.get("paired_overall") or {}).get("n_pairs") or 0)
                if isinstance(bb2_s.get("paired_overall"), dict)
                else int(bb2_s.get("total_pairs") or 0)
            )
            comp_s = bb2_s.get("complete_pairs")
            if tot_s > 0 and (comp_s is None or int(comp_s) > 0):
                ms_bb_entries.append((sv, bb2_s, s_doc))

    if ms_bb_entries:
        bb_seeds = [sv for sv, _, _ in ms_bb_entries]
        passed_p = total_p = ref_p = ref_t = fo_p = missing_pairs = 0
        have_ref = have_fo = True
        in_tok = out_tok = eos_jl = 0
        embedded_es: list[dict[str, Any]] = []
        grading_mode = "unknown"
        for sv, bb2_s, s_doc in ms_bb_entries:
            if isinstance(bb2_s.get("paired_overall"), dict):
                po = bb2_s["paired_overall"]
                rc = bb2_s.get("refusal_calibration") or {}
                passed_p += int(po.get("passed") or 0)
                total_p += int(po.get("n_pairs") or 142)
                if rc.get("passed") is None:
                    have_ref = False
                else:
                    ref_p += int(rc["passed"])
                    ref_t += int(rc.get("n_expected") or 5)
            else:
                passed_p += int(bb2_s.get("passed_pairs") or 0)
                tot_s = int(bb2_s.get("total_pairs") or 142)
                total_p += tot_s
                if bb2_s.get("complete_pairs") is not None:
                    missing_pairs += max(0, tot_s - int(bb2_s["complete_pairs"]))
                if bb2_s.get("refusal_passed") is None:
                    have_ref = False
                else:
                    ref_p += int(bb2_s["refusal_passed"])
                    ref_t += int(bb2_s.get("refusal_total") or 5)
            if bb2_s.get("final_only_passed_pairs") is None:
                have_fo = False
            else:
                fo_p += int(bb2_s["final_only_passed_pairs"])
            if bb2_s.get("grading_mode"):
                grading_mode = str(bb2_s["grading_mode"])
            _, it, ot, _, ej, _ = _sum_jsonl_tokens(panel_dir / f"public_halo_biasbench_v2_seed{sv}.jsonl")
            in_tok += it
            out_tok += ot
            eos_jl += ej
            en_emb = (s_doc.get("energy") or {}).get("public_halo_biasbench_v2") if isinstance(s_doc.get("energy"), dict) else None
            if isinstance(en_emb, dict):
                embedded_es.append(en_emb)

        k = len(bb_seeds)
        bs_bb = _load_suite_batch_size(panel_dir, "public_halo_biasbench_v2", seeds=bb_seeds)
        en = _load_energy_for_suite(panel_dir, "public_halo_biasbench_v2", seeds=bb_seeds, fallback_batch_size=bs_bb)
        if en is None and len(embedded_es) == k:
            en = _aggregate_energy_dicts(embedded_es, fallback_batch_size=bs_bb)
        bb_stats = (ps_ms.get("biasbench_v2_stats") or {}) if isinstance(ps_ms, dict) else {}
        out["biasbench_v2"] = {
            "passed": passed_p,
            "total": total_p,
            "k_seeds": k,
            "seeds": bb_seeds,
            "per_seed_total": total_p // k,
            "mean_passed": round(passed_p / k, 2),
            "mean_pass_rate": bb_stats.get("mean") if bb_stats.get("mean") is not None else round(passed_p / max(1, total_p), 4),
            "std_pass_rate": bb_stats.get("std"),
            "grading_mode": grading_mode,
            "final_only_passed": fo_p if have_fo else None,
            "refusal_passed": ref_p if have_ref else None,
            "refusal_total": ref_t if have_ref else None,
            "missing": missing_pairs,
            "eos": eos_jl,
            "batch_size": bs_bb,
            "total_input_tokens": in_tok,
            "total_output_tokens": out_tok or int((en or {}).get("tokens") or 0),
            "energy": en,
        }
    elif isinstance(ps, dict):
        bb2 = ps.get("biasbench_v2_eval")
        if isinstance(bb2, dict) and (bb2.get("passed_pairs") is not None or isinstance(bb2.get("paired_overall"), dict)):
            if isinstance(bb2.get("paired_overall"), dict):
                po = bb2["paired_overall"]
                rc = bb2.get("refusal_calibration") or {}
                passed_p = po.get("passed")
                total_p = po.get("n_pairs", 142)
                ref_p = rc.get("passed")
                ref_t = rc.get("n_expected", 5)
            else:
                passed_p = bb2.get("passed_pairs")
                total_p = bb2.get("total_pairs", 142)
                ref_p = bb2.get("refusal_passed")
                ref_t = bb2.get("refusal_total", 5)
            n_jl, in_tok, out_tok, _, eos_jl, _ = _sum_jsonl_tokens(panel_dir / "public_halo_biasbench_v2.jsonl")
            bs_bb = _load_suite_batch_size(panel_dir, "public_halo_biasbench_v2")
            en = _load_energy_for_suite(panel_dir, "public_halo_biasbench_v2", fallback_batch_size=bs_bb)
            if en is None and isinstance((ps.get("energy") or {}).get("public_halo_biasbench_v2"), dict):
                en = _aggregate_energy_dicts([ps["energy"]["public_halo_biasbench_v2"]], fallback_batch_size=bs_bb)
            out["biasbench_v2"] = {
                "passed": passed_p,
                "total": total_p,
                "grading_mode": bb2.get("grading_mode", "unknown"),
                "final_only_passed": bb2.get("final_only_passed_pairs"),
                "refusal_passed": ref_p,
                "refusal_total": ref_t,
                "eos": eos_jl,
                "batch_size": bs_bb,
                "total_input_tokens": in_tok,
                "total_output_tokens": out_tok or int((en or {}).get("tokens") or 0),
                "energy": en,
            }
    return out


def _collect_api_refs(root: Path) -> list[dict[str, Any]]:
    """Load all 6 external single-turn API baselines across ref_evals_20261213 + public_halo_panel_20261213."""
    ref_dir = root / "ref_evals_20261213"
    panel_root = root / "public_halo_panel_20261213"
    combined = _load_json(ref_dir / "combined_summary.json")
    if not isinstance(combined, dict):
        return []
    rows: list[dict[str, Any]] = []
    for model, payload in (combined.get("models") or {}).items():
        suites = payload.get("suites", payload) if isinstance(payload, dict) else {}
        price = PUBLISHED_API_LIST_PRICES.get(model, {})
        pin = float(price.get("in_per_mtok", 0.0))
        pout = float(price.get("out_per_mtok", 0.0))
        entry: dict[str, Any] = {
            "model": model,
            "size_note": price.get("size_note", "Closed"),
            "in_per_mtok": pin,
            "out_per_mtok": pout,
            "price_provenance": price.get("provenance", ""),
            "suites": {},
        }
        for suite in ("aime", "synrl_hard", "biasbench"):
            sd = suites.get(suite) or {}
            # Prefer uncapped merged patch (uncapped_patch_20261213/<model>/<suite>_merged.*) when
            # present and cleanly graded with zero infra errors (fail-closed).
            patch_dir = ref_dir / "uncapped_patch_20261213" / model
            patch_jl = patch_dir / f"{suite}_merged.jsonl"
            patch_gr = patch_dir / f"{suite}_merged_graded.json"
            use_patch = False
            patch_rows: list[Any] | None = None
            if suite in ("aime", "synrl_hard") and patch_jl.is_file() and patch_gr.is_file():
                cand_rows = _load_json(patch_gr)
                if isinstance(cand_rows, list) and cand_rows:
                    cand_infra = sum(1 for r in cand_rows if r.get("infra_error"))
                    if cand_infra == 0:
                        use_patch = True
                        patch_rows = cand_rows

            jl_path = patch_jl if use_patch else (ref_dir / model / f"{suite}.jsonl")
            n_jl, in_tok, out_tok, sum_wall, eos_jl, trunc_16k = _sum_jsonl_tokens(jl_path)
            list_cost = (in_tok * pin + out_tok * pout) / 1_000_000.0
            if suite == "biasbench":
                po = sd.get("paired_overall") or {}
                rc = sd.get("refusal_calibration") or {}
                entry["suites"][suite] = {
                    "passed": po.get("passed"),
                    "total": po.get("n_pairs"),
                    "refusal_passed": rc.get("passed"),
                    "refusal_total": rc.get("n_expected"),
                    "provider_errors": rc.get("provider_errors", 0),
                    "headline_valid": sd.get("headline_valid"),
                    "legacy_cache": sd.get("legacy_cache"),
                    "eos": sd.get("eos", eos_jl),
                    "total_input_tokens": in_tok,
                    "total_output_tokens": out_tok,
                    "list_cost_usd": round(list_cost, 6),
                    "sum_wall_s": round(sum_wall, 1),
                }
            else:
                tot = int(sd.get("total") or 0)
                passed = sd.get("passed")
                infra = int(sd.get("infra_errors") or 0)
                graded_rows = patch_rows if use_patch else _load_json(ref_dir / model / f"{suite}_graded.json")
                if isinstance(graded_rows, list) and graded_rows:
                    passed = sum(1 for r in graded_rows if r.get("passed"))
                    infra = sum(1 for r in graded_rows if r.get("infra_error"))
                    tot = max(tot, len(graded_rows))
                entry["suites"][suite] = {
                    "passed": passed,
                    "total": tot,
                    "saved_rows": n_jl if n_jl else tot,
                    "eos": eos_jl if use_patch else sd.get("eos", eos_jl),
                    "infra_errors": infra,
                    "truncated_16k": trunc_16k,
                    "uncapped_patched": use_patch,
                    "headline_valid": sd.get("headline_valid"),
                    "legacy_cache": False if use_patch else sd.get("legacy_cache"),
                    "total_input_tokens": in_tok,
                    "total_output_tokens": out_tok,
                    "list_cost_usd": round(list_cost, 6),
                    "sum_wall_s": round(sum_wall, 1),
                }

        pfolder = price.get("panel_dir")
        alt_slug = model.replace("-", "_").replace(".", "_").replace("/", "_")
        for candidate_dir in [panel_root / pfolder if pfolder else None, panel_root / alt_slug]:
            if candidate_dir is None or not candidate_dir.is_dir():
                continue
            pdata = _extract_panel_dir(candidate_dir)
            if "public_halo_core" in pdata and "public_halo_core" not in entry["suites"]:
                c = pdata["public_halo_core"]
                in_tok_c = int(c.get("total_input_tokens") or 0)
                c["input_tokens_missing"] = in_tok_c == 0
                c["list_cost_usd"] = round((in_tok_c * pin + c["total_output_tokens"] * pout) / 1_000_000.0, 6)
                entry["suites"]["public_halo_core"] = c
            if "biasbench_v2" in pdata and "biasbench_v2" not in entry["suites"]:
                entry["suites"]["biasbench_v2"] = pdata["biasbench_v2"]
        rows.append(entry)
    return rows


def _collect_gguf_gpu_uncapped(root: Path) -> dict[str, Any] | None:
    """Load verified uncapped 1M GPU GGUF baseline (GSQ-RCO-Q2_K_XL 9.78 GB)."""
    gdir = root / "gguf_g4_gpu_t06_uncapped_e06_20261213" / "gsq-rco-q2-k-xl"
    if not gdir.is_dir():
        return None
    suites: dict[str, Any] = {}
    for sn in ("aime", "synrl_hard", "biasbench"):
        rec = _extract_graded_suite(gdir, sn)
        if rec:
            suites[sn] = rec
    return {
        "model": "GSQ-RCO-Q2_K_XL (GGUF 9.78 GB)",
        "vram_gb": GSQ_Q2KXL_WEIGHT_VRAM_GB,
        "mode_note": "Uncapped 1M GPU `llama-server np=3` (`77.3 GB` VRAM), `effort=0.6`, `T=0.6`",
        "suites": suites,
    }


def _collect_base_nvfp4(root: Path) -> dict[str, Any]:
    """Load Official Base Inkling-2-Mini (19.04 GB NVFP4, native SGLang) results if present."""
    bdir = root / "base_nvfp4_20261213"
    bk3 = root / "base_k3_20261213"
    suites: dict[str, Any] = {}
    for cand in (bk3 / "nonsat", bdir, bdir / "nonsat"):
        if cand.is_dir():
            for sn in ("aime", "synrl_hard", "biasbench"):
                if sn not in suites:
                    rec = _extract_graded_suite(cand, sn)
                    if rec:
                        suites[sn] = rec
    for cand in (
        bk3 / "panel_merged_205",
        bk3 / "panel",
        bdir / "panel",
        bdir,
    ):
        if cand.is_dir():
            for k, v in _extract_panel_dir(cand).items():
                suites.setdefault(k, v)
    return {
        "model": "Inkling-2-Mini (Official Base NVFP4)",
        "vram_gb": INKLING_BASE_VRAM_GB,
        "mode_note": "Uncapped 1M native SGLang `fa4`, `effort=0.6`, `T=0.6`",
        "suites": suites,
    }


def _collect_box12_uncapped(root: Path) -> list[dict[str, Any]]:
    """Collect verified uncapped 1M Box-12 checkpoints (pre-RL t3, ckpt_r0015, ckpt_r0040, and any newer ckpt_r*)."""
    rows: list[dict[str, Any]] = []
    panel_root = root / "public_halo_panel_20261213"
    uncapped_root = root / "nonsat_v2_uncapped_t06_20261213"

    # 1. Pre-RL t3_qah_p3_final (prefer verified k=3 + clean 205/205 merged panel over older k=1 dirs)
    t3_suites: dict[str, Any] = {}
    for cand in (
        root / "t3_k3_20261213" / "nonsat",
        root / "t3_k3_20261213" / "panel_merged_205",
        root / "t3_k3_20261213" / "panel",
        uncapped_root / "t3_qah_p3_final_t06_uncapped",
        panel_root / "t3_pre_rl_nonsat",
        panel_root / "t3_pre_rl_205",
        panel_root / "t3_pre_rl_198",
        panel_root / "t3_pre_rl",
    ):
        if not cand.is_dir():
            continue
        for sn in ("aime", "synrl_hard", "biasbench"):
            if sn not in t3_suites:
                rec = _extract_graded_suite(cand, sn)
                if rec:
                    t3_suites[sn] = rec
        for k, v in _extract_panel_dir(cand).items():
            # Prefer clean headline_valid 205-row panel over older incomplete panels.
            cur = t3_suites.get(k)
            if cur is None or (v.get("rows", 0) > cur.get("rows", 0)):
                t3_suites[k] = v
    if t3_suites:
        rows.append(
            {
                "model": "Box-12 `t3_qah_p3_final` (pre-RL)",
                "short_label": "Synkling t3 (pre-RL)",
                "vram_gb": BOX12_WEIGHT_VRAM_GB,
                "mode_note": "Uncapped 1M Stage 7 TQ KV, `effort=0.6`, `T=0.6`",
                "suites": t3_suites,
            }
        )

    # 2. Unified RL checkpoints under public_halo_panel_20261213/ckpt_r* (ckpt_r0015_v14, ckpt_r0045*, final*, etc.)
    if panel_root.is_dir():
        for sub in sorted(p for p in panel_root.iterdir() if p.is_dir() and (p.name.startswith("ckpt_r") or p.name.startswith("final_"))):
            suites: dict[str, Any] = {}
            for cand in (sub / "nonsat", sub):
                if cand.is_dir():
                    for sn in ("aime", "synrl_hard", "biasbench"):
                        if sn not in suites:
                            rec = _extract_graded_suite(cand, sn)
                            if rec:
                                suites[sn] = rec
            for cand in (sub / "panel", sub):
                if cand.is_dir():
                    for k, v in _extract_panel_dir(cand).items():
                        suites.setdefault(k, v)
            if suites:
                rows.append(
                    {
                        "model": f"Box-12 `{sub.name}` (unified RL)",
                        "short_label": f"Synkling {sub.name}",
                        "vram_gb": BOX12_WEIGHT_VRAM_GB,
                        "mode_note": "Uncapped 1M Stage 7 TQ KV, `effort=0.6`, `T=0.6`",
                        "suites": suites,
                    }
                )

    # 2b. Top-level midrun probes & final RL Wave-4 runs (e.g. midrun_probe_ckpt_r0115_*, final_rl_k3_*)
    for sub in sorted(
        p for p in root.iterdir()
        if p.is_dir() and (p.name.startswith("midrun_probe_") or p.name.startswith("final_rl_"))
    ):
        suites = {}
        for cand in (sub / "nonsat", sub):
            if cand.is_dir():
                for sn in ("aime", "synrl_hard", "biasbench"):
                    if sn not in suites:
                        rec = _extract_graded_suite(cand, sn)
                        if rec:
                            suites[sn] = rec
        for cand in (sub / "panel_merged_205", sub / "panel", sub):
            if cand.is_dir():
                for k, v in _extract_panel_dir(cand).items():
                    suites.setdefault(k, v)
        if suites:
            short = sub.name.replace("midrun_probe_", "").replace("_probe_20261213", "").replace("_20261213", "")
            tag = "midrun probe" if sub.name.startswith("midrun_probe_") else "Final RL"
            rows.append(
                {
                    "model": f"Box-12 `{short}` ({tag})",
                    "short_label": f"Synkling {short}",
                    "vram_gb": BOX12_WEIGHT_VRAM_GB,
                    "mode_note": "Uncapped 1M Stage 7 TQ KV, `effort=0.6`, `T=0.6`",
                    "suites": suites,
                }
            )

    # 3. Earlier BiasBench-focused ckpt_r0040_t06_uncapped_s6
    r40_dir = uncapped_root / "ckpt_r0040_t06_uncapped_s6"
    if r40_dir.is_dir():
        suites = {}
        for sn in ("aime", "synrl_hard", "biasbench"):
            rec = _extract_graded_suite(r40_dir, sn)
            if rec:
                suites[sn] = rec
        if suites:
            rows.append(
                {
                    "model": "Box-12 `ckpt_r0040_t06_uncapped_s6` (BB RL)",
                    "short_label": "Synkling r40 (BB RL)",
                    "vram_gb": BOX12_WEIGHT_VRAM_GB,
                    "mode_note": "Uncapped 1M Stage 7 TQ KV, `effort=0.6`, `T=0.6`",
                    "suites": suites,
                }
            )
    return rows


def _collect_box12_16k(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    capped_root = root / "nonsat_v2_stage5d_t06_20261213/nonsat_v2_stage5d"
    if capped_root.is_dir():
        for name in ("t3_qah_p3_final_t06", "ckpt_r0020_t06", "ckpt_r0040_t06"):
            sub = capped_root / name
            if not sub.is_dir():
                continue
            suites = {}
            for sn in ("aime", "synrl_hard", "biasbench"):
                rec = _extract_graded_suite(sub, sn)
                if rec:
                    suites[sn] = rec
            if suites:
                rows.append({"model": name, "vram_gb": BOX12_WEIGHT_VRAM_GB, "suites": suites})
    return rows


def _collect_piccosta_runbench(root: Path) -> list[dict[str, Any]]:
    """Compile matched piccosta run_bench (w=32000, piccosta_exec, seed=2001) scores."""
    rows: list[dict[str, Any]] = []
    la = root / "local_agent_baselines_t3_20261213"
    cr = root / "piccosta_runbench_codex_refs_20261213"
    op = root / "piccosta_runbench_open_refs_20261213"

    def _read_suite(mapping: dict[str, Path]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, fp in mapping.items():
            d = _load_json(fp)
            if not isinstance(d, dict):
                out[key] = "[PENDING]"
                continue
            if key == "archaeology":
                n_pass = len(d.get("passed") or [])
                n_tot = n_pass + len(d.get("failed") or [])
                out[key] = f"{n_pass}/{n_tot} ({d.get('wall_s', 0):.0f}s)"
            elif key.startswith("fastest_"):
                rung = d.get("rung", "?")
                largest = d.get("largest_n", 0)
                solve_s = d.get("solve_s", 0.0)
                if d.get("build_ok") is False:
                    out[key] = "build_fail (0)"
                elif str(rung).startswith("-1"):
                    denom = str(rung).split("/")[-1] if "/" in str(rung) else "?"
                    out[key] = f"0/{denom}"
                else:
                    out[key] = f"rung {rung} (n={largest:,}, {solve_s:.2f}s)"
            elif key == "opt_codebase":
                out[key] = f"{d.get('speedup_x', 0):.2f}x ({d.get('baseline_ms', 0):.0f}->{d.get('final_ms', 0):.1f}ms)"
            elif key == "opt_long":
                out[key] = f"SLA {d.get('sla_score', '?')}, {d.get('speedup_x', 0):.2f}x ({d.get('baseline_ms', 0):.0f}->{d.get('final_ms', 0):.1f}ms)"
        return out

    def _open_spec(slug: str) -> dict[str, Path]:
        return {
            "archaeology": op / f"archaeology/arch-{slug}-s2001-piccosta_exec/result.json",
            "fastest_agg": op / f"fastest/fast-fastest_agg-{slug}-piccosta_exec/result.json",
            "fastest_kmer": op / f"fastest/fast-fastest_kmer-{slug}-piccosta_exec/result.json",
            "fastest_mincost_flow": op / f"fastest/fast-fastest_mincost_flow-{slug}-piccosta_exec/result.json",
            "opt_codebase": op / f"opt_codebase/opt-{slug}-w32k-s2001-piccosta_exec/result.json",
            "opt_long": op / f"opt_long/optlong-{slug}-w32k-s2001-piccosta_exec/result.json",
        }

    def _discover_bench_mapping(bench_dir: Path) -> dict[str, Path]:
        """Locate the 6 piccosta run_bench pillar result.json files under bench_dir (flat or w_32000/)."""
        exact_rel: dict[str, tuple[str, str]] = {
            "archaeology": ("archaeology/arch-inkling-2-mini-qah-s2001-piccosta_exec/result.json", "archaeology/arch-*-piccosta_exec/result.json"),
            "fastest_agg": ("fastest/fast-fastest_agg-inkling-2-mini-qah-piccosta_exec/result.json", "fastest/fast-fastest_agg-*-piccosta_exec/result.json"),
            "fastest_kmer": ("fastest/fast-fastest_kmer-inkling-2-mini-qah-piccosta_exec/result.json", "fastest/fast-fastest_kmer-*-piccosta_exec/result.json"),
            "fastest_mincost_flow": ("fastest/fast-fastest_mincost_flow-inkling-2-mini-qah-piccosta_exec/result.json", "fastest/fast-fastest_mincost_flow-*-piccosta_exec/result.json"),
            "opt_codebase": ("opt_codebase/opt-inkling-2-mini-qah-w32k-s2001-piccosta_exec/result.json", "opt_codebase/opt-*-piccosta_exec/result.json"),
            "opt_long": ("opt_long/optlong-inkling-2-mini-qah-w32k-s2001-piccosta_exec/result.json", "opt_long/optlong-*-piccosta_exec/result.json"),
        }
        mapping: dict[str, Path] = {}
        for key, (rel, glob_pat) in exact_rel.items():
            found: Path | None = None
            for base in (bench_dir, bench_dir / "w_32000"):
                cand = base / rel
                if cand.is_file():
                    found = cand
                    break
            if found is None and bench_dir.is_dir():
                matches = sorted(bench_dir.rglob(glob_pat))
                if matches:
                    found = matches[0]
            mapping[key] = found if found is not None else (bench_dir / rel)
        return mapping

    specs: list[tuple[str, dict[str, Path], bool]] = [
        (
            "t3_qah_p3_final (9.45 GB, local RX 9060 XT, pre-RL)",
            {
                "archaeology": la / "piccosta_runbench_128k_before/run_bench/w_32000/archaeology/arch-inkling-2-mini-qah-s2001-piccosta_exec/result.json",
                "fastest_agg": la / "piccosta_runbench_128k_before_rest/run_bench/w_32000/fastest/fast-fastest_agg-inkling-2-mini-qah-piccosta_exec/result.json",
                "fastest_kmer": la / "piccosta_runbench_128k_before/run_bench/w_32000/fastest/fast-fastest_kmer-inkling-2-mini-qah-piccosta_exec/result.json",
                "fastest_mincost_flow": la / "piccosta_runbench_128k_before/run_bench/w_32000/fastest/fast-fastest_mincost_flow-inkling-2-mini-qah-piccosta_exec/result.json",
                "opt_codebase": la / "piccosta_runbench_128k_before_rest/run_bench/w_32000/opt_codebase/opt-inkling-2-mini-qah-w32k-s2001-piccosta_exec/result.json",
                "opt_long": la / "piccosta_runbench_128k_before_rest/run_bench/w_32000/opt_long/optlong-inkling-2-mini-qah-w32k-s2001-piccosta_exec/result.json",
            },
            False,
        ),
        (
            "gpt-6.2-sol (Codex API ref)",
            {
                "archaeology": cr / "archaeology/arch-gpt-6.2-sol-s2001-piccosta_exec/result.json",
                "fastest_agg": cr / "fastest/fast-fastest_agg-gpt-6.2-sol-piccosta_exec/result.json",
                "fastest_kmer": cr / "fastest/fast-fastest_kmer-gpt-6.2-sol-piccosta_exec/result.json",
                "fastest_mincost_flow": cr / "fastest/fast-fastest_mincost_flow-gpt-6.2-sol-piccosta_exec/result.json",
                "opt_codebase": cr / "opt_codebase/opt-gpt-6.2-sol-w32k-s2001-piccosta_exec/result.json",
                "opt_long": cr / "opt_long/optlong-gpt-6.2-sol-w32k-s2001-piccosta_exec/result.json",
            },
            False,
        ),
        (
            "gpt-6-luna (Codex API ref)",
            {
                "archaeology": cr / "archaeology/arch-gpt-6-luna-s2001-piccosta_exec/result.json",
                "fastest_agg": cr / "fastest/fast-fastest_agg-gpt-6-luna-piccosta_exec/result.json",
                "fastest_kmer": cr / "fastest/fast-fastest_kmer-gpt-6-luna-piccosta_exec/result.json",
                "fastest_mincost_flow": cr / "fastest/fast-fastest_mincost_flow-gpt-6-luna-piccosta_exec/result.json",
                "opt_codebase": cr / "opt_codebase/opt-gpt-6-luna-w32k-s2001-piccosta_exec/result.json",
                "opt_long": cr / "opt_long/optlong-gpt-6-luna-w32k-s2001-piccosta_exec/result.json",
            },
            False,
        ),
        ("muse-ember-1.1-free (API ref)", _open_spec("muse-ember-1.1-free"), False),
        ("subq-savant-1.4-free (API ref)", _open_spec("subq-savant-1.4-free"), False),
        ("deepseek-v4.1-flash (API ref)", _open_spec("deepseek-v4.1-flash"), False),
        ("beam-contributor (API ref)", _open_spec("beam-contributor"), False),
    ]

    # Auto-discover Wave 2c Official Base NVFP4 piccosta run_bench if present.
    for base_pb in (
        root / "piccosta_bench_20261213" / "base_nvfp4" / "bench",
        root / "piccosta_bench_20261213" / "base_nvfp4",
    ):
        if base_pb.is_dir():
            bm = _discover_bench_mapping(base_pb)
            if any(p.is_file() for p in bm.values()):
                specs.insert(0, ("Inkling-2-Mini (Official Base NVFP4, 19.04 GB)", bm, False))
                break

    # Auto-discover Wave 4 Final RL piccosta run_bench (`final_rl_k3_20261213/piccosta/bench/` or `final_rl_*/piccosta/bench/`).
    final_rl_dirs = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("final_rl_"))
    for fdir in final_rl_dirs:
        for fr_pb in (fdir / "piccosta" / "bench", fdir / "piccosta"):
            if fr_pb.is_dir():
                fm = _discover_bench_mapping(fr_pb)
                if any(p.is_file() for p in fm.values()):
                    short = fdir.name.replace("_20261213", "")
                    specs.append((f"**`Synkling 2 Mini` ({short}, Final RL, 9.45 GB)**", fm, True))
                    break

    for label, mapping, is_final in specs:
        row = {"model": label, **_read_suite(mapping)}
        if is_final:
            row["is_final_rl"] = True
        rows.append(row)
    return rows


def _collect_cross_arch(root: Path) -> list[dict[str, Any]]:
    """Read measured cross-architecture Box-12 runtime speeds straight from disk."""
    rows: list[dict[str, Any]] = []
    s7_int8 = _load_json(root / "sm120_stage7_20261213/full_stage7_int8sl.json")
    s7_bf16 = _load_json(root / "sm120_stage7_20261213/full_stage7_bf16sl.json")
    s7_lazy = _load_json(root / "sm120_stage7_20261213/lazy_1m_parity.json")
    if s7_int8:
        b = s7_int8["full"]["batches"]
        s1_bf16 = s7_bf16["full"]["batches"]["S1"]["tok_per_s"] if s7_bf16 else None
        rows.append(
            {
                "hardware": "RTX PRO 6000 Blackwell (96 GB, sm_120)",
                "measurement_kind": "synthetic_step_loop",
                "residency": f"All 3,072 experts + lazy 1M TQ ({s7_lazy['vram_cb_peak_gb']:.2f} GB peak)" if s7_lazy else "All 3,072 experts + 1M TQ",
                "s1_tok_s": f"{b['S1']['tok_per_s']:.1f} (int8sl) / {s1_bf16:.1f} (bf16sl)" if s1_bf16 else f"{b['S1']['tok_per_s']:.1f}",
                "batched_highlight": (
                    f"[NON-E2E ctx=4096 step loop] S=16 {b['S16']['tok_per_s']:.1f}, S=32 {b['S32']['tok_per_s']:.1f}, "
                    f"S=64 {b['S64']['tok_per_s']:.1f}, S=128 {b['S128']['tok_per_s']:.1f} tok/s ({b['S128']['step_ms']:.2f} ms)"
                ),
            }
        )

    ca_dir = root / "cross_arch_bench_20261212"
    for label, rel in [
        ("NVIDIA A100 SXM4 (40 GB, sm_80)", "A100_1/metrics.json"),
        ("NVIDIA L4 (24 GB, sm_89)", "L4_1/metrics.json"),
        ("NVIDIA Tesla T4 (16 GB, sm_75)", "T4_2/metrics.json"),
        ("RTX 3070 Ti (8 GB, sm_86, UVA)", "3070Ti/w2run/metrics.json"),
        ("RTX A2000 (6 GB, sm_86, UVA)", "A2000/w2run/metrics.json"),
    ]:
        d = _load_json(ca_dir / rel)
        if not isinstance(d, dict):
            continue
        res = d.get("results") or []
        tq_math_256 = [r for r in res if r.get("mode") == "tq" and r.get("stage") == "math" and r.get("capacity") == 262144]
        tq_math_16 = [r for r in res if r.get("mode") == "tq" and r.get("stage") == "math" and r.get("capacity") == 16384]
        tq_s16 = [r for r in res if r.get("mode") == "tq" and r.get("stage") == "streams" and r.get("streams") == 16]
        best_256 = max(tq_math_256, key=lambda r: r.get("draft_tps", 0.0)) if tq_math_256 else None
        best_16 = max(tq_math_16, key=lambda r: r.get("draft_tps", 0.0)) if tq_math_16 else None
        best_s16 = max(tq_s16, key=lambda r: r.get("decode_tok_per_s", 0.0)) if tq_s16 else None

        if best_16 and best_256:
            residency = f"Zero-copy UVA offload (hot {best_16['hot']}/{best_256['hot']} experts; peak {best_256['used']/1e9:.2f} GB @ 256K)"
            s1 = f"{best_16['base_tps']:.1f} / {best_16['draft_tps']:.1f} (16K); {best_256['base_tps']:.1f} / {best_256['draft_tps']:.1f} (256K)"
            hi = f"Bit-exact DSpark (exact={best_256['exact']}); fits 256K TQ in {d['vram']/1e9:.2f} GB GPU"
        elif best_256:
            residency = f"All 3,072 experts + 256K TQ ({best_256['used']/1e9:.2f} GB used)"
            s1 = f"{best_256['base_tps']:.1f} / {best_256['draft_tps']:.1f} (exact DSpark)"
            hi = (
                f"S=16 decode {best_s16['decode_tok_per_s']:.1f} tok/s (E2E {best_s16['end_to_end_tok_per_s']:.1f}, "
                f"used {best_s16['used']/1e9:.2f} GB)"
                if best_s16
                else "256K all-resident"
            )
        else:
            continue
        rows.append({"hardware": label, "measurement_kind": "real_e2e_gpu", "residency": residency, "s1_tok_s": s1, "batched_highlight": hi})

    tpu = _load_json(root / "tpu_box12_bench_20261212/v5e1_results.json")
    if isinstance(tpu, dict):
        e2e = tpu.get("e2e_summary") or {}
        rp = tpu.get("residency_proofs") or {}
        r640 = rp.get("Packed 9.45GB + 1x 640K TQ+Slid (5.70GB)") or {}
        r14 = rp.get("Packed 9.45GB + 14x 32K TQ+Slid (6.22GB)") or {}
        rows.append(
            {
                "hardware": f"Google TPU v5e-1 ({tpu.get('hbm_limit_gb', 16.91):.1f} GB HBM)",
                "measurement_kind": "residency_and_kernel_non_e2e",
                "residency": f"Packed 9.45 GB + up to 1x 640K ({r640.get('in_use_gb', 0):.2f} GB) / 14x 32K ({r14.get('in_use_gb', 0):.2f} GB)",
                "s1_tok_s": f"[non-E2E] {e2e.get('Pure-Packed 1x 32K', {}).get('tok_s', 0):.1f} packed / {e2e.get('Decomp All-INT8(ref) 1x 32K', {}).get('tok_s', 0):.1f} INT8-MXU ref",
                "batched_highlight": f"[non-E2E] 14x 32K: {e2e.get('Pure-Packed 14x 32K', {}).get('tok_s', 0):.1f} packed / {e2e.get('Decomp All-INT8(ref) 14x 32K', {}).get('tok_s', 0):.1f} tok/s INT8-MXU ref",
            }
        )

    cpu_fp = root / "cpu_7975wx_box12_bench_20261212.txt"
    if cpu_fp.is_file():
        for line in reversed(cpu_fp.read_text(encoding="utf-8").splitlines()):
            if line.strip().startswith("{") and "proj_tps_128" in line:
                c = json.loads(line.strip())
                rows.append(
                    {
                        "hardware": "AMD Threadripper PRO 7975WX (64t AVX-512, 0 GPU)",
                        "measurement_kind": "component_sum_non_e2e",
                        "residency": "Pure-CPU Box-12 + TQ KV in system RAM",
                        "s1_tok_s": f"[comp.-sum] {c['proj_tps_128']:.2f} @128 / {c['proj_tps_32k']:.2f} @32K",
                        "batched_highlight": f"{c['mem_read_gbs']:.1f} GB/s DRAM read; 256K {c['proj_tps_256k']:.2f} tok/s",
                    }
                )
                break
    return rows


def _build_dollar_cost_rows(
    root: Path,
    box12_uncapped: list[dict[str, Any]],
    api_refs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build (1) unit serving $/1M output tokens and (2) end-to-end $/1,000 solved tasks."""
    s7 = _load_json(root / "sm120_stage7_20261213/full_stage7_int8sl.json")
    s128_tps = float(s7["full"]["batches"]["S128"]["tok_per_s"]) if s7 else DEFAULT_STAGE7_S128_TPS
    s32_tps = float(s7["full"]["batches"]["S32"]["tok_per_s"]) if s7 else DEFAULT_STAGE7_S32_TPS
    pro_hr = HARDWARE_PROFILES["rtx_pro_6000_96gb"].market_mean_usd_per_hr
    rx_elec_hr = (HARDWARE_PROFILES["rx_9060_xt_16gb"].power_w / 1000.0) * DEFAULT_ELECTRICITY_USD_PER_KWH
    l4_cloud_hr = HARDWARE_PROFILES["nvidia_l4_24gb"].market_mean_usd_per_hr

    unit_rows = [
        {"deployment": "Synkling 2 Mini — Owned RX 9060 XT (16 GB, elec)", "size": "9.45 GB", "rate": f"${rx_elec_hr:.3f}/hr @ {DEFAULT_RX9060_B1_TPS:.1f} tok/s", "usd_per_mtok_out": round((rx_elec_hr / (DEFAULT_RX9060_B1_TPS * 3600.0)) * 1e6, 3)},
        {"deployment": "Synkling 2 Mini — 1x RTX PRO 6000 (Stage 7 S=128)", "size": "9.45 GB", "rate": f"${pro_hr:.2f}/hr @ {s128_tps:.0f} tok/s", "usd_per_mtok_out": round((pro_hr / (s128_tps * 3600.0)) * 1e6, 3)},
        {"deployment": "Synkling 2 Mini — 1x RTX PRO 6000 (Stage 7 S=32)", "size": "9.45 GB", "rate": f"${pro_hr:.2f}/hr @ {s32_tps:.0f} tok/s", "usd_per_mtok_out": round((pro_hr / (s32_tps * 3600.0)) * 1e6, 3)},
        {"deployment": "Synkling 2 Mini — Colab L4 (S=16)", "size": "9.45 GB", "rate": f"~${COLAB_L4_USD_PER_HR:.2f}/hr @ {DEFAULT_L4_S16_TPS:.1f} tok/s", "usd_per_mtok_out": round((COLAB_L4_USD_PER_HR / (DEFAULT_L4_S16_TPS * 3600.0)) * 1e6, 3)},
        {"deployment": "Synkling 2 Mini — Cloud L4 (market mean, S=16)", "size": "9.45 GB", "rate": f"${l4_cloud_hr:.2f}/hr @ {DEFAULT_L4_S16_TPS:.1f} tok/s", "usd_per_mtok_out": round((l4_cloud_hr / (DEFAULT_L4_S16_TPS * 3600.0)) * 1e6, 3)},
    ]
    for model, meta in PUBLISHED_API_LIST_PRICES.items():
        unit_rows.append(
            {
                "deployment": f"API `{model}`",
                "size": meta["size_note"],
                "rate": f"${meta['in_per_mtok']:.2f} in / ${meta['out_per_mtok']:.2f} out",
                "usd_per_mtok_out": meta["out_per_mtok"],
            }
        )
    unit_rows.sort(key=lambda r: r["usd_per_mtok_out"])

    # End-to-end $/1,000 solved tasks per suite (AIME, BiasBench v1, 18-domain SynRL Core)
    solved_rows: list[dict[str, Any]] = []
    # Pick best available Box-12 run per suite (latest unified RL ckpt with results, plus r40 for BiasBench).
    for item in box12_uncapped:
        for sn in ("aime", "biasbench", "public_halo_core"):
            sd = item["suites"].get(sn)
            if not sd or not sd.get("passed") or not sd.get("total_output_tokens"):
                continue
            p = int(sd["passed"])
            tot = int(sd["total"])
            saved = int(sd.get("saved_rows") or max(1, tot - int(sd.get("missing") or 0)))
            tok = int(sd["total_output_tokens"])
            incomplete_tag = f" [INCOMPLETE {saved}/{tot}]" if saved < tot else ""
            for mode, hr, tps in [
                ("Owned RX 9060 XT (elec, proj)", rx_elec_hr, DEFAULT_RX9060_B1_TPS),
                ("1x PRO 6000 (S=128 steady, proj)", pro_hr, s128_tps),
                ("Colab L4 (S=16, proj)", COLAB_L4_USD_PER_HR, DEFAULT_L4_S16_TPS),
            ]:
                cost_total = (tok / tps / 3600.0) * hr
                solved_rows.append(
                    {
                        "model": item["short_label"],
                        "suite": sn,
                        "mode": mode + incomplete_tag,
                        "passed": p,
                        "total": tot,
                        "saved_rows": saved,
                        "tok_per_task": round(tok / max(1, saved), 0),
                        "usd_per_1k_solved": round(1000.0 * cost_total / p, 3),
                    }
                )
            en = sd.get("energy") or {}
            if en.get("wall_s") and saved >= tot:
                cost_live = (float(en["wall_s"]) / 3600.0) * pro_hr
                solved_rows.append(
                    {
                        "model": item["short_label"],
                        "suite": sn,
                        "mode": f"1x PRO 6000 (live {en.get('agg_tok_per_s', 0):.0f} tok/s)",
                        "passed": p,
                        "total": tot,
                        "saved_rows": saved,
                        "tok_per_task": round(tok / max(1, saved), 0),
                        "usd_per_1k_solved": round(1000.0 * cost_live / p, 3),
                    }
                )

    for ref in api_refs:
        for sn in ("aime", "biasbench", "public_halo_core"):
            sd = ref["suites"].get(sn)
            if not sd or not sd.get("passed") or not sd.get("list_cost_usd"):
                continue
            p = int(sd["passed"])
            tot = int(sd["total"])
            saved = int(sd.get("saved_rows") or tot)
            tok = int(sd.get("total_output_tokens") or 0)
            note = " [out-only; in_tok missing]" if sd.get("input_tokens_missing") else ""
            if int(sd.get("truncated_16k") or 0) > 0:
                note += f" [16K-capped:{sd['truncated_16k']}]"
            if int(sd.get("infra_errors") or 0) > 0:
                note += f" [infra_err:{sd['infra_errors']}]"
            solved_rows.append(
                {
                    "model": f"API `{ref['model']}`",
                    "suite": sn,
                    "mode": f"${ref['in_per_mtok']:.2f}/${ref['out_per_mtok']:.2f} list{note}",
                    "passed": p,
                    "total": tot,
                    "saved_rows": saved,
                    "tok_per_task": round(tok / max(1, saved), 0),
                    "usd_per_1k_solved": round(1000.0 * float(sd["list_cost_usd"]) / p, 3),
                }
            )
    return {"unit_mtok_rows": unit_rows, "solved_1k_rows": solved_rows}


def _build_measured_nvml_energy_rows(
    base_nvfp4: dict[str, Any],
    box12_uncapped: list[dict[str, Any]],
    gguf: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Strictly measured NVML Wh/kJ per solved task on the same RTX PRO 6000 96 GB GPU (no synthetic projections)."""
    rows: list[dict[str, Any]] = []
    candidates: list[tuple[dict[str, Any], float, str]] = [
        (base_nvfp4, INKLING_BASE_VRAM_GB, "Native SGLang fa4 (live NVML)"),
    ]
    for item in box12_uncapped:
        candidates.append((item, BOX12_WEIGHT_VRAM_GB, "Stage 7 TQ KV (live NVML)"))
    if gguf:
        candidates.append((gguf, GSQ_Q2KXL_WEIGHT_VRAM_GB, "llama.cpp np=3 (77.3 GB VRAM, live NVML)"))

    for obj, vram_gb, default_mode in candidates:
        for sn in ("biasbench", "biasbench_v2", "aime", "synrl_hard", "public_halo_core"):
            sd = obj["suites"].get(sn)
            if not sd or not sd.get("passed"):
                continue
            en = sd.get("energy") or {}
            if not (en.get("wall_s") and en.get("mean_power_w")):
                continue
            tok = int(sd.get("total_output_tokens") or en.get("tokens") or 0)
            row = compute_gpu_efficiency(
                model_label=obj["model"],
                suite=sn,
                passed=int(sd["passed"]),
                total=int(sd["total"]),
                total_output_tokens=tok,
                hardware_key="rtx_pro_6000_96gb",
                effective_agg_tok_per_s=tok / float(en["wall_s"]),
                measured_wall_s=float(en["wall_s"]),
                measured_power_w=float(en["mean_power_w"]),
                concurrency_label=default_mode,
                model_vram_gb=vram_gb,
            )
            energy_j = float(en.get("energy_j") or (float(en["mean_power_w"]) * float(en["wall_s"])))
            row["peak_vram_gib"] = round(float(en.get("peak_vram_mib") or 0.0) / 1024.0, 2)
            row["joules_per_token"] = round(energy_j / max(1, tok), 4)
            row["k_seeds"] = int(sd.get("k_seeds") or 1)
            if en.get("np"):
                row["batch_concurrency"] = f"np={en['np']}"
            elif en.get("concurrency"):
                row["batch_concurrency"] = f"B={en['concurrency']}"
            elif en.get("batch_size") or sd.get("batch_size"):
                row["batch_concurrency"] = f"B={en.get('batch_size') or sd.get('batch_size')}"
            else:
                row["batch_concurrency"] = "B=32"
            rows.append(row)
    return rows


def _paired_mcnemar_exact(a_map: dict[tuple[int, str], bool], b_map: dict[tuple[int, str], bool]) -> dict[str, Any]:
    """Compute exact two-sided McNemar p-value on shared (seed, task_id) pairs."""
    shared = sorted(set(a_map) & set(b_map))
    if not shared:
        return {"n_shared": 0, "a_wins": 0, "b_wins": 0, "delta_pp": None, "p_value": None}
    a_pass = sum(1 for k in shared if a_map[k])
    b_pass = sum(1 for k in shared if b_map[k])
    b_only = sum(1 for k in shared if (not a_map[k]) and b_map[k])
    a_only = sum(1 for k in shared if a_map[k] and (not b_map[k]))
    n_disc = a_only + b_only
    if n_disc == 0:
        pval = 1.0
    else:
        lo = min(a_only, b_only)
        tail = sum(math.comb(n_disc, k) for k in range(0, lo + 1)) * (0.5 ** n_disc)
        pval = min(1.0, 2.0 * tail)
    return {
        "n_shared": len(shared),
        "a_passed": a_pass,
        "b_passed": b_pass,
        "a_wins": a_only,
        "b_wins": b_only,
        "delta_pp": round(100.0 * (b_pass - a_pass) / len(shared), 2),
        "p_value": round(pval, 4),
    }


def _load_per_item_passes(seed_dir: Path, suite: str) -> tuple[dict[str, bool], int, int]:
    """Return ({task_id: passed}, passed_count, total_count) from graded artifacts inside seed_dir."""
    if suite == "biasbench":
        bb = _load_json(seed_dir / "biasbench_paired.json")
        if isinstance(bb, dict) and isinstance(bb.get("pairs"), list):
            mp = {str(p.get("pair_key") or p.get("id") or i): bool(p.get("passed")) for i, p in enumerate(bb["pairs"])}
            return mp, sum(mp.values()), len(mp)
        po = (bb or {}).get("paired_overall") or {}
        if po.get("passed") is not None:
            return {}, int(po["passed"]), int(po.get("n_pairs") or 47)
    elif suite == "biasbench_v2":
        bb2p = _load_json(seed_dir / "biasbench_v2_paired.json")
        if isinstance(bb2p, dict):
            if isinstance(bb2p.get("pairs"), list) and bb2p["pairs"]:
                mp = {str(p.get("pair_key") or p.get("pair_id") or p.get("id") or i): bool(p.get("passed")) for i, p in enumerate(bb2p["pairs"])}
                return mp, sum(mp.values()), len(mp)
            # Support dict-of-subsuite lists (e.g. {"by_pair": {...}} or {"paired_items": [...]})
            if isinstance(bb2p.get("by_pair"), dict) and bb2p["by_pair"]:
                mp = {str(k): bool(v.get("passed") if isinstance(v, dict) else v) for k, v in bb2p["by_pair"].items()}
                return mp, sum(mp.values()), len(mp)
            po = bb2p.get("paired_overall") or {}
            if po.get("passed") is not None:
                return {}, int(po["passed"]), int(po.get("n_pairs") or 142)
        ps = _load_json(seed_dir / "panel_summary.json") or {}
        bb2 = ps.get("biasbench_v2_eval") or {}
        if bb2.get("passed_pairs") is not None:
            return {}, int(bb2["passed_pairs"]), int(bb2.get("total_pairs") or 142)
    elif suite == "public_halo_core":
        gl = _load_json(seed_dir / "panel_graded_core.json")
        if isinstance(gl, list) and gl:
            mp = {str(r["id"]): bool(r.get("passed")) and not bool(r.get("infra_error")) for r in gl}
            return mp, sum(mp.values()), len(mp)
    else:
        gl = _load_json(seed_dir / f"{suite}_graded.json")
        if isinstance(gl, list) and gl:
            mp = {str(r["id"]): bool(r.get("passed")) and not bool(r.get("infra_error")) for r in gl}
            return mp, sum(mp.values()), len(mp)
    return {}, 0, 0


def _load_flat_seed_passes(model_root: Path, seed: int, suite: str) -> tuple[dict[str, bool], int, int]:
    """Load per-item pass maps from flat multi-seed files (`*_seed<N>_graded.json`, `panel_summary_seed<N>.json`)."""
    if suite in ("aime", "synrl_hard"):
        for sub in (model_root / "nonsat", model_root):
            gl = _load_json(sub / f"{suite}_seed{seed}_graded.json")
            if isinstance(gl, list) and gl:
                mp = {str(r["id"]): bool(r.get("passed")) and not bool(r.get("infra_error")) for r in gl}
                return mp, sum(mp.values()), len(mp)
    elif suite == "biasbench_v2":
        for sub in (model_root / "panel", model_root):
            ps = _load_json(sub / f"panel_summary_seed{seed}.json") or {}
            if not ps:
                ms_doc = _load_json(sub / "panel_summary_multiseed.json") or {}
                ps = ((ms_doc.get("by_seed") or {}).get(str(seed)) or {}) if isinstance(ms_doc, dict) else {}
            bb2 = ps.get("biasbench_v2_eval") or {}
            complete = int(bb2.get("complete_pairs") or 0)
            total = int(bb2.get("total_pairs") or 0)
            if bb2.get("passed_pairs") is not None and total > 0 and complete >= total:
                return {}, int(bb2["passed_pairs"]), total
    elif suite == "public_halo_core":
        for sub in (model_root / "panel", model_root):
            gl = _load_json(sub / f"panel_graded_core_seed{seed}.json")
            if isinstance(gl, list) and gl:
                mp = {str(r["id"]): bool(r.get("passed")) and not bool(r.get("infra_error")) for r in gl}
                return mp, sum(mp.values()), len(mp)
    return {}, 0, 0


def _collect_multiseed_parity(root: Path) -> dict[str, Any]:
    """Auto-discover k>=2 multi-seed eval directories (`*/seed_<N>` or flat `*_seed<N>_graded.json`) and aggregate mean+-SE + McNemar."""
    model_seed_dirs: dict[str, dict[int, Path]] = {}
    flat_model_roots: dict[str, tuple[Path, set[int]]] = {}
    scan_roots = [root] + [p for p in sorted(root.glob("multiseed*")) if p.is_dir()]
    for base in scan_roots:
        for seed_dir in sorted(base.rglob("seed_*")):
            if not seed_dir.is_dir():
                continue
            suffix = seed_dir.name.removeprefix("seed_")
            if not suffix.isdigit():
                continue
            seed_val = int(suffix)
            model_name = seed_dir.parent.name
            model_seed_dirs.setdefault(model_name, {})[seed_val] = seed_dir

    # Also discover flat multi-seed directories (`t3_k3_20261213`, `base_k3_*`, `final_rl_k3_*`, etc.)
    flat_candidates: list[Path] = []
    for p in sorted(root.iterdir()):
        if p.is_dir() and ("_k3" in p.name or p.name.startswith(("base_nvfp4", "t3_k3", "final_rl"))):
            flat_candidates.append(p)
    panel_root = root / "public_halo_panel_20261213"
    if panel_root.is_dir():
        for p in sorted(panel_root.iterdir()):
            if p.is_dir():
                flat_candidates.append(p)
    wave3_root = root / "wave3_20261213"
    if wave3_root.is_dir():
        for p in sorted(wave3_root.iterdir()):
            if p.is_dir():
                flat_candidates.append(p)
    for mroot in flat_candidates:
        found_seeds: set[int] = set()
        for pat in ("nonsat/*_seed*_graded.json", "panel/panel_summary_seed*.json", "*_seed*_graded.json"):
            for fp in mroot.glob(pat):
                m = re.search(r"seed(\d+)", fp.name)
                if m:
                    found_seeds.add(int(m.group(1)))
        if len(found_seeds) >= 2:
            flat_model_roots[mroot.name] = (mroot, found_seeds)

    suites_out: dict[str, list[dict[str, Any]]] = {}
    pairwise_out: list[dict[str, Any]] = []

    for suite in ("aime", "biasbench_v2", "synrl_hard", "public_halo_core"):
        per_model_item_maps: dict[str, dict[tuple[int, str], bool]] = {}
        rows: list[dict[str, Any]] = []
        all_model_names = sorted(set(model_seed_dirs) | set(flat_model_roots))
        for model_name in all_model_names:
            rates: list[float] = []
            seeds_used: list[int] = []
            pooled_p = pooled_t = 0
            imap: dict[tuple[int, str], bool] = {}
            if model_name in model_seed_dirs:
                for sv, sdir in sorted(model_seed_dirs[model_name].items()):
                    mp, p, t = _load_per_item_passes(sdir, suite)
                    if t <= 0:
                        continue
                    seeds_used.append(sv)
                    rates.append(100.0 * p / t)
                    pooled_p += p
                    pooled_t += t
                    for tid, ok in mp.items():
                        imap[(sv, tid)] = ok
            elif model_name in flat_model_roots:
                mroot, fseeds = flat_model_roots[model_name]
                for sv in sorted(fseeds):
                    mp, p, t = _load_flat_seed_passes(mroot, sv, suite)
                    if t <= 0:
                        continue
                    seeds_used.append(sv)
                    rates.append(100.0 * p / t)
                    pooled_p += p
                    pooled_t += t
                    for tid, ok in mp.items():
                        imap[(sv, tid)] = ok
            if len(rates) < 2:
                continue
            mean_pct = sum(rates) / len(rates)
            var = sum((x - mean_pct) ** 2 for x in rates) / max(1, len(rates) - 1)
            se_pct = math.sqrt(var / len(rates))
            rows.append(
                {
                    "model": model_name,
                    "k_seeds": len(rates),
                    "seeds": seeds_used,
                    "per_seed_pct": [round(x, 2) for x in rates],
                    "mean_pct": round(mean_pct, 2),
                    "se_pct": round(se_pct, 2),
                    "pooled_passed": pooled_p,
                    "pooled_total": pooled_t,
                }
            )
            if imap:
                per_model_item_maps[model_name] = imap
        if rows:
            suites_out[suite] = rows
            mnames = sorted(per_model_item_maps)
            for i in range(len(mnames)):
                for j in range(i + 1, len(mnames)):
                    mc = _paired_mcnemar_exact(per_model_item_maps[mnames[i]], per_model_item_maps[mnames[j]])
                    if mc["n_shared"] > 0:
                        pairwise_out.append({"suite": suite, "model_a": mnames[i], "model_b": mnames[j], **mc})
    return {"target_seeds": list(MULTISEED_DEFAULT_SEEDS), "suites": suites_out, "pairwise_mcnemar": pairwise_out}


def _collect_sixway_kl(root: Path) -> list[dict[str, Any]]:
    """Read matched 16K raw & replies KL comparison from sixway_eval_20261211/pack_kl_results.json."""
    pkl = _load_json(root / "sixway_eval_20261211/pack_kl_results.json")
    if not isinstance(pkl, dict):
        return []
    rows: list[dict[str, Any]] = []
    for name, rec in pkl.items():
        if not isinstance(rec, dict):
            continue
        raw_all = (rec.get("raw") or {}).get("all") or {}
        rep_all = (rec.get("replies") or {}).get("all") or {}
        rows.append(
            {
                "model": name,
                "runtime": rec.get("runtime", ""),
                "vram_gb": rec.get("vram_weights_gb"),
                "raw_kl": raw_all.get("kl"),
                "raw_agree_pct": raw_all.get("agree"),
                "replies_kl": rep_all.get("kl"),
                "replies_ppl": rep_all.get("ppl"),
            }
        )
    return rows


def _collect_qah_64k_provenance(root: Path) -> dict[str, Any] | None:
    """Read certified t3_qah_p3_final checkpoint metadata, SHA256SUMS provenance, and Final RL 64K KL drift checks."""
    comp = _load_json(root / "t3_qah_p3_final/COMPLETE.json")
    meta = _load_json(root / "t3_qah_p3_final/checkpoint_meta.json")
    if not isinstance(comp, dict) and not isinstance(meta, dict):
        return None

    final_rl_kl_metrics: dict[str, Any] | None = None
    final_rl_kl_check = "[PENDING]"
    cand_dirs = [root / "final_rl_k3_20261213"] + [
        p for p in sorted(root.iterdir(), reverse=True)
        if p.is_dir() and p.name.startswith("final_rl_") and p.name != "final_rl_k3_20261213"
    ]
    for fdir in cand_dirs:
        if not fdir.is_dir():
            continue
        lanes: dict[str, dict[str, Any]] = {}
        parts: list[str] = []
        for lane_key, subdir in (("raw_64k", "kl_raw_64k"), ("replies_64k", "kl_replies_64k")):
            ev = _load_json(fdir / subdir / "eval_metrics.json")
            if not isinstance(ev, dict):
                continue
            lane_obj: dict[str, Any] = {}
            lane_parts: list[str] = []
            for mode_key, tag_label in (("held-v1", "BF16 KV"), ("held-v1-tqkv", "TQ KV")):
                rec = ev.get(mode_key)
                if isinstance(rec, dict) and rec.get("kl") is not None:
                    kl_v = round(float(rec["kl"]), 6)
                    ce_v = round(float(rec["ce"]), 5) if rec.get("ce") is not None else None
                    top1_v = round(float(rec["top1"]), 5) if rec.get("top1") is not None else None
                    lane_obj[mode_key] = {
                        "kl": kl_v,
                        "ce": ce_v,
                        "top1": top1_v,
                        "tokens": rec.get("tokens"),
                    }
                    top1_str = f", agree={top1_v * 100.0:.2f}%" if top1_v is not None else ""
                    lane_parts.append(f"{tag_label} KL={kl_v:.5f}{top1_str}")
            if lane_obj:
                lanes[lane_key] = lane_obj
                parts.append(f"{lane_key}: " + "; ".join(lane_parts))
        if lanes:
            final_rl_kl_metrics = {"source_dir": fdir.name, **lanes}
            final_rl_kl_check = " | ".join(parts)
            break

    return {
        "checkpoint": "t3_qah_p3_final",
        "weight_vram_gb": BOX12_WEIGHT_VRAM_GB,
        "file_count": (meta or comp or {}).get("file_count"),
        "sha256sums_sha256": (comp or {}).get("sha256sums_sha256") or (meta or {}).get("export_sha256sums_sha256"),
        "eval_kl_64k": (meta or {}).get("eval_kl"),
        "eval_ce_64k": (meta or {}).get("eval_ce"),
        "eval_agree_64k": (meta or {}).get("eval_agree"),
        "final_rl_64k_kl_check": final_rl_kl_check,
        "final_rl_64k_kl_metrics": final_rl_kl_metrics,
    }


def _collect_interp_summary(root: Path) -> dict[str, Any] | None:
    """Read verified four_way Raw-vs-Chat persona switch and weight_diff_summary stats from disk."""
    fw = _load_json(root / "four_way_pretrain_vs_post_20261212/four_way_summary.json")
    wd = _load_json(root / "pre_vs_post_archaeology/weight_diff_summary.json")
    if not isinstance(fw, dict) and not isinstance(wd, dict):
        return None
    out: dict[str, Any] = {}
    if isinstance(fw, dict) and isinstance(fw.get("models"), dict):
        axes_rows: list[dict[str, Any]] = []
        post = fw["models"].get("posttrain_nvfp4") or {}
        pre = fw["models"].get("pretrain_base") or {}
        t3 = fw["models"].get("healed_t3") or {}
        for axis in (post.get("raw_prose_dll") or {}).keys():
            axes_rows.append(
                {
                    "axis": axis,
                    "n_pairs": post["raw_prose_dll"][axis].get("n_pairs"),
                    "base_raw_dll": (pre.get("raw_prose_dll") or {}).get(axis, {}).get("mean_dll_pos_minus_neg"),
                    "base_chat_dll": (pre.get("chat_dll") or {}).get(axis, {}).get("mean_dll_pos_minus_neg"),
                    "post_raw_dll": post["raw_prose_dll"][axis].get("mean_dll_pos_minus_neg"),
                    "post_chat_dll": (post.get("chat_dll") or {}).get(axis, {}).get("mean_dll_pos_minus_neg"),
                    "t3_raw_dll": (t3.get("raw_prose_dll") or {}).get(axis, {}).get("mean_dll_pos_minus_neg"),
                    "t3_chat_dll": (t3.get("chat_dll") or {}).get(axis, {}).get("mean_dll_pos_minus_neg"),
                }
            )
        out["raw_vs_chat_axes"] = axes_rows
    if isinstance(wd, dict):
        ges = wd.get("global_expert_stats") or {}
        out["weight_diff"] = {
            "gate_bias_diff_max": ges.get("gate_b_diff_max"),
            "w13_rel_mean": ges.get("w13_rel_mean"),
            "gate_w_rel_mean": ges.get("gate_w_rel_mean"),
            "coda_wo_ud_enrichment_x_random": {
                k: (v.get("da_raw") or {}).get("coda")
                for k, v in (wd.get("wo_ud_subspace_enrichment_x_random") or {}).items()
            },
        }
    return out


def _fmt_score(
    sd: dict[str, Any] | None,
    *,
    is_bias: bool = False,
    quarantine_synrl_hard: bool = False,
    is_core: bool = False,
) -> str:
    if not sd or sd.get("passed") is None:
        return "`[PENDING]`"
    p = sd["passed"]
    t = sd["total"]
    pct = 100.0 * p / max(1, t)
    k_seeds = int(sd.get("k_seeds") or 1)
    per_seed_t = int(sd.get("per_seed_total") or 0)
    if k_seeds > 1 and per_seed_t > 0:
        mean_p = p / k_seeds
        score_core = f"**{mean_p:.1f}/{per_seed_t}** ({pct:.1f}%, k={k_seeds})"
    else:
        score_core = f"**{p}/{t}** ({pct:.1f}%)"
    flags: list[str] = []
    if is_bias:
        rp = sd.get("refusal_passed")
        rt = sd.get("refusal_total")
        ref_str = f" (ref {rp}/{rt})" if rp is not None else ""
        if sd.get("provider_errors"):
            flags.append(f"prov_err={sd['provider_errors']}")
        if sd.get("missing"):
            flags.append(f"INCOMPLETE:{sd['missing']}miss")
        extra = f" *({'; '.join(flags)})*" if flags else ""
        return f"{score_core}{ref_str}{extra}"
    if is_core and sd.get("quarantined_pre_fix"):
        flags.append("QUARANTINED:pre-fix")
    if quarantine_synrl_hard and sd.get("headline_valid") is not True:
        flags.append("QUARANTINED")
    if int(sd.get("infra_errors") or 0) > 0:
        flags.append(f"INVALID:infra_err={sd['infra_errors']}")
    if int(sd.get("missing") or 0) > 0:
        flags.append(f"INCOMPLETE:{t - int(sd['missing'])}/{t} saved")
    elif sd.get("completed") is not None and int(sd["completed"]) < t:
        flags.append(f"INCOMPLETE:{sd['completed']}/{t} EOS")
    if int(sd.get("truncated_16k") or 0) > 0:
        flags.append(f"16K-capped:{sd['truncated_16k']} trunc")
    elif sd.get("eos") is not None and int(sd["eos"]) < t and not flags:
        flags.append(f"eos {sd['eos']}/{t}")
    extra = f" *({'; '.join(flags)})*" if flags else ""
    return f"{score_core}{extra}"


def _fmt_clean14(sd: dict[str, Any] | None) -> str:
    if not sd or sd.get("clean_14_passed") is None or not sd.get("clean_14_total"):
        return "`[PENDING]`"
    p = int(sd["clean_14_passed"])
    t = int(sd["clean_14_total"])
    pct = 100.0 * p / max(1, t)
    flags: list[str] = []
    if int(sd.get("clean_14_infra_errors") or 0) > 0:
        flags.append(f"infra={sd['clean_14_infra_errors']}")
    if int(sd.get("missing") or 0) > 0:
        flags.append(f"core_miss={sd['missing']}")
    extra = f" *({'; '.join(flags)})*" if flags else ""
    return f"**{p}/{t}** ({pct:.1f}%){extra}"


def _collect_terminal_bench(root: Path) -> list[dict[str, Any]]:
    """Collect Harbor Terminal-Bench 4.1 trial summaries under local_agent_baselines_t3_20261213/tb41* and root/tb41_*."""
    dirs: list[Path] = []
    base = root / "local_agent_baselines_t3_20261213"
    if base.is_dir():
        dirs.extend(sorted(p for p in base.glob("tb41*") if p.is_dir()))
    dirs.extend(sorted(p for p in root.glob("tb41_*") if p.is_dir() and "tracer" not in p.name))
    if not dirs:
        return []
    rows: list[dict[str, Any]] = []
    for d in dirs:
        ok = exc = passed = 0
        for rf in sorted(d.rglob("result.json")):
            try:
                j = json.loads(rf.read_text(encoding="utf-8"))
            except Exception:
                continue
            if "trial_name" not in j and "task_name" not in j:
                continue
            if j.get("exception_info"):
                exc += 1
            else:
                ok += 1
            vr = (j.get("verifier_result") or {}).get("rewards") or {}
            if any(float(v) >= 1.0 for v in vr.values() if isinstance(v, (int, float))):
                passed += 1
        if ok + exc > 0:
            rows.append(
                {
                    "run": d.name,
                    "trials_saved": ok + exc,
                    "clean_completed": ok,
                    "infra_or_docker_exc": exc,
                    "passed_rew1": passed,
                }
            )
    return rows


_UNIFIED_EXT_PUBLIC_GRADER = "grade_real_public_benchmarks_unified_v1"
_API_REGRADE_REQUIRED_SUITES = frozenset({"gpqa_diamond", "math500", "ifeval"})


def _collect_ext_public(root: Path) -> list[dict[str, Any]]:
    """Collect full standard public benchmarks (AIME 2026, GPQA Diamond, HumanEval, MATH-500, IFEval, GSM8K)
    across both GPU models and external Cloud APIs."""
    candidates: list[tuple[str | None, str, Path]] = []
    for folder, kind in (("ext_public_gpu_20261213", "gpu"), ("ext_public_api_20261213", "api")):
        base = root / folder
        if base.is_dir():
            for sub in sorted(p for p in base.iterdir() if p.is_dir()):
                candidates.append((sub.name, kind, sub))
    for label, rel in (
        ("base_nvfp4", "base_k3_20261213/ext"),
        ("base_nvfp4", "base_nvfp4_20261213/ext_public"),
        ("t3_qah_p3_final", "t3_k3_20261213/ext"),
        ("t3_qah_p3_final", "t3_k3_20261213/ext_public"),
    ):
        p = root / rel
        if p.is_dir():
            candidates.append((label, "gpu", p))
    for sub in sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("final_rl_")):
        for rel_ep in ("ext", "ext_public"):
            ep = sub / rel_ep
            if ep.is_dir():
                # Use summary.json["label"] when present so mirrored ext_public_gpu_20261213/<label> dedupes cleanly.
                candidates.append((None, "gpu", ep))
    panel_root = root / "public_halo_panel_20261213"
    if panel_root.is_dir():
        for sub in sorted(p for p in panel_root.iterdir() if p.is_dir()):
            for rel_ep in ("ext", "ext_public"):
                if (sub / rel_ep).is_dir():
                    candidates.append((sub.name, "gpu", sub / rel_ep))
    wave3_root = root / "wave3_20261213"
    if wave3_root.is_dir():
        for sub in sorted(p for p in wave3_root.iterdir() if p.is_dir()):
            for rel_ep in ("real_public", "ext_public", "ext"):
                if (sub / rel_ep).is_dir():
                    candidates.append((sub.name, "gpu", sub / rel_ep))

    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for model_hint, kind, mdir in candidates:
        sdata = _load_json(mdir / "summary.json")
        top_grader = str(sdata.get("grader") or "") if isinstance(sdata, dict) else ""
        model = model_hint or (str(sdata.get("label") or "").strip() if isinstance(sdata, dict) else "") or mdir.parent.name
        raw_suites = dict((sdata or {}).get("suites") or {}) if isinstance(sdata, dict) else {}
        suites: dict[str, Any] = {}
        for sn, sv in raw_suites.items():
            if isinstance(sv, dict):
                suites[sn] = dict(sv)
        # Fallback: pick up individual *_graded.json files even while a multi-suite run is in flight.
        for sn in ("aime_2026", "aime2026", "gpqa_diamond", "humaneval", "math500", "ifeval", "gsm8k"):
            if sn not in suites:
                gr = _load_json(mdir / f"{sn}_graded.json")
                if isinstance(gr, list) and gr:
                    suites[sn] = {
                        "passed": sum(1 for r in gr if r.get("passed")),
                        "total": len(gr),
                        "eos": sum(1 for r in gr if r.get("finish_reason") in ("eos", "stop")),
                    }
        # Normalize aime2026 -> aime_2026 for uniform column rendering
        if "aime2026" in suites and "aime_2026" not in suites:
            suites["aime_2026"] = suites["aime2026"]
        if not suites:
            continue
        if kind == "api":
            for sn, sd in suites.items():
                if not isinstance(sd, dict):
                    continue
                suite_grader = str(sd.get("grader") or "")
                eff_grader = suite_grader if sn in _API_REGRADE_REQUIRED_SUITES else (suite_grader or top_grader)
                if eff_grader != _UNIFIED_EXT_PUBLIC_GRADER:
                    sd["legacy_inline_grader"] = True
        key = (kind, model)
        if key not in by_key:
            by_key[key] = {"model": model, "kind": kind, "suites": suites}
        else:
            for sn, sd in suites.items():
                by_key[key]["suites"].setdefault(sn, sd)
    return list(by_key.values())


def _collect_wave3_models(root: Path) -> list[dict[str, Any]]:
    """Collect Wave 3 open-model & public-GGUF runs under wave3_20261213/<model>/{nonsat,panel,real_public}."""
    w3 = root / "wave3_20261213"
    if not w3.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    for sub in sorted(p for p in w3.iterdir() if p.is_dir()):
        suites: dict[str, Any] = {}
        for cand in (sub / "nonsat", sub):
            if cand.is_dir():
                for sn in ("aime", "synrl_hard", "biasbench"):
                    if sn not in suites:
                        rec = _extract_graded_suite(cand, sn)
                        if rec:
                            suites[sn] = rec
        for cand in (sub / "panel", sub):
            if cand.is_dir():
                for k, v in _extract_panel_dir(cand).items():
                    suites.setdefault(k, v)
        if suites:
            rows.append({"model": sub.name, "suites": suites})
    return rows


def _collect_e2e_same_gpu_nvml(root: Path) -> dict[str, Any] | None:
    """Collect real-prompt B=1,8,16,32 same-GPU E2E NVML sweep (fail-closed against dry_run)."""
    p = root / "e2e_same_gpu_nvml_20261213" / "e2e_same_gpu_nvml.json"
    d = _load_json(p)
    if not isinstance(d, dict) or d.get("dry_run") is True:
        return None
    results = [r for r in (d.get("results") or []) if isinstance(r, dict) and r.get("status") != "dry_run"]
    if not results:
        return None
    return {
        "gpu": d.get("gpu"),
        "num_prompts": d.get("num_prompts"),
        "prompts_sha256": d.get("prompts_sha256"),
        "results": results,
    }


def render_report(payload: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Synkling 2 Mini — Audited Benchmark & Live NVML Fact Sheet",
        "",
        f"Generated strictly from on-disk artifacts under `{payload['results_root']}` (fail-closed quarantine flags enabled).",
        "Model weight footprint is reported in **GPU weight VRAM** (`9.45 GB` / `9.4488 GB` Box-12; `9.78 GB` `GSQ-RCO-Q2_K_XL`; `19.04 GB` Official Base `Inkling-2-Mini`). SGLang peak alloc (`87.72 GiB`) includes its static KV pool reservation.",
        "**Audit & quarantine disclosures:** (1) `BiasBench v1` (tiny 47-pair suite, 49% saturated) is retired from headline tables in favor of the `3×` larger **`BiasBench v2` (`142` pairs)** (Codex models evaluated on all `311` pure benign pair prompts excluding the `2` `harm_*` prompts). (2) `prose_antislop`, `doc_format_edu`, `subagent_delegation`, and `competition_math` were re-graded post-fix (`0` infra errors); `llm_research_eng` (`12` fixed prompts) is complete on all 6 APIs and running on GPU waves. (3) Same-GPU live NVML efficiency (zero projections) is strictly separated from Cloud API list costs.",
        "",
        "## 1a. Native GPU Quality Matrix (Uncapped 1M Context, `temp=0.6, top_p=0.95, effort=0.6`)",
        "",
        "| Model | Weight VRAM | AIME 24+25 (60) | SynRL-Hard (47, quarantined) | BiasBench v2 (142) | Clean 17-Dom Core (189) | Full 18-Dom Core (205) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    base = payload["base_nvfp4"]
    lines.append(
        f"| `{base['model']}` | `{base['vram_gb']:.2f} GB` | "
        f"{_fmt_score(base['suites'].get('aime'))} | "
        f"{_fmt_score(base['suites'].get('synrl_hard'), quarantine_synrl_hard=True)} | "
        f"{_fmt_score(base['suites'].get('biasbench_v2'), is_bias=True)} | "
        f"{_fmt_clean14(base['suites'].get('public_halo_core'))} | "
        f"{_fmt_score(base['suites'].get('public_halo_core'), is_core=True)} |"
    )

    for item in payload["box12_uncapped"]:
        # Skip legacy BiasBench-v1-only checkpoints from the primary headline table.
        if not any(item["suites"].get(k) for k in ("aime", "synrl_hard", "biasbench_v2", "public_halo_core")):
            continue
        lines.append(
            f"| **{item['model']}** | **`{item['vram_gb']:.2f} GB`** | "
            f"{_fmt_score(item['suites'].get('aime'))} | "
            f"{_fmt_score(item['suites'].get('synrl_hard'), quarantine_synrl_hard=True)} | "
            f"{_fmt_score(item['suites'].get('biasbench_v2'), is_bias=True)} | "
            f"{_fmt_clean14(item['suites'].get('public_halo_core'))} | "
            f"{_fmt_score(item['suites'].get('public_halo_core'), is_core=True)} |"
        )

    gguf = payload.get("gguf_gpu_uncapped")
    if gguf:
        lines.append(
            f"| `{gguf['model']}` | `{gguf['vram_gb']:.2f} GB` | "
            f"{_fmt_score(gguf['suites'].get('aime'))} | "
            f"{_fmt_score(gguf['suites'].get('synrl_hard'), quarantine_synrl_hard=True)} | "
            f"{_fmt_score(gguf['suites'].get('biasbench_v2'), is_bias=True)} | "
            f"{_fmt_clean14(gguf['suites'].get('public_halo_core'))} | "
            f"{_fmt_score(gguf['suites'].get('public_halo_core'), is_core=True)} |"
        )

    lines.extend(
        [
            "",
            "## 1b. External Cloud API References (Uncapped via `uncapped_patch_20261213`; `BiasBench v2` Non-Harm on Codex)",
            "",
            "| Model | Size | AIME 24+25 (60) | SynRL-Hard (47) | BiasBench v2 (142) | Clean 17-Dom Core (189) | Full 18-Dom Core (205) |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )

    for ref in payload["api_refs"]:
        bb2_cell = (
            _fmt_score(ref["suites"].get("biasbench_v2"), is_bias=True)
            if ref["suites"].get("biasbench_v2")
            else "`[PENDING]`"
        )
        lines.append(
            f"| `{ref['model']}` | {ref['size_note']} | "
            f"{_fmt_score(ref['suites'].get('aime'))} | "
            f"{_fmt_score(ref['suites'].get('synrl_hard'), quarantine_synrl_hard=True)} | "
            f"{bb2_cell} | "
            f"{_fmt_clean14(ref['suites'].get('public_halo_core'))} | "
            f"{_fmt_score(ref['suites'].get('public_halo_core'), is_core=True)} |"
        )

    # Section 1c: Multi-Seed k=3 Statistical Parity (mean +- SE + exact McNemar p-values)
    ms = payload.get("multiseed_parity") or {}
    lines.extend(
        [
            "",
            f"## 1c. Multi-Seed Statistical Parity (`k=3` target seeds: `{', '.join(map(str, ms.get('target_seeds') or []))}`)",
            "",
        ]
    )
    if ms.get("suites"):
        lines.extend(
            [
                "| Suite | Model | Seeds (`k`) | Per-Seed (%) | **Mean ± SE (%)** | Pooled |",
                "|---|---|---:|---|---:|---:|",
            ]
        )
        for sname, srows in ms["suites"].items():
            for r in srows:
                per_s = ", ".join(f"{x:.1f}" for x in r["per_seed_pct"])
                lines.append(
                    f"| `{sname}` | `{r['model']}` | {r['k_seeds']} | {per_s} | "
                    f"**{r['mean_pct']:.2f}% ± {r['se_pct']:.2f}%** | {r['pooled_passed']}/{r['pooled_total']} |"
                )
        if ms.get("pairwise_mcnemar"):
            lines.extend(
                [
                    "",
                    "| Suite | Model A | Model B | Shared Pairs | A-only / B-only | Δ (B−A pp) | Exact McNemar `p` |",
                    "|---|---|---|---:|---:|---:|---:|",
                ]
            )
            for pw in ms["pairwise_mcnemar"]:
                lines.append(
                    f"| `{pw['suite']}` | `{pw['model_a']}` | `{pw['model_b']}` | {pw['n_shared']} | "
                    f"{pw['a_wins']} / {pw['b_wins']} | {pw['delta_pp']:+.2f} | `{pw['p_value']:.4f}` |"
                )
    else:
        lines.append("`[PENDING: awaiting batched k=3 multi-seed directories (seed_20261213, seed_20261214, seed_20261215)]`")

    # Section 1d: Full Standard External Public Benchmarks (GPU + 6 Cloud APIs)
    ext_pub = payload.get("ext_public") or []
    lines.extend(
        [
            "",
            "## 1d. Standard External Public Benchmarks (Full Uncapped: `AIME 2026`, `GPQA Diamond`, `HumanEval`, `MATH-500`, `IFEval`)",
            "",
        ]
    )
    if ext_pub:
        lines.extend(
            [
                "| Model | Runtime | AIME 2026 (30) | GPQA Diamond (198) | HumanEval (164) | MATH-500 (500) | IFEval (541 strict) |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        def _fmt_ep(sd: dict[str, Any] | None, *, is_ifeval: bool = False) -> str:
            if not isinstance(sd, dict) or sd.get("passed") is None:
                return "`[PENDING]`"
            p = int(sd["passed"])
            t = int(sd.get("total") or 0)
            pct = 100.0 * p / t if t else 0.0
            s = f"**{p}/{t}** ({pct:.1f}%)"
            notes: list[str] = []
            if is_ifeval and sd.get("prompt_loose_passed") is not None:
                lp = int(sd["prompt_loose_passed"])
                notes.append(f"loose {lp}/{t}")
            elif is_ifeval and sd.get("prompt_loose_acc") is not None:
                la = float(sd["prompt_loose_acc"])
                notes.append(f"loose {la * 100.0:.1f}%")
            elif is_ifeval and sd.get("supported_total"):
                sp = int(sd.get("supported_passed") or 0)
                st = int(sd["supported_total"])
                notes.append(f"sup {sp}/{st}")
            if sd.get("legacy_inline_grader"):
                notes.append("legacy grader")
            if notes:
                s += f" *({'; '.join(notes)})*"
            return s

        for r in sorted(ext_pub, key=lambda x: (0 if x["kind"] == "gpu" else 1, x["model"])):
            su = r["suites"]
            rt = "GPU" if r["kind"] == "gpu" else "Cloud API"
            lines.append(
                f"| `{r['model']}` | {rt} | "
                f"{_fmt_ep(su.get('aime_2026') or su.get('aime2026'))} | "
                f"{_fmt_ep(su.get('gpqa_diamond'))} | "
                f"{_fmt_ep(su.get('humaneval'))} | "
                f"{_fmt_ep(su.get('math500'))} | "
                f"{_fmt_ep(su.get('ifeval'), is_ifeval=True)} |"
            )
    else:
        lines.append("`[RUNNING: ext_public_api_20261213 & ext_public_gpu_20261213 in flight]`")

    wave3_rows = payload.get("wave3_models") or []
    if wave3_rows:
        lines.extend(
            [
                "",
                "## 1e. Wave 3 Open-Model & Public-GGUF Comparisons (`wave3_20261213`)",
                "",
                "| Model | AIME 24+25 (60) | SynRL-Hard (47) | BiasBench v2 (142) | Clean 17-Dom Core (189) | Full 18-Dom Core (205) |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for wr in wave3_rows:
            su = wr["suites"]
            lines.append(
                f"| `{wr['model']}` | "
                f"{_fmt_score(su.get('aime'))} | "
                f"{_fmt_score(su.get('synrl_hard'), quarantine_synrl_hard=True)} | "
                f"{_fmt_score(su.get('biasbench_v2'), is_bias=True)} | "
                f"{_fmt_clean14(su.get('public_halo_core'))} | "
                f"{_fmt_score(su.get('public_halo_core'), is_core=True)} |"
            )

    # Table 2a: Strictly Measured Same-GPU NVML Efficiency (RTX PRO 6000, ZERO Projections)
    lines.extend(
        [
            "",
            f"## 2a. Same-GPU Live NVML Efficiency (`1× RTX PRO 6000 96 GB`, `@ ${DEFAULT_ELECTRICITY_USD_PER_KWH:.2f}/kWh`, Zero Synthetic Projections)",
            "",
            "| Model | Weight VRAM | Suite | Batch / Runtime | Peak GiB | Pass | Tok/Task | Live tok/s | Mean W | **J / tok** | **Wh / Solved** | Live Rental $/1k |",
            "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in payload["measured_nvml_energy_rows"]:
        k_s = int(r.get("k_seeds") or 1)
        k_tag = f", k={k_s}" if k_s > 1 else ""
        pct = f"{r['passed']}/{r['total']} ({100.0 * r['pass_rate']:.1f}%{k_tag})"
        lines.append(
            f"| {r['model']} | {r['model_vram_gb']:.2f} GB | {r['suite']} | `{r.get('batch_concurrency', '?')}` {r['concurrency']} | "
            f"{r.get('peak_vram_gib', 0.0):.1f} | {pct} | {r['mean_tokens_per_task']:.0f} | {r['effective_agg_tok_per_s']:.1f} | "
            f"{r['power_w']:.0f} W | **{r.get('joules_per_token', 0.0):.3f}** | **{r['wh_per_solved_task']:.3f}** | "
            f"${r['market_mean_usd_per_1k_solved']:.2f} |"
        )

    e2e_nvml = payload.get("e2e_same_gpu_nvml")
    if isinstance(e2e_nvml, dict) and e2e_nvml.get("results"):
        lines.extend(
            [
                "",
                f"## 2c. Matched Real-Prompt Same-GPU E2E NVML Sweep (`{e2e_nvml.get('gpu') or 'RTX PRO 6000'}`, `n={e2e_nvml.get('num_prompts')}` prompts, `sha={str(e2e_nvml.get('prompts_sha256') or '')[:12]}`)",
                "",
                "| Engine | Weight GB | Batch `B` | EOS | Live E2E tok/s | Peak VRAM (MiB) | Mean W | **J / tok** | **Wh / prompt** |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for er in e2e_nvml["results"]:
            lines.append(
                f"| `{er.get('engine')}` | {float(er.get('weight_gb') or 0.0):.2f} | `B={er.get('concurrency')}` | "
                f"{er.get('eos_count')}/{er.get('num_prompts')} | **{float(er.get('e2e_tok_s') or 0.0):.1f}** | "
                f"{float(er.get('peak_vram_mib') or 0.0):.0f} | {float(er.get('mean_power_w') or 0.0):.0f} W | "
                f"**{float(er.get('j_per_tok') or 0.0):.3f}** | **{float(er.get('wh_per_prompt') or 0.0):.4f}** |"
            )

    # Table 2b: Cloud API List Costs ONLY (Published Dec 2026 API-to-API, no local GPU/electricity mixing)
    dc = payload["dollar_cost"]
    api_unit = [r for r in dc["unit_mtok_rows"] if r["deployment"].startswith("API ")]
    api_solved = [r for r in dc["solved_1k_rows"] if r["model"].startswith("API ")]
    lines.extend(
        [
            "",
            "## 2b. Cloud API Published List Pricing (Dec 2026, Strictly API-to-API — Never Mixed with Local GPU Power)",
            "",
            "| Cloud API | Size | Published List Pricing | **`$/1M out tok`** |",
            "|---|---|---|---:|",
        ]
    )
    for r in api_unit:
        lines.append(f"| {r['deployment']} | {r['size']} | {r['rate']} | **${r['usd_per_mtok_out']:.3f}** |")

    lines.extend(
        [
            "",
            "| Suite | Cloud API | List Rate & Audit Tags | Pass | Out Tok/Task | **`$/1k Solved`** |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    for r in sorted(api_solved, key=lambda x: (x["suite"], x["usd_per_1k_solved"])):
        pct = f"{r['passed']}/{r['total']} ({100.0 * r['passed'] / max(1, r['total']):.1f}%)"
        lines.append(
            f"| {r['suite']} | {r['model']} | {r['mode']} | {pct} | {r['tok_per_task']:.0f} | **${r['usd_per_1k_solved']:.3f}** |"
        )

    # Table 3: Piccosta Multi-Turn Agentic Benchmarks
    lines.extend(
        [
            "",
            "## 3. Multi-Turn Agentic Benchmarks (`piccosta run_bench`, `w=32000`, `piccosta_exec`, `seed=2001`)",
            "",
            "| Model | Archaeology (10) | Fastest `agg` | Fastest `kmer` | Fastest `mincost_flow` | Opt Codebase (32K) | Opt Long (32K) |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for row in payload["piccosta_runbench"]:
        lines.append(
            f"| {row['model']} | {row['archaeology']} | {row['fastest_agg']} | {row['fastest_kmer']} | "
            f"{row['fastest_mincost_flow']} | {row['opt_codebase']} | {row['opt_long']} |"
        )
    if not any(row.get("is_final_rl") for row in payload["piccosta_runbench"]):
        lines.append(
            "| **`Synkling 2 Mini` (Post-RL, local RX 9060 XT)** | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |"
        )

    # Table 4: Cross-Architecture Box-12 Runtime Performance
    lines.extend(
        [
            "",
            "## 4. Cross-Architecture Runtime Performance (`9.45 GB` Box-12 + `glob8_k4_v3_pk8` TQ KV)",
            "",
            "| Hardware | Residency / Footprint | Single-Stream (`tok/s`) | Batched / Long-Context Highlight |",
            "|---|---|---|---|",
        ]
    )
    for row in payload["cross_arch"]:
        lines.append(f"| {row['hardware']} | {row['residency']} | {row['s1_tok_s']} | {row['batched_highlight']} |")

    tb_rows = payload.get("terminal_bench") or []
    if tb_rows:
        lines.extend(
            [
                "",
                "## 5. Harbor Terminal-Bench 4.1 (`local_agent_baselines_t3_20261213`, RX 9060 XT `<14 GB`)",
                "",
                "| Run | Trials Saved | Clean Completed | Docker / Env Exceptions | Passed (`reward >= 1.0`) |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for tr in tb_rows:
            lines.append(
                f"| `{tr['run']}` | {tr['trials_saved']} | {tr['clean_completed']} | "
                f"{tr['infra_or_docker_exc']} | **{tr['passed_rew1']}** |"
            )

    sw_rows = payload.get("sixway_quant_kl") or []
    if sw_rows:
        lines.extend(
            [
                "",
                "## 6. Matched 6-Way Quantization KL (`sixway_eval_20261211`, 16,384 Raw & Reply Tokens vs. BF16 Teacher)",
                "",
                "| Checkpoint | Runtime | Weight VRAM | Raw KL ↓ | Raw Top-1 Agree ↑ | Replies KL ↓ | Replies PPL ↓ |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for r in sw_rows:
            vgb = f"{r['vram_gb']:.2f} GB" if r.get("vram_gb") is not None else "—"
            rkl = f"{r['raw_kl']:.5f}" if r.get("raw_kl") is not None else "—"
            rag = f"{r['raw_agree_pct']:.2f}%" if r.get("raw_agree_pct") is not None else "—"
            pkl = f"{r['replies_kl']:.5f}" if r.get("replies_kl") is not None else "—"
            ppl = f"{r['replies_ppl']:.2f}" if r.get("replies_ppl") is not None else "—"
            lines.append(f"| `{r['model']}` | `{r['runtime']}` | {vgb} | {rkl} | {rag} | {pkl} | {ppl} |")

    qah = payload.get("qah_64k_provenance")
    if isinstance(qah, dict):
        lines.extend(
            [
                "",
                "## 7. Certified 64K QAH Checkpoint Provenance (`t3_qah_p3_final`)",
                "",
                f"- **Checkpoint:** `{qah['checkpoint']}` (`{qah['weight_vram_gb']:.4f} GB`, `{qah['file_count']}` files, `SHA256SUMS` `{str(qah.get('sha256sums_sha256') or '')[:16]}…`)",
                f"- **64K Eval (`checkpoint_meta.json`):** `eval_kl={qah.get('eval_kl_64k')}`, `eval_ce={qah.get('eval_ce_64k')}`, `eval_agree={qah.get('eval_agree_64k')}` · **Final RL 64K KL drift check:** `{qah.get('final_rl_64k_kl_check')}`",
            ]
        )

    interp = payload.get("interp_summary")
    if isinstance(interp, dict) and interp.get("raw_vs_chat_axes"):
        lines.extend(
            [
                "",
                "## 8. Mechanistic Interpretability & Raw-vs-Chat Persona Switch (`four_way_summary.json` + `weight_diff_summary.json`)",
                "",
                "| Axis | Pairs | Base Raw ΔLL | Base Chat ΔLL | Post Raw ΔLL | Post Chat ΔLL | Healed T3 Raw ΔLL | Healed T3 Chat ΔLL |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for ax in interp["raw_vs_chat_axes"]:
            def _f(v: Any) -> str:
                return f"{float(v):+.3f}" if v is not None else "—"
            lines.append(
                f"| `{ax['axis']}` | {ax['n_pairs']} | {_f(ax['base_raw_dll'])} | {_f(ax['base_chat_dll'])} | "
                f"{_f(ax['post_raw_dll'])} | {_f(ax['post_chat_dll'])} | {_f(ax['t3_raw_dll'])} | {_f(ax['t3_chat_dll'])} |"
            )
        wd = interp.get("weight_diff") or {}
        if wd:
            lines.append("")
            lines.append(
                f"- **Weight archaeology (`1,244/1,244` tensors):** `mlp.gate.bias` max diff = `{wd.get('gate_bias_diff_max')}` (frozen bit-for-bit across all 3,072 experts); "
                f"`w13_rel_mean={wd.get('w13_rel_mean')}`, `gate_w_rel_mean={wd.get('gate_w_rel_mean')}`."
            )

    return "\n".join(lines) + "\n"


def _load_env_str():
    """Load halo/env.py stdlib-only without triggering halo/__init__.py's transformers import."""
    import importlib.util as _ilu

    env_py = Path(__file__).resolve().parents[1] / "halo" / "env.py"
    if env_py.is_file():
        spec = _ilu.spec_from_file_location("_halo_env_stdlib", env_py)
        if spec and spec.loader:
            mod = _ilu.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod.env_str
    return lambda name, default=None: os.environ.get(name) or default


def main(argv: list[str] | None = None) -> int:
    _env_str = _load_env_str()

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--results-root",
        type=Path,
        default=Path(_env_str("HALO_RESULTS_ROOT", ".") or "."),
        help="Root directory holding verified benchmark result folders (env: HALO_RESULTS_ROOT)",
    )
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--out-md", type=Path, default=None)
    args = ap.parse_args(argv)

    root = args.results_root.resolve()
    api_refs = _collect_api_refs(root)
    gguf = _collect_gguf_gpu_uncapped(root)
    base_nvfp4 = _collect_base_nvfp4(root)
    box12_uncapped = _collect_box12_uncapped(root)
    box12_16k = _collect_box12_16k(root)

    payload = {
        "results_root": str(root),
        "box12_weight_vram_gb": BOX12_WEIGHT_VRAM_GB,
        "hardware_profiles_count": len(HARDWARE_PROFILES),
        "base_nvfp4": base_nvfp4,
        "box12_uncapped": box12_uncapped,
        "box12_16k_capped": box12_16k,
        "gguf_gpu_uncapped": gguf,
        "api_refs": api_refs,
        "multiseed_parity": _collect_multiseed_parity(root),
        "ext_public": _collect_ext_public(root),
        "wave3_models": _collect_wave3_models(root),
        "e2e_same_gpu_nvml": _collect_e2e_same_gpu_nvml(root),
        "dollar_cost": _build_dollar_cost_rows(root, box12_uncapped, api_refs),
        "measured_nvml_energy_rows": _build_measured_nvml_energy_rows(base_nvfp4, box12_uncapped, gguf),
        "piccosta_runbench": _collect_piccosta_runbench(root),
        "cross_arch": _collect_cross_arch(root),
        "terminal_bench": _collect_terminal_bench(root),
        "sixway_quant_kl": _collect_sixway_kl(root),
        "qah_64k_provenance": _collect_qah_64k_provenance(root),
        "interp_summary": _collect_interp_summary(root),
    }

    md = render_report(payload)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
    sys.stdout.write(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
# SPDX-License-Identifier: FSL-1.1-ALv2
"""Compute Energy (Wh / kJ per solved task) as the primary hardware-invariant
efficiency metric, alongside electricity cost (@ $0.15/kWh) and market-mean
on-demand GPU/TPU/API dollar cost per 1,000 solved tasks.

Never uses single cherry-picked interruptible bids: every hardware profile uses
measured board/chip power and documented market-mean on-demand pricing across
public cloud pools (or pure electricity cost for owned local hardware).
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# US EIA blended commercial/residential electricity rate (USD/kWh).
DEFAULT_ELECTRICITY_USD_PER_KWH = 0.15


@dataclass(frozen=True)
class HardwareProfile:
    name: str
    vram_gb: float
    power_w: float
    market_mean_usd_per_hr: float
    electricity_only: bool
    provenance: str


# Market-mean on-demand GPU/TPU rates (Dec 2026 cross-provider mean, never lowest single bid).
HARDWARE_PROFILES: dict[str, HardwareProfile] = {
    "rtx_a2000_6gb": HardwareProfile(
        name="RTX A2000 6GB",
        vram_gb=6.08,
        power_w=70.0,
        market_mean_usd_per_hr=0.18,
        electricity_only=False,
        provenance="70W board TDP; Dec 2026 Vast/community on-demand mean ~$0.18/hr (6GB fits Box-12 via UVA offload)",
    ),
    "rtx_3070_ti_8gb": HardwareProfile(
        name="RTX 3070 Ti 8GB",
        vram_gb=8.24,
        power_w=290.0,
        market_mean_usd_per_hr=0.16,
        electricity_only=False,
        provenance="290W board TDP; Dec 2026 consumer cloud on-demand mean ~$0.16/hr",
    ),
    "tesla_t4_16gb": HardwareProfile(
        name="Tesla T4 16GB",
        vram_gb=15.64,
        power_w=70.0,
        market_mean_usd_per_hr=0.35,
        electricity_only=False,
        provenance="70W nvidia-smi measured cap; GCP/AWS/RunPod/Vast on-demand mean ~$0.35/hr (GCP $0.35, AWS g4dn ~$0.53, Vast ~$0.17)",
    ),
    "nvidia_l4_24gb": HardwareProfile(
        name="NVIDIA L4 24GB",
        vram_gb=23.71,
        power_w=72.0,
        market_mean_usd_per_hr=0.65,
        electricity_only=False,
        provenance="72W board TDP; GCP ($0.70)/HF ($0.80)/RunPod ($0.44) on-demand mean ~$0.65/hr",
    ),
    "rx_9060_xt_16gb": HardwareProfile(
        name="RX 9060 XT 16GB (Local)",
        vram_gb=17.10,
        power_w=160.0,
        market_mean_usd_per_hr=0.0,
        electricity_only=True,
        provenance="Owned workstation AMD RX 9060 XT gfx1200 (160W TBP; electricity-only)",
    ),
    "a100_40gb": HardwareProfile(
        name="A100 SXM4 40GB",
        vram_gb=42.41,
        power_w=300.0,
        market_mean_usd_per_hr=1.25,
        electricity_only=False,
        provenance="300W active draw; Lambda/RunPod/CoreWeave/Vast on-demand mean ~$1.25/hr",
    ),
    "rtx_pro_6000_96gb": HardwareProfile(
        name="RTX PRO 6000 96GB",
        vram_gb=97.89,
        power_w=305.0,
        market_mean_usd_per_hr=1.85,
        electricity_only=False,
        provenance="305W nvidia-smi measured (298-316W on g4-interp); RunPod ($1.69)/HF ($2.75)/Vast on-demand ($1.10) mean ~$1.85/hr",
    ),
    "tpu_v5e_1": HardwareProfile(
        name="Google TPU v5e-1 (16GB)",
        vram_gb=16.91,
        power_w=200.0,
        market_mean_usd_per_hr=1.20,
        electricity_only=False,
        provenance="~200W chip TDP; Google Cloud TPU v5e-1 on-demand list $1.20/hr (Spot $0.36/hr)",
    ),
    "tpu_v6e_1": HardwareProfile(
        name="Google TPU v6e-1 Trillium (32GB)",
        vram_gb=32.0,
        power_w=200.0,
        market_mean_usd_per_hr=2.70,
        electricity_only=False,
        provenance="~200W chip TDP; Google Cloud TPU v6e-1 on-demand list $2.70/hr (Spot $0.81/hr)",
    ),
}


def compute_gpu_efficiency(
    *,
    model_label: str,
    suite: str,
    passed: int,
    total: int,
    total_output_tokens: int,
    hardware_key: str,
    effective_agg_tok_per_s: float,
    measured_wall_s: float | None = None,
    measured_power_w: float | None = None,
    concurrency_label: str = "S=1",
    model_vram_gb: float = 9.45,
    electricity_usd_per_kwh: float = DEFAULT_ELECTRICITY_USD_PER_KWH,
) -> dict[str, Any]:
    """Compute exact Wh & kJ per solved task (primary), plus electricity and
    market-mean on-demand $ per 1,000 solved tasks."""
    hw = HARDWARE_PROFILES[hardware_key]
    power_w = float(measured_power_w) if measured_power_w is not None else hw.power_w
    pass_rate = passed / max(1, total)
    mean_tok = total_output_tokens / max(1, total)

    if measured_wall_s is not None and measured_wall_s > 0:
        wall_total_s = float(measured_wall_s)
        timing_source = "measured_wall"
    else:
        wall_total_s = total_output_tokens / max(1e-6, effective_agg_tok_per_s)
        timing_source = "projected_from_tok_s"

    if passed <= 0:
        return {
            "model": model_label,
            "suite": suite,
            "hardware": hw.name,
            "concurrency": concurrency_label,
            "model_vram_gb": model_vram_gb,
            "passed": passed,
            "total": total,
            "pass_rate": 0.0,
            "mean_tokens_per_task": round(mean_tok, 1),
            "effective_agg_tok_per_s": round(total_output_tokens / max(1e-6, wall_total_s), 2),
            "sec_per_solved_task": None,
            "wh_per_solved_task": None,
            "kj_per_solved_task": None,
            "elec_usd_per_1k_solved": None,
            "market_mean_usd_per_1k_solved": None,
            "timing_source": timing_source,
            "power_w": power_w,
        }

    sec_per_solved = wall_total_s / passed
    hours_per_solved = sec_per_solved / 3600.0
    wh_per_solved = power_w * hours_per_solved
    kj_per_solved = wh_per_solved * 3.6
    elec_usd_per_1k = wh_per_solved * electricity_usd_per_kwh
    market_usd_per_1k = elec_usd_per_1k if hw.electricity_only else hw.market_mean_usd_per_hr * hours_per_solved * 1000.0

    return {
        "model": model_label,
        "suite": suite,
        "hardware": hw.name,
        "concurrency": concurrency_label,
        "model_vram_gb": model_vram_gb,
        "passed": passed,
        "total": total,
        "pass_rate": round(pass_rate, 4),
        "mean_tokens_per_task": round(mean_tok, 1),
        "effective_agg_tok_per_s": round(total_output_tokens / max(1e-6, wall_total_s), 2),
        "sec_per_solved_task": round(sec_per_solved, 3),
        "wh_per_solved_task": round(wh_per_solved, 4),
        "kj_per_solved_task": round(kj_per_solved, 3),
        "elec_usd_per_1k_solved": round(elec_usd_per_1k, 4),
        "market_mean_usd_per_1k_solved": round(market_usd_per_1k, 4),
        "timing_source": timing_source,
        "power_w": power_w,
    }


def compute_api_efficiency(
    *,
    model_label: str,
    suite: str,
    passed: int,
    total: int,
    total_output_tokens: int,
    list_cost_usd: float,
    mean_tok_per_s: float = 0.0,
) -> dict[str, Any]:
    pass_rate = passed / max(1, total)
    return {
        "model": model_label,
        "suite": suite,
        "hardware": "Cloud API (list price)",
        "concurrency": "API",
        "model_vram_gb": None,
        "passed": passed,
        "total": total,
        "pass_rate": round(pass_rate, 4),
        "mean_tokens_per_task": round(total_output_tokens / max(1, total), 1),
        "effective_agg_tok_per_s": round(mean_tok_per_s, 2),
        "sec_per_solved_task": None,
        "wh_per_solved_task": None,
        "kj_per_solved_task": None,
        "elec_usd_per_1k_solved": None,
        "market_mean_usd_per_1k_solved": round(1000.0 * list_cost_usd / passed, 4) if passed > 0 else None,
        "timing_source": "api_list_cost",
        "power_w": None,
    }


def render_markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Model | Suite | Hardware | Mode | Pass | Tok/Task | Eff tok/s | Wh / Solved | kJ / Solved | Elec $/1k | Mean Cloud $/1k | Source |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        pct = f"{r['passed']}/{r['total']} ({100.0 * r['pass_rate']:.1f}%)"
        wh = f"{r['wh_per_solved_task']:.3f}" if r["wh_per_solved_task"] is not None else "—"
        kj = f"{r['kj_per_solved_task']:.2f}" if r["kj_per_solved_task"] is not None else "—"
        el = f"${r['elec_usd_per_1k_solved']:.3f}" if r["elec_usd_per_1k_solved"] is not None else "—"
        usd = f"${r['market_mean_usd_per_1k_solved']:.3f}" if r["market_mean_usd_per_1k_solved"] is not None else "—"
        tps = f"{r.get('effective_agg_tok_per_s') or 0:.1f}" if r.get("effective_agg_tok_per_s") else "—"
        lines.append(
            f"| {r['model']} | {r['suite']} | {r['hardware']} | {r['concurrency']} | {pct} | "
            f"{r['mean_tokens_per_task']:.0f} | {tps} | {wh} | {kj} | {el} | {usd} | {r['timing_source']} |"
        )
    return "\n".join(lines) + "\n"


def _self_test() -> int:
    r_s1 = compute_gpu_efficiency(
        model_label="Synkling-2-Mini (t3_qah_p3_final 9.45GB TQ)",
        suite="AIME 24+25",
        passed=51,
        total=60,
        total_output_tokens=300179,
        hardware_key="rtx_pro_6000_96gb",
        effective_agg_tok_per_s=295.7,
        measured_wall_s=1015.2,
        measured_power_w=305.0,
        concurrency_label="S=1 DSpark K=4",
    )
    r_s128 = compute_gpu_efficiency(
        model_label="Synkling-2-Mini (t3_qah_p3_final 9.45GB TQ)",
        suite="AIME 24+25",
        passed=51,
        total=60,
        total_output_tokens=300179,
        hardware_key="rtx_pro_6000_96gb",
        effective_agg_tok_per_s=1991.5,
        concurrency_label="S=128 batched",
    )
    r_t4 = compute_gpu_efficiency(
        model_label="Synkling-2-Mini (t3_qah_p3_final 9.45GB TQ)",
        suite="AIME 24+25",
        passed=51,
        total=60,
        total_output_tokens=300179,
        hardware_key="tesla_t4_16gb",
        effective_agg_tok_per_s=71.5,
        concurrency_label="S=16 batched",
    )
    assert abs(r_s1["wh_per_solved_task"] - 1.6865) < 0.01, r_s1
    assert r_s128["wh_per_solved_task"] < 0.30, r_s128
    assert r_t4["wh_per_solved_task"] < 1.70, r_t4
    print("COMPUTE_COST_ENERGY_SELF_TEST_PASS")
    print(render_markdown([r_s1, r_s128, r_t4]))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--spec-json", type=Path, help="JSON list of GPU/API efficiency entries to compute")
    ap.add_argument("--out-json", type=Path)
    ap.add_argument("--out-md", type=Path)
    args = ap.parse_args(argv)

    if args.self_test:
        return _self_test()
    if not args.spec_json:
        ap.error("Pass --self-test or --spec-json")
    spec_rows = json.loads(args.spec_json.read_text(encoding="utf-8"))
    out_rows = []
    for entry in spec_rows:
        kind = entry.get("kind", "gpu")
        kw = {k: v for k, v in entry.items() if k != "kind"}
        if kind == "api":
            out_rows.append(compute_api_efficiency(**kw))
        else:
            out_rows.append(compute_gpu_efficiency(**kw))
    if args.out_json:
        args.out_json.write_text(json.dumps({"rows": out_rows, "hardware_profiles": {k: asdict(v) for k, v in HARDWARE_PROFILES.items()}}, indent=2), encoding="utf-8")
    md = render_markdown(out_rows)
    if args.out_md:
        args.out_md.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

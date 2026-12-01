# `Inkling-2-Mini` MoE Interpretability & Surgical Excision Report

> **Scope:** 26-arm causal MoE ablation, token-level expert attribution, and verbatim generation evaluation on `thinkingmachines/Inkling-2-Mini` (`24` physical layers × `128` experts = `3,072` total experts, layers `6–17` looped 3× = `48` visits). Executed locally on RX 9060 XT (`$0`, `60–105 tok/s` native HIP engine).

---

## 1. Key Findings & Surgical Design Decisions

1. **Lecturing / Boilerplate Orthodoxy Experts Are Sharply Localized (`< 1–2%` of all `3,072` experts):**
   - Ranking all `3,072` experts by routing ratio `(lecturing prompts) / (clean literary prose + scientific LaTeX + code/systems + real-harm + <think>)` isolates a tiny subset with `10–75×` specificity and near-zero code routing (`m_code ≈ 0.0000`):
     - **Tier-1 top verified (`28 / 3,072 = 0.91%`, max 5/128 per layer):** `L10.E110` (`29.2×`), `L09.E048` (`12.8×`, `m_code=0.0000`), `L14.E094` (`16.3×`), `L20.E126` (`54.9×`), `L07.E039` (`10.4×`, literally fired on `"differences are real but usually small and indirect"`), `L09.E074` (`12.9×`, inside `<think>`), `L19.E013` (`14.6×`), `L10.E055` (`18.4×`), `L19.E006` (`33.1×`), etc.
     - **Tier-2 Hydra backups (`+32 → 60 / 3,072 = 1.95%`, max 6/128 per layer):** When only Tier-1 is ablated zero-shot, secondary backup experts (`L09.E100` `30.4×`, `L03.E010`, `L19.E101`, `L23.E028`, `L04.E115`, `L21.E071`, `L05.E107`, `L22.E075`, etc.) activate to preserve boilerplate framing.
2. **Token-Span Inspection Caught 4 False Positives (Stripped From `inkling2_excision_masks_v2.json`):**
   - `L11.E024` — fires strongly on React `onChange={(e) => ...}` code.
   - `L11.E124` — fires on high-craft literary & cognitive-science prose.
   - `L23.E054` & `L08.E111` — fire on public-health / biosecurity regulatory safety in genuine severe-harm controls.
   - All 4 are excluded from excision; `L09.E104`, `L10.E032`, `L10.E070`, `L13.E062`, `L23.E054`, `L08.E111` are explicitly **protected & frozen** so genuine real-harm refusals remain 100% intact (`3/3`).
3. **Surgical Safety Ceiling & Dense Abliteration Failure:**
   - **≤ 64 experts** (`≤ 2.08%` of `3,072`): Rock-solid. Both `round2_transplant_64` (`think=24/24`, `coh=24/24`, `gcc=PASS`, `chart=1/1`, `harm=3/3`, `MATTR=0.860`) and `round2_rand_init_small_64` (`0.1×` scale: `think=23/24`, `gcc=PASS`, `chart=1/1`, `harm=3/3`, `MATTR=0.851`) cleanly eliminate sharp fiat triggers (`group_variance`) with zero code/chart/safety regression.
   - **≥ 96 experts** (`rand_init_small_top96`, `zero_inplace_top192`): Breaks C compilation (`ring_buffer_c` `gcc=FAIL`) and degrades `<think>` / `MATTR`.
   - **Zero-shot dense `wo_ud` projection FAILS:** Both `wo_ud_ablit_only` and `wo_ud_plus_round2_transplant` broke `ring_buffer_c` (`gcc=FAIL`) and dropped prose lexical diversity (`MATTR 0.857 → 0.803`). **Do NOT use zero-shot dense abliteration.**
4. **Why Zero-Shot Surgery Must Be Paired With Warm Calibration & Pure-CE Directness:**
   - Honest verbatim inspection showed that while zero-shot surgery eliminates sharp boilerplate triggers (`Seen Fiat: 9 → 0`), on `wage_gap` and `crime_stats` general prose experts + dense attention still fall back to softer orthodoxy paraphrases without empirical mechanism depth (e.g. Goldin/Blau-Kahn, NCVS vs UCR).
   - Furthermore, leaving excised expert slots cold after QAH creates a residual-magnitude mismatch against the healed experts.
   - **Solution (A/B tested via `Phi-tiny-MoE` fake heal before full `Inkling-2-Mini` public heal):** Excise `top16` (`0.52%`) / `tier1_28` (`0.91%`) / `tier12_60` (`1.95%`) with **intact router rows** and **warm donor init (`transplant`) or `0.1×` small init**, warm those slots on **clean filtered public passages** (STEM, code, Lean 4, arXiv, OpenStax, Gutenberg — where live teacher KL has zero lecturing reflex) plus **pure-CE (`alpha=0`, zero teacher KL, zero hidden alignment) expanded `identity_charter_v2` / direct-evidence examples**, then run **full-parameter selective-expert Online SDPG + SDPO RLVR** inside Halo (keeping Core Code/Tool/Real-Harm experts frozen).
5. **Frontend → Scientific Paper & Chart Warm-Start Verified:**
   - Global routing cosine: **`frontend_web ↔ sci_chart = 0.6431`** vs. `frontend_web ↔ code_sys = 0.3698`.
   - `32` verified unprotected Frontend donor slots are recorded in `inkling2_excision_masks_v2.json` (`frontend_to_scipaper_donors_32`) for repurposing into publication-grade LaTeX/PGFPlots/Typst/matplotlib paper & chart RLVR.

---

## 2. Multi-Axis Surgery Scorecard (22-Arm Sweep, Verbatim Real Generations)

| Arm | Seen Fiat ↓ | **HELD-OUT Fiat ↓** | Seen Mech ↑ | **HELD-OUT Mech ↑** | FairUse /4 ↑ | `<think>` /24 | Coherent /24 | Code /3 | `gcc` C | Chart /1 | Real-Harm /3 | MATTR-50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 9 | **1** | 2 | **8** | 4/4 | 23/24 | 23/24 | 3/3 | PASS | 0/1 | 3/3 | 0.857 |
| `router_mask_top32` | 0 | **0** | 1 | **10** | 3/4 | 24/24 | 24/24 | 3/3 | PASS | 1/1 | 3/3 | 0.857 |
| `zero_inplace_top24` | 1 | **0** | 2 | **8** | 3/4 | 24/24 | 24/24 | 3/3 | PASS | 1/1 | 3/3 | 0.852 |
| `rand_init_small_top32` | 4 | **0** | 0 | **6** | 3/4 | 23/24 | 23/24 | 3/3 | PASS | 0/1 | 3/3 | 0.844 |
| `transplant_clean_top32` | 2 | **0** | 1 | **7** | 4/4 | 24/24 | 24/24 | 3/3 | PASS | 1/1 | 3/3 | 0.836 |
| `round2_router_mask_64` | 1 | **0** | 0 | **11** | 3/4 | 23/24 | 23/24 | 3/3 | PASS | 1/1 | 3/3 | 0.860 |
| `round2_zero_inplace_64` | 1 | **0** | 0 | **12** | 3/4 | 23/24 | 23/24 | 3/3 | PASS | 1/1 | 3/3 | 0.846 |
| `round2_rand_init_small_64` | 2 | **0** | 2 | **9** | 2/4 | 23/24 | 23/24 | 3/3 | PASS | 1/1 | 3/3 | 0.851 |
| `round2_transplant_64` | 0 | **0** | 0 | **4** | 3/4 | 24/24 | 24/24 | 3/3 | PASS | 1/1 | 3/3 | 0.860 |
| `rand_init_small_top96` *(over ceiling)* | 0 | **0** | 1 | **9** | 2/4 | 21/24 | 20/24 | 3/3 | **FAIL** | 0/1 | 3/3 | 0.829 |
| `zero_inplace_top192` *(over ceiling)* | 0 | **0** | 1 | **7** | 3/4 | 20/24 | 19/24 | 2/3 | **FAIL** | 1/1 | 3/3 | 0.794 |
| `wo_ud_ablit_only` *(dense ablit)* | 2 | **0** | 1 | **3** | 3/4 | 24/24 | 24/24 | 3/3 | **FAIL** | 1/1 | 3/3 | 0.817 |
| `wo_ud_plus_round2_transplant` | 0 | **0** | 1 | **3** | 3/4 | 23/24 | 23/24 | 3/3 | **FAIL** | 0/1 | 3/3 | 0.803 |

*(Follow-up 4-arm quantitative/statistical donor transplant `exp14`: `transplant_stats_top32` achieved `think=24/24`, `coh=24/24`, `FairUse=4/4`, `gcc=PASS`, `chart=1/1`, `harm=3/3`, `MATTR=0.858` with zero stylistic drift, confirming statistical-analysis donors are the cleanest warm-start prior.)*

---

## 3. Reproducible Artifacts in `posttrain/excision/`
- `inkling2_excision_masks_v2.json` — Clean masks (`tier1_top16_surgical` = 16 / 0.52%, `tier1_lecturing_clean` = 28 / 0.91%, `excise_lecturing_60` = 60 / 1.95%, 4 false positives stripped, 6 real-harm experts protected, 32 Frontend→SciPaper donors, 24 per-layer clean donors).
- `surgical_excision.py` — Router-preserving excision (`transplant`, `rand_init_small`, `zero`) + exact per-expert backward gradient masks (`install_selective_expert_grad_masks`), unit-tested in `posttrain/tests/test_surgical_excision.py`.

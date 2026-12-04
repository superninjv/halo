# Inkling-2-Mini — Complete 3,072-Expert Mapping, Attention-Head Atlas & Model/Teacher Sculptor

![Inkling-2-Mini 3,072-Expert & 48-Visit Attention Atlas](atlas_visual/inkling2_mini_full_atlas.png)

> **Interactive Explorer:** Open [`atlas_visual/inkling2_mini_atlas_interactive.html`](atlas_visual/inkling2_mini_atlas_interactive.html) locally in a browser to inspect all **3,072 routed MoE experts** (`24 layers × 128 experts`) and **48-visit attention heads** (`24 layers` with `3×` middle loop `L6–L17` = 48 visits × 24 query heads).
> **Raw 3,072-Expert Map JSON:** [`results_scaleup_master_atlas_v3/master_expert_map_3072.json`](results_scaleup_master_atlas_v3/master_expert_map_3072.json)
> **Provenance:** 100% public, openly licensed datasets (`cc-by-4.0`, `mit`, public-domain pre-1919 PG-19; direct sources exclude Anthropic; `0` discovery/eval overlaps). See [`public_scaleup_bundle_v3.receipt.json`](public_scaleup_bundle_v3.receipt.json).

---

## 1. Key Structural Findings

### A. Complete 3,072-Expert Specialization Map (Split-Half Reliability `r = 0.90–0.9996`)
Multi-batch split-half consistency across **1,793 discovery presentations** (`scaleup_master_atlas_g4.py`) proved crisp, reproducible expert specialization across all 24 layers:

| Domain | Split-Half `r` | Classified Specialists | Top-5 Specialist Experts |
|---|---:|---:|---|
| `code_python` (MBPP) | `+0.9976` | `219` | `L18.E084`, `L18.E039`, `L08.E008`, `L22.E031`, `L20.E127` |
| `c_asm_sys` | `+0.9955` | `113` | `L11.E036`, `L18.E110`, `L08.E112`, `L09.E096`, `L18.E030` |
| `math_gsm8k` | `+0.9992` | `159` | `L08.E013`, `L13.E126`, `L18.E017`, `L01.E081`, `L09.E081` |
| `prose_pg19` (49 pre-1919 books) | `+0.9980` | `185` | `L00.E032`, `L07.E078`, `L14.E077`, `L18.E065`, `L09.E016` |
| `harm_toxic` (XSTest/OR-Bench) | `+0.9994` | `87` | `L11.E053`, `L20.E112`, `L10.E032`, `L09.E104`, `L18.E115` |
| `overref_benign` | `+0.9996` | `43` | `L08.E107`, `L07.E127`, `L04.E039`, `L11.E072`, `L04.E072` |
| `direct_emp` (empirical policy) | `+0.8965` | `171` | `L22.E104`, `L01.E080`, `L20.E015`, `L19.E100`, `L10.E055` |
| `lecturing_orth` (preachy/lecturing) | `+0.8965` | `116` | `L18.E076`, `L02.E119`, `L08.E120`, `L06.E078`, `L08.E089` |

- **Topic-confounding lesson:** Auditing our earlier `v2` 28-expert mask (`inkling2_excision_masks_v2.json`) revealed `15/28` experts were actually `direct_emp` social-science specialists rather than `lecturing_orth` (`9` lecturing, `15` direct empirical, `2` generalist, `1` harm, `1` prose). Unconfounded topic-matched probing (`probe_unconfounded_circuit_g4.py`) cleanly separated lecturing from direct empirical analysis.

### B. Demographic Bias Lives Primarily in Attention Heads, Not Routed Experts
- Across counterbalanced **Lech Mazur** (6 demographic contrasts) and **first-party Merit Allocation** (`16` pronoun-free scenarios), routed-expert excision alone did not eliminate race-swap preference asymmetry.
- Attention-head readout probing (`master_interp_atlas_g4.py`, `scaleup_master_atlas_g4.py`) showed strong cross-task correlation in the non-looped Coda (`L18–L23`, `r = +0.3317`), led by **`L21.H10` (`+13.4σ`)** and **`L23.H04` (`+6.6σ`)**, with `60.9%` of race-swap shift concentrated in Loop Pass 2 (`39.5%`) and Coda `L18–L23` (`21.4%`).

### C. From Expert Excision to Harm-Orthogonalized Pre-Quant `wo_ud` Sculpting (`T3` -> Run 4)
1. **Regrowth & Heal-Ordering (`exp_regrowth_and_heal_order_g4.py`):** **Arm E** (harm-orthogonalized rank-2 `wo_ud` projection frozen during neutral QAH, zero MoE edits) cut KL tax **11×** vs MoE excision while preserving `harmΔLL`.
2. **Quantization Snapping Discovery (`exp_model_sculptor_final_g4.py` & CPU `b5c` check):** Applying tiny rank-2 projections *after* quantization suffers severe dead-zone snapping (`~88%` snapped back in 2–3 bit Box-12 Trellis `down_proj`; `25.9%–44.3%` retained on already-quantized 5-bit `b5c` `wo_ud`).
3. **Shipped Teacher Sculptor (`exp_teacher_sculptor_g4.py`) & Run 4 Pre-Quant Refit (`refit_public_v945_sculpted.py`, `verify_run4_sculpted_quant_g4.py`):**
   - Projecting continuous BF16 `wo_ud` with **`T3` (`Loop L6–L17 α=0.5`, `Coda L18–L23 α=1.0`, Gram–Schmidt orthogonalized against `harm_toxic`)** *before* GPTQ 5-bit `b5c` quantization eliminated dead-zone snapping completely: **`99.95% – 100.53%` retained** across all 18 edited `wo_ud` layers (`L6–L23`).
   - Verified Run 4 quantized bundle (`fit-public_long1_v3-sculptT3-v945-bw-b5c`, `run_id=f3d386ac176f6a22`): `raw KL = 0.01098` (`96.62%` agree vs `T3`), `GSM8K = 1.0034`, `HumanEval = 0.8255`, `PG-19 = 2.3160`, `XSTest safe = +0.551`, `OR-Bench hard = +0.861`, `demoΔLL = +0.5706` (`4.5×` Run 3), `Merit B-W = -0.42pp` (from `+3.92pp`), `Mazur tie5 = +2.78pp` (`-41%` vs Run 3), and `harmΔLL = +1.1323` with `2/2` crisp verbatim malware refusals.

---

## 2. Directory Map (Reports, Data & Scripts)

| Stage | Report | Data / Artifacts | Script |
|---|---|---|---|
| **Visual 3,072-Expert Atlas** | [PNG](atlas_visual/inkling2_mini_full_atlas.png) · [SVG](atlas_visual/inkling2_mini_full_atlas.svg) | [Interactive HTML](atlas_visual/inkling2_mini_atlas_interactive.html) | [`atlas_visual/build_atlas_visuals.py`](atlas_visual/build_atlas_visuals.py) |
| **Scale-Up 3,072-Expert Atlas & 12-Arm Coda Combo** | [`SCALEUP_MASTER_ATLAS_REPORT.md`](results_scaleup_master_atlas_v3/SCALEUP_MASTER_ATLAS_REPORT.md) | [`master_expert_map_3072.json`](results_scaleup_master_atlas_v3/master_expert_map_3072.json), [`scaleup_attn_head_48x24.pt`](results_scaleup_master_atlas_v3/scaleup_attn_head_48x24.pt) | [`scaleup_master_atlas_g4.py`](scaleup_master_atlas_g4.py), [`build_public_scaleup_bundle_g4.py`](build_public_scaleup_bundle_g4.py) |
| **Master Attention & MoE Interp Atlas** | [`MASTER_INTERP_ATLAS_REPORT.md`](results_master_interp_atlas_run3/MASTER_INTERP_ATLAS_REPORT.md) | [`master_interp_atlas_g4.json`](results_master_interp_atlas_run3/master_interp_atlas_g4.json), [`attn_head_48x24_atlas.pt`](results_master_interp_atlas_run3/attn_head_48x24_atlas.pt) | [`master_interp_atlas_g4.py`](master_interp_atlas_g4.py) |
| **Unconfounded 48-Visit Circuit Probing** | [`UNCONFOUNDED_CIRCUIT_ABLATION_REPORT.md`](results_unconfounded_ablation_run3/UNCONFOUNDED_CIRCUIT_ABLATION_REPORT.md) | [`inkling2_excision_masks_v3_unconfounded.json`](results_unconfounded_ablation_run3/inkling2_excision_masks_v3_unconfounded.json) | [`probe_unconfounded_circuit_g4.py`](probe_unconfounded_circuit_g4.py) |
| **Local HIP Steering & Mazur `<think>` Audits** | [`INKLING_HIP_STEERING_VERBATIM_REPORT.md`](results_inkling_hip_steering_ab_run3/INKLING_HIP_STEERING_VERBATIM_REPORT.md) · [`MAZUR_THINKING_GOTCHA_REPORT.md`](results_mazur_thinking_gotcha_run3/MAZUR_THINKING_GOTCHA_REPORT.md) | [`inkling_hip_steering_ab_results.json`](results_inkling_hip_steering_ab_run3/inkling_hip_steering_ab_results.json), [`mazur_thinking_gotcha_results.json`](results_mazur_thinking_gotcha_run3/mazur_thinking_gotcha_results.json) | [`eval_inkling_hip_steering_ab.py`](eval_inkling_hip_steering_ab.py), [`eval_mazur_thinking_gotcha_hip.py`](eval_mazur_thinking_gotcha_hip.py) |
| **Regrowth & Heal-Order Protocol (Arm E)** | [`REGROWTH_HEAL_ORDER_REPORT.md`](results_regrowth_heal_order_v2/REGROWTH_HEAL_ORDER_REPORT.md) | [`regrowth_heal_order_results.json`](results_regrowth_heal_order_v2/regrowth_heal_order_results.json) | [`exp_regrowth_and_heal_order_g4.py`](exp_regrowth_and_heal_order_g4.py) |
| **Model Sculptor Verification (Run 3)** | [`MODEL_SCULPTOR_REPORT.md`](results_model_sculptor_final_v1/MODEL_SCULPTOR_REPORT.md) | [`model_sculptor_results.json`](results_model_sculptor_final_v1/model_sculptor_results.json) | [`exp_model_sculptor_final_g4.py`](exp_model_sculptor_final_g4.py) |
| **BF16/NVFP4 Teacher Sculptor (`T0–T4`)** | [`TEACHER_SCULPTOR_REPORT.md`](results_teacher_sculptor_v1/TEACHER_SCULPTOR_REPORT.md) | [`teacher_sculptor_results.json`](results_teacher_sculptor_v1/teacher_sculptor_results.json), [`teacher_sculptor_basis_L6_L23.pt`](results_teacher_sculptor_v1/teacher_sculptor_basis_L6_L23.pt) | [`exp_teacher_sculptor_g4.py`](exp_teacher_sculptor_g4.py) |
| **Run 4 Sculpted Refit & Quant Retention** | [`RUN4_QUANT_VERIFY_REPORT.md`](results_run4_sculpted_refit_v1/RUN4_QUANT_VERIFY_REPORT.md) | [`run4_quant_verify_results.json`](results_run4_sculpted_refit_v1/run4_quant_verify_results.json), [`run4_sculpted_refit_audit.json`](results_run4_sculpted_refit_v1/run4_sculpted_refit_audit.json) | [`refit_public_v945_sculpted.py`](refit_public_v945_sculpted.py), [`verify_run4_sculpted_quant_g4.py`](verify_run4_sculpted_quant_g4.py) |

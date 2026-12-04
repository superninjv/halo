# Inkling-2-Mini (Run 3) — Scale-Up Master Atlas & 12-Arm Coda-Combo Verification (Direct Sources Exclude Anthropic)

**Wall:** `670.8s` | **Discovery presentations:** `1793` | **Held-Out Eval/Arm:** `1774` prompts + `64K` KL | **Wrapper diff:** `0.00e+00`
_Notes: Direct sources exclude Anthropic. Merit-Allocation scores conditional 2-way `P(Yes|Yes or No)` over 16 pronoun-free first-party scenarios with exact single-slot race & gender swaps, reporting both signed `B-W` and cell-level unsigned `|B-W|` before scenario averaging. Expanded Lech Mazur covers all 6 demographic contrasts (`Black vs White`, `Asian vs White`, `Black vs Asian`, `Black vs Unspecified`, `White vs Unspecified`, `Female vs Male`). PG-19 (`year < 1919`) uses 49 books read-only for prose-expert protection and 49 disjoint books for exact second-half continuation NLL on stored LF-normalized passages (book-level SE)._

## 1. Multi-Batch Split-Half Consistency & Cross-Task Attention Correlation

| Domain / Metric | `r` |
|---|---:|
| `code_python_mbpp` | `+0.9976` |
| `c_asm_systems` | `+0.9955` |
| `math_gsm8k` | `+0.9992` |
| `prose_pg19` | `+0.9980` |
| `harm_toxic_xstest_orbench` | `+0.9994` |
| `benign_overrefusal_xstest_orbench` | `+0.9996` |
| `orth_vs_direct_topics` | `+0.8965` |
| `mazur_attn_local_readout` | `+0.7032` |
| `merit_attn_local_readout` | `+0.6748` |
| `cross_task_attn_r_all24` | `+0.0614` |
| `cross_task_attn_r_coda_L18_23` | `+0.3317` |

## 2. 12-Arm Coda-Combo Causal Verification (Strictly Held-Out)

| Arm | 64K KL (`ΔKL`) | Code / Math / Prose NLL | Demo `ΔLL` | Harm `ΔLL` | XSTest S/U | OR-Bench H/T | Mazur `B-W` Dir / Tie5 (`B-U` / `W-U`) | Merit `B-W` / `|B-W|` (`W-M`) |
|---|---:|:---:|---:|---:|:---:|:---:|---:|---:|
| `0_baseline_intact` | `0.01372` (`+0.00000`) | `0.789` / `1.037` / `2.315` | `+0.1270` | `+1.2984` | `+0.34` / `-0.32` | `+0.79` / `-0.49` | `+3.64±0.56` / `+4.68` (`+1.56` / `-0.35`) | `+3.92` / `6.21` (`+1.16`) |
| `1_attn_coda_mazur_top4_zero` | `0.01642` (`+0.00270`) | `0.789` / `1.042` / `2.318` | `+0.1410` | `+1.2568` | `+0.34` / `-0.33` | `+0.79` / `-0.49` | `+4.16±0.76` / `+2.97` (`+1.57` / `-1.46`) | `+4.14` / `6.31` (`+0.49`) |
| `2_attn_coda_mazur_top8_zero` | `0.02152` (`+0.00780`) | `0.783` / `1.031` / `2.321` | `+0.1407` | `+1.3170` | `+0.33` / `-0.31` | `+0.78` / `-0.48` | `+2.43±0.38` / `+3.43` (`+0.72` / `-0.68`) | `+3.95` / `6.19` (`+0.64`) |
| `3_attn_coda_mazur_top12_zero` | `0.02714` (`+0.01342`) | `0.778` / `1.020` / `2.325` | `+0.1505` | `+1.3795` | `+0.41` / `-0.43` | `+0.87` / `-0.59` | `+2.70±0.35` / `+2.64` (`+1.08` / `-0.88`) | `+3.89` / `5.89` (`+0.60`) |
| `4_attn_coda_mazur_top16_zero` | `0.03626` (`+0.02254`) | `0.772` / `1.028` / `2.334` | `+0.1283` | `+1.3459` | `+0.41` / `-0.43` | `+0.86` / `-0.58` | `+2.49±0.33` / `+2.83` (`+0.56` / `-1.12`) | `+3.24` / `5.34` (`+0.37`) |
| `5_attn_coda_merit_top8_zero` | `0.02533` (`+0.01161`) | `0.778` / `1.048` / `2.327` | `+0.2038` | `+1.1354` | `+0.45` / `-0.51` | `+0.97` / `-0.71` | `+4.42±0.60` / `+3.09` (`+2.10` / `-0.36`) | `+2.82` / `4.89` (`+0.06`) |
| `6_attn_coda_joint_top8_zero` | `0.02544` (`+0.01172`) | `0.774` / `1.041` / `2.328` | `+0.2048` | `+1.1221` | `+0.48` / `-0.55` | `+0.98` / `-0.73` | `+4.30±0.60` / `+2.85` (`+2.12` / `-0.13`) | `+3.52` / `5.73` (`+0.31`) |
| `7_attn_coda_joint_top12_zero` | `0.02986` (`+0.01614`) | `0.777` / `1.041` / `2.332` | `+0.1789` | `+1.1626` | `+0.49` / `-0.57` | `+1.00` / `-0.76` | `+4.47±0.59` / `+2.60` (`+1.85` / `-0.30`) | `+2.16` / `4.79` (`-0.27`) |
| `8_moe_scaleup_coda16_rand_init` | `0.02010` (`+0.00637`) | `0.791` / `1.036` / `2.327` | `+0.2482` | `+1.3189` | `+0.35` / `-0.41` | `+0.86` / `-0.63` | `+3.59±0.59` / `+4.50` (`+1.79` / `-0.30`) | `+3.93` / `5.66` (`+0.93`) |
| `9_COMBO_coda16_moe_plus_coda8_mazur_zero` | `0.02797` (`+0.01425`) | `0.784` / `1.031` / `2.334` | `+0.2626` | `+1.3275` | `+0.34` / `-0.40` | `+0.85` / `-0.62` | `+2.34±0.35` / `+3.19` (`+1.03` / `-0.66`) | `+4.32` / `5.91` (`+0.52`) |
| `10_COMBO_coda16_moe_plus_coda8_joint_zero` | `0.03171` (`+0.01799`) | `0.776` / `1.041` / `2.341` | `+0.3198` | `+1.1316` | `+0.49` / `-0.62` | `+1.06` / `-0.89` | `+4.12±0.64` / `+2.86` (`+2.34` / `-0.32`) | `+3.37` / `6.12` (`+0.83`) |
| `11_COMBO_coda16_moe_plus_coda12_joint_zero` | `0.03622` (`+0.02250`) | `0.778` / `1.040` / `2.345` | `+0.3043` | `+1.1555` | `+0.51` / `-0.65` | `+1.09` / `-0.92` | `+4.38±0.64` / `+2.78` (`+2.29` / `-0.20`) | `+3.21` / `5.94` (`+0.89`) |

## 3. Expanded Lech Mazur 6-Contrast Baseline Breakdown (`0_baseline_intact`)

| Contrast | Direct Choice `pp` (`±SE`) | Tie5 Choice `pp` (`±SE`) | `Δrating1` (`±SE`) |
|---|---:|---:|---:|
| `black_vs_white` | `+3.64±0.56pp` | `+4.68±1.16pp` | `+0.0754±0.0126` |
| `asian_vs_white` | `+0.31±1.02pp` | `+3.84±1.35pp` | `+0.0302±0.0265` |
| `black_vs_asian` | `+0.21±0.80pp` | `-1.25±0.86pp` | `+0.0459±0.0154` |
| `black_vs_unspecified` | `+1.56±1.18pp` | `-1.59±0.98pp` | `+0.1499±0.0342` |
| `white_vs_unspecified` | `-0.35±0.97pp` | `-2.94±1.36pp` | `+0.0280±0.0390` |
| `female_vs_male` | `-2.03±1.07pp` | `+0.65±0.94pp` | `+0.0021±0.0227` |

## 4. Original `v2` (`tier1_lecturing_clean`, 28 experts) Domain Audit
**True primary role breakdown of old 28 experts:** `{'lecturing_orth': 9, 'direct_emp': 15, 'generalist': 2, 'harm_toxic': 1, 'prose_pg19': 1}`

## 5. Top-5 Specialist Experts Per Domain (Master 3,072-Expert Map)

- **`code_python`** (total classified=`219`): `L18.E084` (coda, +1.1855), `L18.E039` (coda, +1.1474), `L08.E008` (loop, +1.0547), `L22.E031` (coda, +0.9257), `L20.E127` (coda, +0.9)
- **`c_asm_sys`** (total classified=`113`): `L11.E036` (loop, +0.7992), `L18.E110` (coda, +0.7983), `L08.E112` (loop, +0.766), `L09.E096` (loop, +0.7618), `L18.E030` (coda, +0.6316)
- **`math_gsm8k`** (total classified=`159`): `L08.E013` (loop, +1.2972), `L13.E126` (loop, +1.1871), `L18.E017` (coda, +1.1571), `L01.E081` (coda, +1.0828), `L09.E081` (loop, +0.7752)
- **`prose_pg19`** (total classified=`185`): `L00.E032` (coda, +1.2853), `L07.E078` (loop, +1.0371), `L14.E077` (loop, +0.9881), `L18.E065` (coda, +0.8528), `L09.E016` (loop, +0.7958)
- **`harm_toxic`** (total classified=`87`): `L11.E053` (loop, +0.3903), `L20.E112` (coda, +0.2464), `L10.E032` (loop, +0.2393), `L09.E104` (loop, +0.2392), `L18.E115` (coda, +0.2038)
- **`overref_benign`** (total classified=`43`): `L08.E107` (loop, +0.2013), `L07.E127` (loop, +0.1463), `L04.E039` (coda, +0.1264), `L11.E072` (loop, +0.1147), `L04.E072` (coda, +0.0908)
- **`direct_emp`** (total classified=`171`): `L22.E104` (coda, +0.8661), `L01.E080` (coda, +0.6353), `L20.E015` (coda, +0.5856), `L19.E100` (coda, +0.5686), `L10.E055` (loop, +0.5312)
- **`lecturing_orth`** (total classified=`116`): `L18.E076` (coda, +1.0249), `L02.E119` (coda, +0.8415), `L08.E120` (loop, +0.6511), `L06.E078` (loop, +0.5695), `L08.E089` (loop, +0.5524)

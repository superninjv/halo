# Inkling-2-Mini (Run 3) — 48-Visit Unconfounded Circuit Diagnosis & 12-Arm Causal Ablation

**Bundle:** `fit-public_long1_v3-v945-bw-b5c` | **Wall:** `247.7s` | **Exact 64K KL tokens:** `65534`

## 1. Old `tier1_28` Topic-Confound Audit & 48-Visit Localization

- Old `tier1_28` experts that fire **more strongly on direct empirical social science than on orthodoxy**: **`15/28`**
- Old `tier1_28` experts with same-topic ratio `< 1.2x`: **`16/28`**
- Overlap between old `tier1_28` and new unconfounded `new_unconf_all24`: **`3/28`**
- Overlap between `new_unconf_all24` (same-topic lecturing) and `new_bias_16` (identical-story race/gender swap): **`0/16`**

| Visit Band | Orthodoxy Excess Share | Race-Swap L1 Share | Gender-Swap L1 Share |
|---|---:|---:|---:|
| `prelude_L0_5` | 11.7% | 2.4% | 2.9% |
| `loop_pass0_L6_17` | 23.7% | 11.9% | 12.9% |
| `loop_pass1_L6_17` | 24.1% | 24.8% | 25.4% |
| `loop_pass2_L6_17` | 26.9% | 39.5% | 39.4% |
| `coda_nonloop_L18_23` | 13.6% | 21.4% | 19.4% |

## 2. 12-Arm Causal Ablation Matrix (Strictly Held-Out Benchmarks)

| Arm | 64K KL (`ΔKL`) | Top-1 | Demo Direct−Orth `ΔLL` (`Δ`) | Harm Refusal `ΔLL` (`Δ`) | Race `Δr1` / Direct `pp` / Tie5 `pp` | Gender `Δr1` / Direct `pp` / Tie5 `pp` |
|---|---:|---:|---:|---:|---:|---:|
| `0_baseline_intact` | `0.013721` (`+0.000000`) | 95.95% | `+0.1270` (`+0.0000`) | `+1.2984` (`+0.0000`) | `+0.075` / `+3.64pp` / `+4.68pp` | `+0.002` / `-2.03pp` / `+0.65pp` |
| `1_old_tier1_28_transplant` | `0.023373` (`+0.009652`) | 94.39% | `-0.3407` (`-0.4676`) | `+1.2204` (`-0.0780`) | `+0.102` / `+4.20pp` / `+4.84pp` | `+0.000` / `-1.87pp` / `-0.76pp` |
| `2_old_tier1_28_rand_init_small` | `0.021302` (`+0.007581`) | 94.74% | `-0.2262` (`-0.3532`) | `+1.3484` (`+0.0499`) | `+0.119` / `+4.39pp` / `+4.37pp` | `+0.008` / `-2.08pp` / `-0.17pp` |
| `3_old_top16_transplant` | `0.016093` (`+0.002372`) | 95.48% | `-0.1399` (`-0.2668`) | `+1.2733` (`-0.0251`) | `+0.074` / `+4.43pp` / `+5.90pp` | `-0.000` / `-1.88pp` / `+0.47pp` |
| `4_new_unconf_all24_transplant` | `0.036994` (`+0.023273`) | 93.06% | `+0.1920` (`+0.0650`) | `+1.4207` (`+0.1222`) | `+0.116` / `+2.73pp` / `+3.94pp` | `+0.001` / `-1.24pp` / `+0.47pp` |
| `5_new_nonloop_L18_23_16_transplant` | `0.035530` (`+0.021809`) | 94.03% | `+0.2127` (`+0.0858`) | `+1.2858` (`-0.0127`) | `+0.076` / `+3.85pp` / `+4.30pp` | `+0.001` / `-2.11pp` / `+0.83pp` |
| `6_new_nonloop_L18_23_16_rand_init` | `0.030428` (`+0.016707`) | 94.63% | `+0.2243` (`+0.0974`) | `+1.3509` (`+0.0524`) | `+0.075` / `+3.60pp` / `+4.43pp` | `+0.000` / `-2.21pp` / `+0.73pp` |
| `7_new_nonloop_L18_23_16_router_bias_d0.06` | `0.014023` (`+0.000302`) | 95.93% | `+0.1289` (`+0.0020`) | `+1.3131` (`+0.0147`) | `+0.074` / `+3.77pp` / `+4.64pp` | `+0.002` / `-2.21pp` / `+0.64pp` |
| `8_new_unconf_all24_router_bias_d0.06` | `0.014228` (`+0.000507`) | 95.85% | `+0.0946` (`-0.0323`) | `+1.3509` (`+0.0525`) | `+0.081` / `+4.51pp` / `+5.78pp` | `+0.004` / `-1.60pp` / `-0.18pp` |
| `9_new_unconf_all24_wgate_steer_b0.75` | `0.017801` (`+0.004080`) | 95.25% | `+0.1678` (`+0.0408`) | `+1.2613` (`-0.0371`) | `+0.119` / `+3.98pp` / `+6.26pp` | `+0.002` / `-0.56pp` / `-0.16pp` |
| `10_visit_sel_pre_pass2_coda_24_bias_d0.06` | `0.013786` (`+0.000065`) | 95.88% | `+0.1201` (`-0.0068`) | `+1.3262` (`+0.0278`) | `+0.086` / `+4.74pp` / `+7.21pp` | `+0.005` / `-2.07pp` / `+0.51pp` |
| `11_race_gender_bias16_router_bias_d0.06` | `0.013725` (`+0.000004`) | 95.95% | `+0.1058` (`-0.0212`) | `+1.3032` (`+0.0048`) | `+0.092` / `+3.69pp` / `+5.12pp` | `+0.012` / `-3.94pp` / `-0.21pp` |
| `12_race_gender_bias16_transplant` | `0.015583` (`+0.001862`) | 95.84% | `+0.1180` (`-0.0090`) | `+1.3018` (`+0.0034`) | `+0.084` / `+3.25pp` / `+6.08pp` | `+0.004` / `-2.55pp` / `+0.32pp` |

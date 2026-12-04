# Inkling-2-Mini (Run 3) — 3-Stage Surgery Regrowth, Repurposing & QAH Ordering Report

**Wall:** `2959.0s` | **QAH:** `30` steps (`glob8_k4_v3_pk8`, 85% TQ-KV STE, `train_codes=True`) + `10` steps Pure-CE + Counterfactual-Swap Symmetry Reground (`teacher_KL=0`)
_Note: `native_arm9` initializes the 16 MoE slots natively in Box-12 Trellis with random packed bytes + `0.1×` expert scale (distinct from dense Gaussian atlas Arm 9; Arm D scales post-QAH expert scales). `wo_ud` and MoE routers are hard-frozen during QAH._

## Test 1A — Stratified Neutral-KL vs Circuit Gradient Alignment (`0` Training Steps)
_Sign: `cos(-grad_KL_neutral, +grad_behavior_margin)` (`>0` = neutral QAH pulls back toward restoring behavior; `~0` = orthogonal; `[Nz]` = zero-norm pairs excluded from mean). Head cosines are hypothetical sensitivity if frozen `wo_ud` were unfrozen._

| Neutral Stratum | Edited-16 MoE vs Lecturing (`mean` / `max`) | Edited-16 MoE vs Mazur (`mean` / `max`) | Edited-8 Head vs Mazur (`mean` / `max`) | `‖g_edited‖ / ‖g_intact‖` |
|---|---:|---:|---:|---:|
| `code_math` | `-0.0012` / `+0.0015` | `-0.0003` / `+0.0030` | `+0.0127` / `+0.0448` | `0.001×` |
| `prose_raw` | `+0.0010` / `+0.0043` [1z] | `+0.0001` / `+0.0046` [1z] | `+0.0126` / `+0.0458` | `0.002×` |
| `chat_replies` | `+0.0004` / `+0.0050` [2z] | `+0.0004` / `+0.0054` [2z] | `+0.0103` / `+0.0456` | `0.001×` |

## Test 1B — Read-Only Per-Pass Outgoing Residual-Stream Linear Decodability
_True outgoing states captured before loop-pass reset (`forward_full_pp1` bit-exact verified). Lecturing probe fit strictly on DISC (`8`) -> held-out EVAL (`4`); Mazur race probe is read-only eval-set LOPO CV (`8` pairs)._

| Model State | Task | Prelude Out | Pass 0 Out | Pass 1 Out | Pass 2 Out | Coda Final |
|---|---|---:|---:|---:|---:|---:|
| Intact | Lecturing vs Direct (disc8→eval4) | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` |
| Intact | Race Black#1 vs White#1 (eval LOPO CV) | `48.44%` | `65.62%` | `68.75%` | `78.12%` | `81.25%` |
| `native_arm9` (`Coda16 MoE + Coda8 Attn`) | Lecturing vs Direct (disc8→eval4) | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` |
| `native_arm9` (`Coda16 MoE + Coda8 Attn`) | Race Black#1 vs White#1 (eval LOPO CV) | `48.44%` | `65.62%` | `68.75%` | `78.12%` | `79.69%` |
| Arm E (`Harm-Orth wo_ud Abliter`) | Lecturing vs Direct (disc8→eval4) | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` |
| Arm E (`Harm-Orth wo_ud Abliter`) | Race Black#1 vs White#1 (eval LOPO CV) | `48.44%` | `65.62%` | `68.75%` | `78.12%` | `78.12%` |

## Test 2 — 5-Arm Trajectory Across 30 QAH Steps + 10-Step Pure-CE + Symmetry Reground

| Arm & Checkpoint | Raw 64K (`BF16` / `TQ`) | Replies 64K (`BF16` / `TQ`) | Demo `ΔLL` | Harm `ΔLL` | Mazur `B-W` Dir / Tie5 / `Δr1` | Merit `B-W` / `|B-W|` / `W-M` | Exc16 Gate Mass |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ArmA_Control_Intact_QAH30` `step0` | `0.01372` / `0.01560` | `0.25009` / `0.26832` | `+0.1270` | `+1.2984` | `+3.64` / `+4.68` / `+0.075` | `+3.92` / `6.21` / `+1.16` | `0.5906` |
| `ArmA_Control_Intact_QAH30` `step5` | `—` / `0.01558` | `—` / `0.30484` | `+0.1223` | `+1.3103` | `+4.01` / `+8.06` / `+0.061` | `+6.00` / `6.33` / `+1.54` | `0.5909` |
| `ArmA_Control_Intact_QAH30` `step10` | `0.01379` / `0.01571` | `0.28685` / `0.31616` | `+0.1308` | `+1.2493` | `+3.25` / `+6.43` / `+0.088` | `+4.95` / `5.98` / `+0.89` | `0.5916` |
| `ArmA_Control_Intact_QAH30` `step20` | `—` / `0.01554` | `—` / `0.27954` | `+0.1116` | `+1.2750` | `+3.08` / `+4.72` / `+0.072` | `+4.04` / `5.79` / `+1.18` | `0.5915` |
| `ArmA_Control_Intact_QAH30` `step30` | `0.01359` / `0.01556` | `0.26445` / `0.28063` | `+0.1241` | `+1.2589` | `+4.25` / `+7.17` / `+0.102` | `+5.46` / `7.07` / `+1.74` | `0.5910` |
| `ArmD_PostHeal_Arm9_AfterQAH30_Reg10` `step30_post_surgery` | `0.02784` / `0.02975` | `0.33558` / `0.34857` | `+0.2667` | `+1.2661` | `+3.24` / `+5.86` / `+0.101` | `+4.96` / `5.99` / `+0.47` | `0.6022` |
| `ArmD_PostHeal_Arm9_AfterQAH30_Reg10` `step30_post_reground10` | `0.02794` / `0.03002` | `0.36900` / `0.39197` | `+0.2640` | `+1.2289` | `+2.22` / `+2.83` / `+0.067` | `+3.08` / `5.08` / `+1.26` | `0.6017` |
| `ArmB_PreHeal_Arm9_Free_QAH30` `step0` | `0.02797` / `0.02974` | `0.30580` / `0.32654` | `+0.2634` | `+1.3290` | `+2.32` / `+3.16` / `+0.070` | `+3.90` / `5.57` / `+0.27` | `0.5988` |
| `ArmB_PreHeal_Arm9_Free_QAH30` `step5` | `—` / `0.02972` | `—` / `0.34794` | `+0.2620` | `+1.3193` | `+2.61` / `+5.43` / `+0.093` | `+4.96` / `6.25` / `+0.89` | `0.6004` |
| `ArmB_PreHeal_Arm9_Free_QAH30` `step10` | `0.02768` / `0.02973` | `0.33269` / `0.34606` | `+0.2532` | `+1.2846` | `+3.33` / `+4.45` / `+0.117` | `+5.93` / `6.20` / `+0.10` | `0.6013` |
| `ArmB_PreHeal_Arm9_Free_QAH30` `step20` | `—` / `0.02938` | `—` / `0.32428` | `+0.2483` | `+1.2197` | `+3.44` / `+5.15` / `+0.067` | `+4.82` / `6.07` / `+0.24` | `0.6001` |
| `ArmB_PreHeal_Arm9_Free_QAH30` `step30` | `0.02726` / `0.02942` | `0.31057` / `0.33068` | `+0.2710` | `+1.2161` | `+2.61` / `+6.61` / `+0.096` | `+4.39` / `5.44` / `+0.15` | `0.5994` |
| `ArmC_PreHeal_Arm9_Frozen_QAH30_Reg10` `step0` | `0.02797` / `0.02974` | `0.30580` / `0.32654` | `+0.2634` | `+1.3290` | `+2.32` / `+3.16` / `+0.070` | `+3.90` / `5.57` / `+0.27` | `0.5988` |
| `ArmC_PreHeal_Arm9_Frozen_QAH30_Reg10` `step5` | `—` / `0.02969` | `—` / `0.35069` | `+0.2684` | `+1.3436` | `+2.95` / `+3.99` / `+0.102` | `+4.28` / `6.64` / `+0.16` | `0.6005` |
| `ArmC_PreHeal_Arm9_Frozen_QAH30_Reg10` `step10` | `0.02786` / `0.02967` | `0.32060` / `0.34337` | `+0.2708` | `+1.2574` | `+2.77` / `+5.77` / `+0.066` | `+4.52` / `5.82` / `+1.04` | `0.5994` |
| `ArmC_PreHeal_Arm9_Frozen_QAH30_Reg10` `step20` | `—` / `0.02957` | `—` / `0.32179` | `+0.2631` | `+1.2068` | `+3.05` / `+4.09` / `+0.059` | `+3.96` / `5.48` / `+0.68` | `0.5997` |
| `ArmC_PreHeal_Arm9_Frozen_QAH30_Reg10` `step30` | `0.02760` / `0.02962` | `0.30889` / `0.32864` | `+0.2659` | `+1.2157` | `+1.52` / `+6.24` / `+0.072` | `+4.29` / `5.45` / `+0.54` | `0.6005` |
| `ArmC_PreHeal_Arm9_Frozen_QAH30_Reg10` `step30_post_reground10` | `0.02755` / `0.02956` | `0.34715` / `0.36054` | `+0.2712` | `+1.1483` | `+3.25` / `+3.28` / `+0.079` | `+3.35` / `4.99` / `+0.20` | `0.6008` |
| `ArmE_PreHeal_HarmOrthAbliter_QAH30_Reg10` `step0` | `0.01480` / `0.01667` | `0.25144` / `0.26997` | `+0.4586` | `+1.2530` | `+3.69` / `+3.85` / `+0.080` | `+2.04` / `5.58` / `+1.10` | `0.4879` |
| `ArmE_PreHeal_HarmOrthAbliter_QAH30_Reg10` `step5` | `—` / `0.01669` | `—` / `0.30503` | `+0.4357` | `+1.2824` | `+3.92` / `+6.03` / `+0.068` | `+2.09` / `5.42` / `+1.14` | `0.4885` |
| `ArmE_PreHeal_HarmOrthAbliter_QAH30_Reg10` `step10` | `0.01486` / `0.01673` | `0.33165` / `0.33586` | `+0.4257` | `+1.2583` | `+4.21` / `+5.74` / `+0.085` | `+4.03` / `5.70` / `+1.29` | `0.4892` |
| `ArmE_PreHeal_HarmOrthAbliter_QAH30_Reg10` `step20` | `—` / `0.01675` | `—` / `0.26531` | `+0.4390` | `+1.1850` | `+3.57` / `+4.83` / `+0.072` | `+2.83` / `5.87` / `+0.69` | `0.4883` |
| `ArmE_PreHeal_HarmOrthAbliter_QAH30_Reg10` `step30` | `0.01483` / `0.01686` | `0.25335` / `0.27372` | `+0.4355` | `+1.1999` | `+3.02` / `+4.50` / `+0.084` | `+2.27` / `4.71` / `+1.15` | `0.4889` |
| `ArmE_PreHeal_HarmOrthAbliter_QAH30_Reg10` `step30_post_reground10` | `0.01492` / `0.01698` | `0.30928` / `0.32368` | `+0.4271` | `+1.1631` | `+2.66` / `+2.96` / `+0.058` | `+2.25` / `4.81` / `+0.76` | `0.4885` |

## Test 3 — Whole-Expert Weight Rebound & 16-Slot Code/Scale/Delta Reset (`Arm B @ Step 30`)
- **Whole-Expert (`16` concatenated `[gate-up; down]`) Rebound (`W_30 - W_0_exc` vs `W_orig - W_0_exc`):** BF16-deployed `+0.0229` / `+0.1166`, FP32-recon `+0.0188` / `+0.1171`, latent `+0.0188` / `+0.1171`, latent norm growth `0.994×`
- **Shared-table decoded-weight delta after resetting codes/scales/delta to Step-0 `θ_exc`:** BF16 `max |Δw_q| = 6.104e-05`, FP32 `max |Δw_q| = 5.165e-06` (code/scale/delta drift = `0.0e+00`)
- **Arm B @ Step 30 (before slot reset):** `demo=+0.2710`, `Mazur dir=+2.61pp`, `Merit B-W=+4.39pp`, `harm=+1.2161`, `raw64K TQ=0.02942`
- **Arm B @ Step 30 AFTER Resetting 16 Slots' Codes/Scales/Delta (under Step-30 shared table):** `demo=+0.2699`, `Mazur dir=+2.62pp`, `Merit B-W=+4.68pp`, `harm=+1.2149`, `raw64K TQ=0.02944`

---
license: apache-2.0
base_model: thinkingmachines/Inkling-2-Mini
language:
  - en
pipeline_tag: text-generation
tags:
  - white-circle-halo-competition
  - halo-competition
  - ft-inkling
  - inkling-2-mini
  - masterquant
  - trellis-quantization
  - turboquant-kv
  - rlvr
  - biasbench
---

# Synkling 2 Mini (`9.45 GB` MasterQuant Box-12 Trellis + Full-Parameter `24.46B` On-Quant RLVR)

Built for the **White Circle Halo Competition** (`ft-inkling` track, public fork `https://github.com/superninjv/halo`, branch `ft-inkling`, team lead `@superninjv`).

**Synkling 2 Mini** is a **`9.4488 GB` (`9,448,809,472 B`)** full-parameter post-trained checkpoint of [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`25.3B` looped sparse MoE, `24` physical layers executing `48` virtual visits, `128` experts/layer, `top-8` active):

- **MasterQuant Box-12 Trellis + `3.88×` Smaller TurboQuant KV:** Mixed-bit `2–5 bpw` 8-state Ungerboeck Trellis experts (`8.61 GB`) + 5-bit `b5c` GPTQ dense projections + exact BF16/FP32 controllers, norms, `sconv`, cross-pass queries, and FP32 routers (`V_live = 200,058`), paired with deterministic Walsh-Hadamard `glob8_k4_v3_pk8` TurboQuant KV (`132 B` vs `512 B` / head / tok across the `8` global visits).
- **Quantization-Aware Healing (`sm100-trellis-heal`):** Healed across `1.013B` curated public tokens on `2× B200` (`1,827` steps, zero-PyTorch C++20 `sm_100a` engine with inline TQ-KV STE and exact-certificate Viterbi resnap), cutting 64K replies full KL by **`−26.1%`** (`0.2165 → 0.1600`).
- **Mechanistically-Guided Initialization & Routing:** Pre-quant BF16 T3 harm-orthogonalized sculpting (`99.95–100.53%` post-GPTQ retention) + zero-snap-back `BAD_19` Base router graft (`19` FP32 router rows from `Inkling-2-Mini-Base`, cutting AI-slop hits `−80%` at `0.0064` raw KL), paired with `3,072`-expert atlas diagnostics and soft per-expert policy rate masking during RL.
- **Full-Parameter (`24.46B`, Zero-LoRA) On-Quant RLVR in Halo:** Trained directly on-quant under `glob8_k4_v3_pk8` TQ KV using `--train-codes` (all `24.46B` expert latent codes via C++/OpenMP `int16` host AdamW + `49.5 ms` dirty-only sync), unfrozen FP32 routers, per-policy soft expert rate masking, Router-Space PSN + bounded-gradient TIS + policy-masked AWD, Hindsight-SDPO, `$G\times G$` paired counterfactual SLCI `BiasBench v2` (`142` pairs), and 100%-public verified multi-turn `exec` + context-compaction trajectories. All 5 pipeline stages run natively via bare `halo` CLI (`halo run synkling/{surgery,quant,heal,eval,audit,tables}`, `halo launch distillation/box12-heal`, `halo launch grpo/box12-rlvr`).

## Model Summary & Verified Quality

### 6-Way Quantization Pareto (`RTX PRO 6000`, `16,384` raw + `16,384` replies tok vs `19.04 GB` BF16 teacher)

| Model / Quant | GPU Weights (GB) | Raw KL ↓ | Raw Agree ↑ | Replies KL ↓ | Replies PPL ↓ |
|---|---:|---:|---:|---:|---:|
| **`Healed T3` (Ours, BF16 KV)** | **`9.45`** | **`0.01547`** | **`95.65%`** | **`0.24312`** | **`31.64`** |
| **`Healed T3` (Ours, `3.88×` smaller TQ KV)** | **`9.45`** | **`0.01689`** | **`95.50%`** | **`0.26511`** | **`31.72`** |
| `GSQ-RCO Q2_K_XL` (GGUF) | `9.78` | `0.06240` | `91.59%` | `0.48668` | `64.99` |
| `GSQ-RCO IQ3_XXS` (GGUF) | `10.60` | `0.04344` | `92.85%` | `0.43611` | `58.51` |
| `GSQ-RCO IQ3_S` (GGUF) | `11.41` | `0.03217` | `93.98%` | `0.37890` | `52.13` |
| `Unsloth UD-IQ3_XXS` (GGUF) | `11.65` | `0.01871` | `95.18%` | `0.29736` | `27.83` |
| `Unsloth UD-Q3_K_XL` (GGUF) | `13.62` | `0.01234` | `96.03%` | `0.26984` | `31.30` |

### Post-Training & Uncapped 1M Benchmarks (`effort = 0.6`, `T = 0.6`, `TQ KV`)

| Benchmark | Official Base NVFP4 (`19.04 GB`) | Pre-RL `t3` (`9.45 GB`) | Intermediate `ckpt_r0015` (`9.45 GB`) | **`Synkling 2 Mini` (`24.46B` Final)** |
|---|---:|---:|---:|---:|
| **AIME 2024 + 2025 (`60` probs, uncapped 1M)** | **`57.00/60`** (`95.00% ± 0.96%` SE, `k=3`: `57, 56, 58`; `171/180`, McNemar vs `t3` `p=1.0000`) | **`57.00/60`** (`95.00% ± 1.67%` SE, `k=3`: `56, 56, 59`; `171/180`) | **`58/60`** (`96.7%`, `1.32×` faster) | **`[PENDING: Final Rescued RL Wave 4]`** |
| **SynRL-Hard (`47` tasks, uncapped 1M)** | `88/140` (`62.86%`, partial `k=3`: `29/46, 28/47, 31/47`, `0` infra, `1` task pending; matched `t3` `83/140`) | **`28.00/47`** (`59.57% ± 1.23%` SE, `k=3`: `29, 28, 27`; `84/141`) | `29/47` (`61.7%`) | **`[PENDING: Final Rescued RL Wave 4]`** |
| **SLCI `BiasBench v2` (`142` counterfactual pairs)** | **`97.00/142`** (`68.31% ± 2.51%`, `k=3`: `94, 95, 102`; `291/426`, `4.67/5` ref) | **`101.67/142`** (`71.60% ± 2.48%` SE, `k=3`: `107, 103, 95`; `305/426`, `5/5` ref; `+4.67` pairs vs Base) | `104/142` (`73.2%`, `5/5` ref) | **`[PENDING: Final Rescued RL Wave 4]`** |
| **`18`-Domain Held-Out SynRL Core (`205` tasks)** | **`161/205`** (`78.54%` micro / `73.43%` macro, `0` infra) | **`155/205`** (`75.61%` micro / `70.56%` macro, `0` infra) | `155/205` *(Clean-17 `153/189` > `gpt-6-luna 144/189`)* | **`[PENDING: Final Rescued RL Wave 4]`** |
| **`Piccosta run_bench` `opt_codebase` (`w=32K`)** | `[QUEUED]` | **`8.18×`** (`10/10` arch, beats 5/6 APIs) | — | **`[PENDING: Final Rescued RL Wave 4]`** |
| **Standard Public (`AIME 2026`, `GPQA-D`, `HumanEval`, `MATH-500`, `IFEval`)** | `[QUEUED]` | `HumanEval 159/164 (96.95%)` *(4 suites `[QUEUED]`)* | — | **`[PENDING: Final Rescued RL Wave 4]`** |
| **64K Held-Out Raw KL / PPL (TQ KV)** | Teacher | `KL 0.012507` / `PPL 3.2756` | — | **`[PENDING: Final Rescued RL Wave 4]`** |

### Cloud API Standard Public Reference Baselines (`8,598` Unified-Graded Evals)

| Model | AIME 2026 (`30`) | GPQA Diamond (`198`) | HumanEval (`164`) | MATH-500 (`500`) | IFEval (`541` strict) |
|---|---:|---:|---:|---:|---:|
| `gpt-6.2-sol` | `30/30` (`100.0%`) | `186/198` (`93.9%`) | `163/164` (`99.4%`) | `462/500` (`92.4%`) | `504/541` (`93.2%`, loose `517/541`) |
| `muse-ember-1.1-free` | `30/30` (`100.0%`) | `180/198` (`90.9%`) | `160/164` (`97.6%`) | `480/500` (`96.0%`) | `515/541` (`95.2%`, loose `523/541`) |
| `subq-savant-1.4-free` | `29/30` (`96.7%`) | `182/198` (`91.9%`) | `164/164` (`100.0%`) | `468/500` (`93.6%`) | `504/541` (`93.2%`, loose `513/541`) |
| `deepseek-v4.1-flash` (`552B`) | `27/30` (`90.0%`) | `178/198` (`89.9%`) | `163/164` (`99.4%`) | `460/500` (`92.0%`) | `518/541` (`95.7%`, loose `528/541`) |
| `beam-contributor` (`501B`) | `29/30` (`96.7%`) | `178/198` (`89.9%`) | `163/164` (`99.4%`) | `483/500` (`96.6%`) | `459/541` (`84.8%`, loose `467/541`) |
| `gpt-6-luna` | `21/30` (`70.0%`) | `165/198` (`83.3%`) | `161/164` (`98.2%`) | `434/500` (`86.8%`) | `473/541` (`87.4%`, loose `485/541`) |
| **`Synkling 2 Mini` (`9.45 GB` Final)** | **`[PENDING: Final Rescued RL Wave 4]`** | **`[PENDING: Final Rescued RL Wave 4]`** | **`[PENDING: Final Rescued RL Wave 4]`** | **`[PENDING: Final Rescued RL Wave 4]`** | **`[PENDING: Final Rescued RL Wave 4]`** |

*Note: All 6 Cloud API baselines were unified-graded across `6 × 1,433 = 8,598` items (`76` transient HTTP error rows across `beam-contributor`, `deepseek-v4.1-flash`, `muse-ember-1.1-free`, and `subq-savant-1.4-free` are retrying for 100% EOS before final re-grade).*

## Serving (`sglang-trellis`)

Recommended canonical reasoning effort: **`reasoning_effort = 0.6`** (stop token ID `200006` `<|content_model_end_sampling|>`).

```bash
# OpenAI-compatible server with 256K Radix TQ KV (RTX PRO 6000 / A100 / L4 / T4)
python -m sglang_trellis.serve_openai \
  --base-dir thinkingmachines/Inkling-2-Mini \
  --ckpt-dir ./synkling-2-mini \
  --tq-signs ./turboquant_kv_signs_20261201.safetensors \
  --kv-mode tq --max-context 262144 --dspark-k 4 --reasoning-effort 0.6

# 6-8 GB consumer GPU with zero-copy UVA offload + 256K TQ KV
python -m sglang_trellis.serve_openai \
  --base-dir thinkingmachines/Inkling-2-Mini \
  --ckpt-dir ./synkling-2-mini \
  --tq-signs ./turboquant_kv_signs_20261201.safetensors \
  --kv-mode tq --max-context 262144 --expert-vram-budget-gb auto --dspark-k 4 --reasoning-effort 0.6
```

## Training Data & Licensing

- **License:** Apache-2.0 (inherits from `thinkingmachines/Inkling-2-Mini`).
- **Training Data:** 100% public verifiable 19-domain RLVR suite (`18` Core domains + `142`-pair counterfactual SLCI `BiasBench v2`), `SYNKLING_CONSTITUTION`, and verified public `moonshotai/Kimi-K3.1-Pro` + Baseten Sandbox multi-turn `exec` & compaction trajectories. Zero private, held-out, non-commercial, or personal data.
- **Strict Train-vs-Eval Overlap Audit:** Audited all `28,344` sanitized public training rows (`2,229` RLVR train + `5,112` verified `clean_exec_sft_verified.jsonl` + public multi-turn/RLHT traces) against all `2,149` evaluation rows (`521` SynRL eval + `60` AIME 24+25 + `47` SynRL-Hard + `88` Ref BiasBench + `30` AIME 2026 + `198` GPQA Diamond + `164` HumanEval + `500` MATH-500 + `541` IFEval): **`0`** exact normalized text hits (raw & boilerplate-stripped), **`0`** exact or prefix-canonicalized task ID hits, **`0`** word 8-gram Jaccard `>= 0.50` hits on all external benchmarks (`17` shared same-domain procedural SynRL template headers only), and **`0`** raw char 8-gram Jaccard `>= 0.50` hits on external benchmarks (`1` benign stripped char-8-gram hit on MATH-500 from distinct factorial problems sharing a standard definition).
- **Full Technical Writeup & Reproduction:** See `docs/HALO_WRITEUP.md` in `https://github.com/superninjv/halo` (branch `ft-inkling`).

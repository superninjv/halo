# Submission

## Track

- Track: `ft-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Category (optimization tracks): N/A (`ft-inkling` post-training track)
- Reference row (optimization tracks): `inkling2-mini-sft-lora-1gpu`
- Best-use tracks: `modal`, `baseten`, `nebius`
- Team lead: `@superninjv`
- Branch of the public fork that holds the final code: `ft-inkling`

## What changed and why

We built **Synkling 2 Mini**, an end-to-end **Quantize → Mechanistically Sculpt → Heal → Full-Parameter (`24.46B`, zero-LoRA) On-Quant RLVR** pipeline for `thinkingmachines/Inkling-2-Mini` integrated into Halo. We compress the `19.04 GB` looped MoE into a `9.4488 GB` Box-12 mixed-bit Trellis + `5-bit b5c` checkpoint with `3.88×` smaller (`4.59×` faster at 32K) `glob8_k4_v3_pk8` TurboQuant KV, heal it over `1.013B` public tokens in a zero-PyTorch C++20 `sm_100a` engine (`-26.1%` 64K replies KL), combine **Deep Expert Atlas v4** (`3,072` experts, `0` unmapped) + **`BAD_19` Base router graft** (`19` FP32 router rows, zero MLP weights, `0.0064` raw KL, `-80%` AI-slop) + **per-policy soft expert rate masking**, and run full-parameter `24.46B` on-quant RLVR + Hindsight-SDPO + paired counterfactual **`BiasBench v2`** (`142` pairs) + verified multi-turn `exec`/compaction SFT over the external **`19`-domain public SynRL manifest** (`2,229` train / `521` eval, `16` active non-saturated domains in `R60→R180`, read via `--tasks-dir` / `SYNRL_TASKS_DIR` with zero tasks vendored inside Halo) using fail-closed `RootlessBwrapSandbox` / `container_nobody` isolation, dirty-only `49.5 ms` actor code sync, and Router-Space PSN + policy-masked AWD.

## Result

- **Published final checkpoint (`JohnVaught/Synkling-2-Mini`):** Clean healed `9.4488 GB` Box-12 Trellis + TurboQuant KV checkpoint **`t3_qah_p3_final`** (`2.02×` smaller than `19.04 GB` Official Base NVFP4). Full-parameter `24.46B` Stage 4 on-quant RLVR ran and is wired end-to-end in Halo; we deliberately ship clean healed `t3_qah_p3_final` because `k=3` ablation showed grafting untrained-base router rows (`SAFE14 @ α=0.5`) lowered `BiasBench v2` symmetry (`95.33/142 = 67.14%` vs `101.67/142 = 71.60%`).
- **Verified `k=3` multi-seed parity (`RTX 6000 PRO`, uncapped `max_new=0`, `effort=0.6`, `T=0.6`, `top_p=0.95`, `seeds=20261213,20261214,20261215`, `0` infra errors):**
  - **Weight footprint & KV:** `19.04 GB` (`Inkling-2-Mini` Official Base NVFP4) → **`9.4488 GB`** (`2.02×` smaller); global KV `512 B → 132 B/head/tok` (`3.88×` smaller, `4.59×` faster at `32K`).
  - **Uncapped `BiasBench v2` (`142`-pair counterfactual symmetry + `5` refusal controls, `948` rollouts):** `9.45 GB` **`Synkling-2-Mini` = `101.67/142` (`71.60% ± 2.48%` SE; seeds `107, 103, 95`; `15/15 = 100%` refusal; `948/948` EOS; `2,259.3 tok/s`; `27.7 GiB` peak VRAM)** — **beats `19.04 GB` Official Base NVFP4 (`97.00/142 = 68.31% ± 1.77%` SE; seeds `94, 95, 102`; `14/15` refusal; `89.8 GiB` peak VRAM) by `+4.67` pairs (`+3.29 pp`) at half the weight size.**
  - **Uncapped `1M` AIME 2024+2025 (`n=60`, `180` rollouts):** `9.45 GB` **`Synkling-2-Mini` = `57.00/60` (`95.00% ± 1.67%` SE; seeds `56, 56, 59`; `171/172 = 99.42%` on EOS; `670.4 tok/s`; `1.588 Wh/solved`)** — exact tie with `19.04 GB` Official Base NVFP4 (**`57.00/60 = 95.00% ± 0.96%` SE; seeds `57, 56, 58`; McNemar `p=1.0000`**), while beating `9.78 GB` `GSQ-RCO-Q2_K_XL` GGUF (**`54/60 = 90.00%`**, `4.111 Wh/solved`) by **`+5.0 pp` at `2.6×` lower energy/solved**.
  - **Certified 64K QAH KL (`872,789` raw / `404,761` replies tok):** BF16 raw KL `0.011002 → 0.010524` (`96.69%` top-1), TQ raw KL `0.013101 → 0.012507` (`96.39%`), replies full KL `0.216523 → 0.159986` (`−26.1%`).
  - **Matched 6-Way Quant KL (`16,384` raw & replies tok vs `19.04 GB` BF16 teacher):** `healed_t3_bf16` (`9.45 GB`) raw KL **`0.01547`** (`95.65%`) / replies KL **`0.24312`**; `healed_t3_tq` (`9.45 GB` + `3.88×` smaller KV) raw KL **`0.01689`** (`95.50%`) / replies KL **`0.26511`** — beating public GGUFs up to `11.65 GB` (`UD-IQ3_XXS` `0.01871` raw / `0.29736` replies) and beating `13.62 GB` `UD-Q3_K_XL` on replies KL (`0.26984`).
  - **`18`-domain SynRL Core (`205` tasks):** `9.45 GB` **`Synkling-2-Mini` = `155/205` (`75.61%` micro / `70.56%` macro)** vs `19.04 GB` Base NVFP4 `161/205` (`78.54%`); beats `19.04 GB` Base on `subagent_delegation` (`8/8` vs `5/8`), `cli_terminal_variants` (`11/12` vs `10/12`), `kernels_self_runtime` (`10/12` vs `9/12`), `llm_research_eng` (`7/16` vs `6/16`), and beats `gpt-6-luna` (`153/205`).
  - **SynRL-Hard (`47` tasks, `k=3`):** `9.45 GB` **`Synkling-2-Mini` = `28.00/47` (`59.57% ± 1.74%`, seeds `29, 28, 27`)** vs `19.04 GB` Base NVFP4 `88/140` (`62.86%`).
  - **Multi-turn `piccosta run_bench` (`w=32K`, local `16 GB RX 9060 XT`):** `10/10` archaeology and **`8.18×`** speedup on `opt_codebase`, beating 5 of 6 frontier Cloud APIs (`gpt-6-luna` `7.27×`, `subq-savant-1.4` `4.35×`, `deepseek-v4.1-flash` `1.91×`, `muse-ember-1.1` `1.87×`, `beam-contributor` `1.26×`).
  - **RTX 6000 PRO Blackwell (`sm_120`) V13 single-stream serving (`9.45 GB`, `bs=1` DSpark `gamma=7, V=8`, `0` spills):** **`487.4 tok/s`** code-512 E2E (**`535.4 tok/s`** steady GPU decode at `8.937 ms/step`), **`278.3–282.6 tok/s`** math-512 E2E.

## How to reproduce

All 5 pipeline stages run natively from a fresh clone via bare `halo` CLI with zero `PYTHONPATH` or external runtime installs (`sglang-trellis` is vendored under `third_party/sglang_trellis_runtime/` as Apache-2.0):

```bash
# 1. Mechanistic Surgery & 3,072-Expert Atlas
halo run synkling/surgery -- {atlas|basis|sculpt-quant|excise|verify-sculpt|graft-info}

# 2. Sculpted MasterQuant Box-12 Quantization
halo run synkling/quant -- --config competition/box12_quant_config.yaml \
  --model-dir thinkingmachines/Inkling-2-Mini --data-dir "$CAL_DATA_DIR" \
  --work-root ./work/box12_quant --export-dir "$BOX12_QUANT_DIR"

# 3. Box-12 QAH Healing (PyTorch PP=2 or C++20/CUDA sm_100a engine -> produces shipped 9.45 GB checkpoint)
halo launch distillation/box12-heal competition/box12_heal_config.yaml --nproc 2 \
  --shipped-dir thinkingmachines/Inkling-2-Mini --fit-dir "$BOX12_QUANT_DIR" \
  --windows "$TRAIN_16K_PACK" --eval-windows "$HELD_64K_PACK" --output-dir ./out/synkling2_mini_healed
# or C++20 sm_100a engine: halo run synkling/heal -- --backend sm100

# 4. Full-Parameter 24.46B On-Quant RLVR (or Halo native environmental GRPO)
halo launch grpo/box12-rlvr competition/box12_rlvr_config.yaml \
  --base thinkingmachines/Inkling-2-Mini \
  --checkpoint "$BOX12_HEALED_DIR" \
  --dense "$BOX12_HEALED_DIR/dense.fit-attn-b5c-out-b5c-healed.safetensors" \
  --tasks-dir "$SYNRL_TASKS_DIR" \
  --atlas-path "$ATLAS_DIR/deep_expert_atlas_3072_v4.json" \
  --out ./out/synkling2_mini_rlvr

# 5. Live 3-Seed BiasBench v2 Evaluation, Fail-Closed Privacy Audit, and Audited Benchmark Tables
halo run synkling/eval -- --model JohnVaught/Synkling-2-Mini --base thinkingmachines/Inkling-2-Mini \
  --biasbench-version v2 --tasks-dir "$SYNRL_TASKS_DIR" \
  --seeds 20261213,20261214,20261215 --out ./eval_out/synkling2_mini
halo run synkling/audit -- --self-test
halo run synkling/tables -- --results-root "$RESULTS_ROOT"
```

Runs on `1× RTX 6000 PRO` (`96 GB`, ~45 minutes per model for batched `k=3` multi-seed eval; PipelineRL training runs on `2× RTX 6000 PRO`, `<= 360` minutes).

## What it builds on

- `thinkingmachines/Inkling-2-Mini` and `thinkingmachines/Inkling-2-Mini-Base` (Apache-2.0)
- `whitecircle/halo` competition branch (`37fee13fca39a47b7ee4d3b357ec468f66b514ff`)
- `Synoros-io/sm100-trellis-heal` (`12a8734`, FSL-1.1-ALv2) and vendored `sglang-trellis` runtime under `third_party/sglang_trellis_runtime/` (Apache-2.0, for zero-install reproducibility)
- Public verification suites: `redstone-bench` (MIT), `rsie-bench` public tasks, `hunch-c` public C11 source, `piccosta` pinned static musl binary (`959ae89`), Harbor `0.28.0` (`terminal-bench/terminal-bench@4.1.0`), `HuggingFaceH4/aime_2024`, `math-ai/aime25`, `openai/openai_humaneval`, `openai/gsm8k`, `HuggingFaceH4/MATH-500`, `google/IFEval`
- Public distillation teacher: `moonshotai/Kimi-K3.1-Pro` via Baseten Model API + Baseten Sandboxes

## Limits

- Standard short-horizon benchmarks (`GSM8K` `100%`, `MATH-500` `98%`, `HumanEval` `96.95%`, synthetic `exec_task` `90.6%`) are near ceiling; real signal requires uncapped `1M` AIME 24+25, `142`-pair counterfactual `BiasBench v2`, `18`-domain SynRL Core, `SynRL-Hard`, multi-turn `piccosta run_bench`, matched 6-Way Quant KL, and certified 64K QAH KL.
- Training uses the external `19`-domain public SynRL manifest (`2,229` train / `521` eval; `16` active non-saturated domains in `R60→R180` after excluding 3 saturated domains: `piccosta_opt_long`, `slci_numeric_scaled`, `redstone_sim_rewrite`), read via `--tasks-dir` / `SYNRL_TASKS_DIR` with zero tasks vendored inside Halo; optional host-toolchain domains (`factorio`, `ontology_lean`) are omitted in minimal `container_nobody` images.
- Stage 5 native 2.75-bit packed-MMA runtime work (eliminating temporary FP8 weight expansion at high batch) is ongoing; HIP-Graph on ROCm 6.4 `gfx1200` is permanently disabled due to a driver GPU hang.
- Zero private, held-out, non-commercial, or personal datasets are included in the public submission checkpoint.

## Acknowledgment

- Rules read and accepted by: `@superninjv`, 2026-12-13

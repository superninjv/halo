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

- **Headline metrics (pending final `24.46B` 3-seed eval):** **`BiasBench v2` (`142`-pair counterfactual symmetry + `5` refusal controls)**, uncapped `1M` context **AIME 2024+2025** (`n=60`), **`18`-domain SynRL Core** (`205` tasks; `Clean-17 = 189`), **SynRL-Hard** (`47` tasks), multi-turn **`piccosta run_bench`** (`w=32K`, `piccosta_exec`), matched **6-Way Quant KL**, and certified **64K QAH KL** on `RTX 6000 PRO` (`effort=0.6`, `T=0.6`, `TQ KV glob8_k4_v3_pk8`, `seeds=20261213,20261214,20261215`).
- **Verified pre-RL & intermediate `24.46B` RLVR measurements (`verified_benchmark_tables_20261213.md`):**
  - Weight footprint & KV: `19.04 GB` (`Inkling-2-Mini` Official Base NVFP4) → **`9.4488 GB`** (`2.02×` smaller); global KV `512 B → 132 B/head/tok` (`3.88×` smaller, `4.59×` faster at `32K`).
  - Certified **64K QAH KL** (`872,789` raw / `404,761` replies tok): BF16 raw KL `0.011002 → 0.010524` (`96.69%` top-1), TQ raw KL `0.013101 → 0.012507` (`96.39%`), replies full KL `0.216523 → 0.159986` (`−26.1%`).
  - Matched **6-Way Quant KL** (`16,384` raw & replies tok vs `19.04 GB` BF16 teacher): `healed_t3_bf16` (`9.45 GB`) raw KL **`0.01547`** (`95.65%`) / replies KL **`0.24312`**; `healed_t3_tq` (`9.45 GB` + `3.88×` smaller KV) raw KL **`0.01689`** (`95.50%`) / replies KL **`0.26511`** — beating public GGUFs up to `11.65 GB` (`UD-IQ3_XXS` `0.01871` raw / `0.29736` replies) and beating `13.62 GB` `UD-Q3_K_XL` on replies KL (`0.26984`).
  - Uncapped `1M` **AIME 2024+2025** (`n=60`, same `1× RTX 6000 PRO` GPU): `k=3` multi-seed parity shows `9.45 GB` pre-RL `t3_qah_p3_final` **`57.00/60` (`95.00% ± 1.67%` SE, `171/180`)** ties `19.04 GB` Official Base NVFP4 **`57.00/60` (`95.00% ± 0.96%` SE, `171/180`, McNemar `p=1.0000`)**; intermediate **`ckpt_r0015_v14` (`9.45 GB`) = `58/60` (`96.7%`)** @ `554.4 tok/s` (`16.8 GiB` peak VRAM, `$8.50/1k` live rental), beating `19.04 GB` Official Base NVFP4 single-seed (`57/60 = 95.0%` @ `419.7 tok/s`, `87.7 GiB` SGLang alloc, `$10.33/1k`), `9.78 GB` `GSQ-RCO-Q2_K_XL` (`57/60`), and `501B` `beam-contributor` uncapped (`57/60`), while tying `gpt-6-luna` (`58/60`).
  - Uncapped **`BiasBench v2`** (`142`-pair counterfactual symmetry + `5` refusal controls): `k=3` multi-seed parity shows `9.45 GB` pre-RL `t3_qah_p3_final` **`101.67/142` (`71.60% ± 2.48%` SE, `305/426`, `5/5` ref)** beats `19.04 GB` Official Base NVFP4 **`97.00/142` (`68.31%`, `291/426`)** by **`+4.67` pairs (`+3.29 pp`)**; on single-seed live NVML runs, `t3_qah_p3_final` (`107/142 = 75.4%`, `5/5` ref @ `1,175.8 tok/s`, `14.8 GiB` peak VRAM) beats `19.04 GB` Base NVFP4 (`105/142 = 73.9%`, `5/5` ref), `501B` `beam-contributor` (`103/142 = 72.5%`, `5/5` ref), and `subq-savant-1.4` (`102/142 = 71.8%`, `5/5` ref), while approaching `muse-ember-1.1` (`108/142`, `2/5` ref) and `552B` `deepseek-v4.1-flash` (`109/142`, `5/5` ref); intermediate `ckpt_r0015_v14` = `104/142` (`73.2%`, `5/5` ref).
  - **`18`-domain SynRL Core** (`205` tasks; `Clean-17 = 189` excluding quarantined pre-fix `llm_research_eng`): `19.04 GB` Official Base NVFP4 = **`161/205`** (`78.5%`, `Clean-17 155/189 = 82.0%`), pre-RL `t3` = **`155/205`** (`75.6%`, `Clean-17 148/189 = 78.3%`); intermediate `ckpt_r0015_v14` **`155/205`** (`Clean-17 153/189 = 81.0%`), beating post-fix `gpt-6-luna` (`153/205`, `Clean-17 144/189 = 76.2%`).
  - **SynRL-Hard** (`47` tasks): full `k=3` multi-seed (`20261213..15`, `0` infra) pre-RL `t3_qah_p3_final` **`28.00/47` (`59.57% ± 1.74%`, seeds `29, 28, 27`)**; `Base NVFP4` `k=3` partial `140/141` **`88/140` (`62.86%`)** vs matched `t3` `83/140` (`59.29%`) (prior single-seed post-fix re-grade: `t3` `31/47`, intermediate `ckpt_r0015_v14` `29/47`, `Base NVFP4` `26/47`, `9.78 GB` `GSQ-RCO-Q2_K_XL` `25/47`).
  - Multi-turn **`piccosta run_bench`** (`w=32K`, `piccosta_exec`): pre-RL `t3_qah_p3_final` (`9.45 GB`, local `16 GB RX 9060 XT`) **`8.18×`** on `opt_codebase` (`10/10` archaeology), beating 5 of 6 frontier APIs (`gpt-6-luna` `7.27×`, `subq-savant-1.4` `4.35×`, `deepseek-v4.1-flash` `1.91×`, `muse-ember-1.1` `1.87×`, `beam-contributor` `1.26×`).
  - Final `24.46B` `--train-codes` post-RL `k=3` multi-seed parity table (`Base NVFP4 → t3 → Final RL`): **`[PENDING: Final Rescued RL Wave 4]`**.

## How to reproduce

All 5 pipeline stages run natively from a fresh clone via bare `halo` CLI with zero `PYTHONPATH` or external runtime installs (`sglang-trellis` is vendored under `third_party/sglang_trellis_runtime/` as Apache-2.0):

```bash
# 1. Mechanistic Surgery & 3,072-Expert Atlas
halo run synkling/surgery -- {atlas|basis|sculpt-quant|excise|verify-sculpt|graft-info}

# 2. Sculpted MasterQuant Box-12 Quantization
halo run synkling/quant -- --config competition/box12_quant_config.yaml \
  --model-dir <base> --data-dir <cal> --work-root <work> --export-dir <out>

# 3. Box-12 QAH Healing (PyTorch PP=2 or C++20/CUDA sm_100a engine)
halo launch distillation/box12-heal competition/box12_heal_config.yaml --nproc 2
# or: halo run synkling/heal -- --backend sm100

# 4. Full-Parameter 24.46B On-Quant RLVR (or Halo native environmental GRPO)
halo launch grpo/box12-rlvr competition/box12_rlvr_config.yaml
# or: halo launch grpo/environmental examples/grpo/environmental/inkling2/vllm/inkling2-mini-public-rlvr-full.yaml --nproc 2

# 5. Public Eval, Fail-Closed Privacy Audit, and Audited Benchmark Tables
halo run synkling/eval -- --controls --tasks-dir "$SYNRL_TASKS_DIR"
halo run synkling/audit -- --self-test
halo run synkling/tables -- --results-root <results_root>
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

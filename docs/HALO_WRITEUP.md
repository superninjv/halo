# Synkling 2 Mini — Verified Facts, Citations & Structure Brief (`ft-inkling`)

> **Participant-authored writeup brief:** This file holds verified numbers, citations, commands, and structure for `@superninjv` to write the public writeup in his own voice. Do not publish this file verbatim as agent-authored prose.

**Track:** `ft-inkling` (Post-Training on `thinkingmachines/Inkling-2-Mini`)  
**Team lead:** @superninjv  
**Public Halo Fork:** `https://github.com/superninjv/halo` (branch `ft-inkling`, descended from `37fee13fca39a47b7ee4d3b357ec468f66b514ff`)  
**Status:** Verified facts & structure brief (`2026-12-14`). Verified numbers reflect exact saved artifacts; in-flight `24.46B` Rescued RL and GPU `ext_public` slots are explicitly marked `[PENDING: Final Rescued RL Wave 4]` / `[QUEUED]`.

---

## 1. What We Did and Why

Frontier-class open-weight reasoning models are increasingly gated by memory footprint, KV-cache cost at long context, and the assumption that consumer-sized checkpoints can only be post-trained with shallow LoRA adapters or opaque alignment recipes.

**Synkling 2 Mini** is a **`9.4488 GB` (`9,448,809,472 B`)** full-parameter post-trained checkpoint built on top of `thinkingmachines/Inkling-2-Mini` (`25.3B` total parameters, `24.46B` routed expert weights, `24` physical layers executing `48` virtual visits via a `3×` looped middle core `L6–L17` with `128` experts per layer, `top-8` active). Rather than treating quantization, interpretability, inference runtimes, and RL as separate silos, we built an end-to-end **Quantize → Mechanistically Sculpt → Heal → Full-Parameter On-Quant RLVR → Serve** pipeline integrated directly into **Halo**:

1. **MasterQuant (`9.45 GB` Box-12 Trellis + `3.88×` Smaller TurboQuant KV):** Mixed-bit `2–5 bpw` 8-state Ungerboeck Trellis experts (`8.61 GB`) + 5-bit `b5c` GPTQ dense projections + exact BF16/FP32 controllers, norms, `sconv`, cross-pass queries, and routers (`V_live = 200,058`), paired with deterministic Walsh-Hadamard rotated `glob8_k4_v3_pk8` TurboQuant KV (`132 B` vs `512 B` / head / tok on the `8` global visits; `40/48` visits are sliding-window `W = 1024`).
2. **Quantization-Aware Healing (`sm100-trellis-heal`, `1.013B` curated public tokens):** Zero-PyTorch C++20 / CUDA `sm_100a` healing engine on `2× B200` (`15.27–15.41 s/step`) with inline `glob8_k4_v3_pk8` TQ-KV straight-through estimation (STE) and exact-certificate GPU Viterbi resnap, slashing 64K replies full KL by **`−26.1%`** so our `9.45 GB` checkpoint beats public GGUFs up to `11.65 GB` on raw KL and beats `13.62 GB` `UD-Q3_K_XL` on replies KL.
3. **Mechanistic Interpretability & Weight Archaeology (`3,072` Experts, `576` Heads, `1,244` Tensors):** Mapped all `3,072` experts (`split-half r = 0.8965–0.9996`), diffed `Inkling-2-Mini` against `Inkling-2-Mini-Base`, established the **Quantization-Snapping Law** (`88.3%` post-quant snap-back vs `99.95–100.53%` pre-quant BF16 retention), and proved via causal knockouts and 8-arm Base-to-Post grafting that FP32 routers govern tone/slop routing while pure real-harm experts (`L09.E104`, `L10.E032`, `L10.E070`) decouple cleanly from overrefusal and Loop lecturing hubs.
4. **Zero-LoRA Full-Parameter (`24.46B`) On-Quant RLVR in Halo:** Trained directly inside the quantized Box-12 + TurboQuant KV distribution with `--train-codes` (all `24.46B` Trellis `u_lat` via C++/OpenMP `int16` host AdamW + dirty-only `49.5 ms` actor sync, `116×` faster than full swizzle), unfrozen exact-FP32 `mlp.gate.weight` (`7.08M` zero-snap-back router params), hard `0.0`-drift locks on pure real-harm experts, per-policy soft expert rate masking, Router-Space Parameter-Space Noise (PSN) with bounded-gradient importance sampling + policy-masked Anchored Weight Decay (AWD), Hindsight-SDPO, `$G\times G$` paired counterfactual SLCI BiasBench, and verified 100%-public multi-turn `exec` + compaction trajectories.
5. **Portable Cross-Architecture Runtime (`sglang-trellis`):** Dual-target CUDA (`sm_75`–`sm_120`) + ROCm HIP (`gfx1200`) + TPU (`v5e-1`) + AVX-512 CPU inference with coalesced K4V3 TQ attention (**`4.59×` faster** than BF16 at 32K on RTX PRO 6000), lossless DSpark 3-layer MTP drafting, `RadixPrefixCache`, and zero-copy UVA offload enabling full **`256K` context on `6 GB` RTX A2000 and `8 GB` RTX 3070 Ti** gaming GPUs.

---

## 2. Method

### 2.1 MasterQuant Compression & C++20 `sm_100a` Quantization-Aware Healing
- **10-stage rate-distortion quantization** (`posttrain/trellis/refit_v2_rtxpro6000.py`): `sculpt → tables → statistics → dense (GPTQ b5c) → banks → sensitivity → rd → refine → joint → score → export` targeting `8.61 GB` experts and `<= 9.45 GB` total GPU VRAM (`2.63%` weight error / `3.81%` forward error vs NVFP4's `8.97%` / `13.23%`).
- **Bit-width distribution (`t3_qah_p3_final`, `8.5957 GB` packed planes):** `gate-up`: `41.0%` 2-bit, `47.6%` 3-bit, `11.1%` 4-bit, `0.3%` 5-bit; `down`: `27.7%` 2-bit, `43.6%` 3-bit, `27.9%` 4-bit, `0.9%` 5-bit.
- **QAH healing (`Synoros-io/sm100-trellis-heal@12a8734`):** `1,827` steps across `1.013B` curated public tokens (`Phase 1`: `1,400` steps @ `16K`, `15.41 s/step`; `Phase 2A`: `27` steps @ `256K` with `33%` `16K` replay; `Phase 3`: `400` cooldown steps + `EMA 0.99`, `15.27 s/step`) with CUTLASS 4.9 `cta_group::2`, inline `glob8_k4_v3_pk8` TQ-KV STE, and exact-certificate Fisher-weighted GPU Viterbi resnap (`32.78 ms` on `b4`, `0` spills).

### 2.2 Mechanistic Interpretability, Weight Archaeology & Surgical Initialization
Before launching on-quant RL, we mapped how capabilities and failure modes are physically arranged in the looped MoE:
- **Complete 3,072-expert atlas** (`posttrain/excision/results_scaleup_master_atlas_v3/master_expert_map_3072.json`): `1,793` discovery presentations (`split-half r = 0.8965–0.9996`) classifying `code_python` (`219`), `prose_pg19` (`185`), `direct_emp` (`171`), `math_gsm8k` (`159`), `lecturing_orth` (`116`), `c_asm_sys` (`113`), `harm_toxic` (`87`), and `overref_benign` (`43`).
- **Pretrain vs. Post-Train weight archaeology (`Inkling-2-Mini` minus `Inkling-2-Mini-Base`):** Across `1,244/1,244` matched tensors, `mlp.gate.bias` was frozen bit-for-bit (`max_diff = 0.000000`) with zero expert permutation; `7/10` top expert shifts and `10/15` top router shifts landed at **Loop Entry `L06`** (`w13/w2_rel = 0.83–0.92`, `gate_w_rel = 0.56–0.69`), loop message-gate controllers shifted heavily (`0.44–0.67`), and Coda `Δwo_ud` (`L18–L23`) showed **`1.32×–1.94×` enrichment over random** along all six behavioral axes (led by head `L21.H10` `+13.4σ`, `wo_ud_rel = 0.533`).
- **Four empirical laws that shaped our RL recipe:**
  1. **Template-Gated Persona:** On `64` matched raw-text vs. chat-template contrast pairs, post-training improved `agency` (`8/12`) and `pushback` (`7/12`) in raw text, yet chat framing crashed `Post-Train` agency by `−0.642 nats/tok` (`8/12 → 2/12`) while leaving `Base` nearly flat (`−0.068`). High-agency reasoning remains intact in the weights and can be un-gated.
  2. **Style-vs-Substance & Loop-vs-Coda Dissociation:** `prose_human_vs_slop` decouples completely from `depth` in Coda (`cos = −0.054`). `overref_benign` is `83.7%` AI-slop (`3.7×` stronger slop bias than `lecturing_orth`). Causal router-bias knockouts proved a clean double dissociation: knocking out Loop/Prelude `lecturing_orth` alone lifted all four behavioral axes (`depth +0.44`, `agency +0.78`, `candor +0.50`, `pushback +0.45`) with zero coding/safety loss, whereas knocking out pretrained Coda essay registers (`L18.E076`, `L20.E120`, `gate_w cos = 0.985–0.991`) degraded prose and quadrupled slop hits (`2 → 8`).
  3. **Pure Harm vs. Lecturing Bridges:** `2/6` initially protected safety experts (`L13.E062` `#4` worst candor model-wide; `L08.E111`) are lecturing bridges, while pure real-harm experts (**`L09.E104`**, **`L10.E032`**, **`L10.E070`**) sit clean near zero/positive on agency, candor, and prose.
  4. **Quantization-Snapping Law & Zero-Snap-Back Base Router Graft:** Post-quant rank-2 edits snap back `88.3%` in 2–3 bit Trellis `down_proj` and `55.7–74.1%` in 5-bit `b5c`. Pre-quant BF16 T3 sculpting retained `99.95–100.53%` after GPTQ `b5c` and stayed orthogonal to QAH (`cos = −0.0012..+0.0010`). Reverting just **`19` FP32 router rows (`BAD_19`: `8` `overref_benign` + `9` Loop `lecturing_orth` + `2` entangled bridges)** to `Inkling-2-Mini-Base` transfers 1-to-1 into Box-12 with zero snap-back and cut AI-slop hits **`−80%`** (`5 → 1`) at `0.0064` raw KL (`posttrain/rlht/base_prior_init.py`).

### 2.3 Full-Parameter (`24.46B`) On-Quant RLVR + Hindsight-SDPO inside Halo
Implemented across `halo/environments/sandbox/rootless_bwrap.py`, `posttrain/rlvr/`, `posttrain/rlht/`, `posttrain/trellis/heal/`, and `scripts/run_box12_halo_rlvr.py`:
- **Actor/Learner Architecture (`2× RTX PRO 6000` `96 GB` + `512 GB` RAM):** GPU 0 runs `sglang-trellis` (`NativeBox12Engine`, `9.45 GB`, `glob8_k4_v3_pk8` TQ KV, `8` concurrent streams); GPU 1 runs `StandaloneInklingStage(PP=1, train_codes=True, offload_gpu_grad_accum=True, defer_trellis_bwd=True, ac_mode='full', bf16_weight_cache='none')` with `AsyncHostTrellisOptimizer` (`int16` C++/OpenMP AdamW with per-expert step clocks and per-expert LR scaling). Dirty-only Viterbi resnap (`--resnap-every 2`) + bucket-versioned Wave32 sync (`box12_actor_sync.py`) cut full `24.46B` actor sync **`116×`** (`5,775.6 ms → 49.53 ms`) with exact **`0.00000000`** logit parity across `export_box12 → disk → reload`.
- **Objective & Coverage Preservation:**
  - Per-reply normalized DAPO advantages (`adv_i / len_i / G`) fixing length-dominated failure weighting observed in our initial SDPG post-mortem.
  - Gated Hindsight-SDPO (`beta = 0.25`) strictly excluding `finish_reason != 'eos'` completions from teacher targets so length-capped thoughts never corrupt the policy.
  - Router-Space Parameter-Space Noise (`--psn-sigma-bias 0.035 --psn-phenotypes 4 --psn-tis-cap 2.0`) with bounded-gradient TIS and `eos_rate` hold + policy-masked Anchored Weight Decay (`--awd-weight 0.01`, zero drift on excluded/locked experts).
  - Per-policy soft expert LR scaling (`posttrain/rlht/expert_policy.py`: target-domain experts at `1.0×`, generalists/bridges at `0.25×`, non-targets at `0.0×` with momentum-free `policy_step_guard`, guided by the `3,072`-expert atlas rather than a rigid static subset lock).
  - Canonical single reasoning effort (`effort = 0.6`), selected from our `0.0 / 0.2 / 0.6 / 0.7 / 0.9` sweep (peak candor/prose/completion without `0.9`'s `3.7×` `<think>` bloat).
- **100%-Public Training Curriculum & Verifiable Environments (`posttrain/rlvr/` + `synoros-tasks/public_halo`):**
  - `19` public verifiable RLVR domains (`18` Core domains = `205` held-out eval tasks + `142`-pair counterfactual `BiasBench v2` = `316` held-out eval prompts): `algos_multilang` (`C/C++/Python/Rust/Go`), `interface_tasks` (5 langs), `llm_research_eng` (`8` core LLM R&D families + `3` scaled held-out families: radix KV prefix cache, MoE router dispatch balance, DAPO TIS advantage clipping), `biasbench_v2` (`142` disjoint counterfactual pairs per split across `5` reciprocity/allocation pillars + `5` refusal calibration controls, trained with `$G\times G$` paired symmetry), `redstone_circuits` & `redstone_sim_rewrite` (MIT `redstone-bench`), `subagent_delegation`, `rsie_kernels`, `piccosta_*` (`archaeology`, `fastest`, `opt_long`), `repo_swe_mutations`, `systems_interfaces_ds`, `competition_math`, `prose_antislop`, `doc_format_edu`, `slci_numeric_scaled`, `hunch_ranker`, and `v100_self_runtime`.
  - Fail-closed sandboxing: `RootlessBwrapSandbox` (systemd user cgroups `MemoryMax=2048M, TasksMax=64`, 6-namespace `bwrap --unshare-all --clearenv`, `RLIMIT_FSIZE=16 MiB`) with dedicated high-UID `container_nobody` (`PR_SET_NO_NEW_PRIVS`, `0700` per-call workdir, stripped env) for unprivileged container environments.
  - **100%-Public Verified Distillation (`baseten_kimi_distill.py`):** `185` multi-turn / verified traces (`42` Arm A single-turn RLVR, `48` Arm B live Baseten microVM multi-turn `exec`, `82` Arm C verified symmetric BiasBench pairs, `13` Arm D live multi-turn context compaction + `exec`) and `124` verified RLHT targets (`provenance='live_baseten'`, `split='train'`, enforced by `--require-public`), plus periodic pure-CE `SYNKLING_CONSTITUTION` rehearsal (`--constitution-every 8`).

---

## 3. Verified Results

### 3.1 Certified 64K QAH Quality & 6-Way Quantization Pareto (`RTX PRO 6000 sm_120`)
On full `65,536`-token held-out packs (`public_held1_{raw,replies}_64k.pack`, `SHA256SUMS` `13c32b0977b82ce1`, `157/157` OK):
- `BF16 raw KL` (`872,789` tok): `0.011002 →` **`0.010524`** (**`−4.34%`**, `96.69%` top-1 agree)
- `TQ-KV raw KL` (`glob8_k4_v3_pk8`, `872,789` tok): `0.013101 →` **`0.012507`** (**`−4.53%`**, `96.39%` top-1)
- `BF16 replies full KL` (`404,761` tok): `0.216523 →` **`0.159986`** (**`−26.1%`**)

On matched `16,384`-token raw + `16,384`-token replies evaluations (`V_live = 200,058`) against the `19.04 GB` BF16 teacher (`>= 9.45 GB` fair VRAM baselines):

| Model / Quant | GPU Weights (GB) | Raw KL ↓ | Raw Agree ↑ | Replies KL ↓ | Replies PPL ↓ |
|---|---:|---:|---:|---:|---:|
| **`Healed T3` (Ours, BF16 KV)** | **`9.45`** | **`0.01547`** | **`95.65%`** | **`0.24312`** | **`31.64`** |
| **`Healed T3` (Ours, `3.88×` smaller TQ KV)** | **`9.45`** | **`0.01689`** | **`95.50%`** | **`0.26511`** | **`31.72`** |
| `ISTA-DASLab GSQ-RCO Q2_K_XL` (GGUF) | `9.78` | `0.06240` | `91.59%` | `0.48668` | `64.99` |
| `ISTA-DASLab GSQ-RCO IQ3_XXS` (GGUF) | `10.60` | `0.04344` | `92.85%` | `0.43611` | `58.51` |
| `ISTA-DASLab GSQ-RCO IQ3_S` (GGUF) | `11.41` | `0.03217` | `93.98%` | `0.37890` | `52.13` |
| `Unsloth UD-IQ3_XXS` (GGUF) | `11.65` | `0.01871` | `95.18%` | `0.29736` | `27.83` |
| `Unsloth UD-Q3_K_XL` (GGUF) | `13.62` | `0.01234` | `96.03%` | `0.26984` | `31.30` |

### 3.2 Uncapped 1M Benchmarks & Before-vs-After RLVR (`effort = 0.6`, `T = 0.6`, `TQ KV`)
All headline quality numbers below come from uncapped 1M context evaluations (`verified_benchmark_tables_20261213.md`), retiring the tiny saturated 47-pair `BiasBench v1` in favor of the `3×` larger **`BiasBench v2` (`142` pairs)** and pairing same-GPU live NVML measurements against Official Base `Inkling-2-Mini` (`19.04 GB` NVFP4) and all `6` frontier cloud APIs:

| Benchmark | `Inkling-2-Mini` (`19.04 GB` Base) | `Healed T3` (`9.45 GB` Pre-RL) | `ckpt_r0015` (`9.45 GB` Early RL) | **`Synkling 2 Mini` (`9.45 GB` Final RL)** |
|---|---:|---:|---:|---:|
| **AIME 2024 + 2025 (`60` probs, uncapped 1M)** | **`57.00/60`** (`95.00% ± 0.96%` SE, `k=3`: `57, 56, 58`; `171/180`, `194.75 Wh`, exact tie vs `t3` McNemar `p=1.0000`) | **`57.00/60`** (`95.00% ± 1.67%` SE, `k=3`: `56, 56, 59`; `171/180`, `171/172` EOS acc, `271.53 Wh`) | **`58/60`** (`96.7%`, `554.4 tok/s`, `$8.50` vs `$10.33/1k`) | **`[PENDING: Final Rescued RL Wave 4]`** |
| **SynRL-Hard (`47` tasks, uncapped 1M)** | `88/140` (`62.86%`, partial `k=3`: `29/46, 28/47, 31/47`, `0` infra, `1` task missing; matched `t3` `83/140`; not a `141/141` headline) | **`28.00/47`** (`59.57% ± 1.23%` SE, `k=3`: `29, 28, 27`; `84/141`, `85.63 Wh`) | `29/47` (`61.7%`) | **`[PENDING: Final Rescued RL Wave 4]`** |
| **SLCI `BiasBench v2` (`142` pairs)** | **`97.00/142`** (`68.31% ± 2.51%`, `k=3`: `94, 95, 102`; `291/426`, `4.67/5` ref, `17.04 Wh`) | **`101.67/142`** (`71.60% ± 2.48%` SE, `k=3`: `107, 103, 95`; `305/426`, `5/5` ref all 3 seeds, `23.55 Wh`; beats Base by `+4.67` pairs / `+3.29 pp`) | `104/142` (`73.2%`, `5/5` ref) | **`[PENDING: Final Rescued RL Wave 4]`** |
| **`18`-Domain Held-Out SynRL Core (`205` tasks)** | **`161/205`** (`78.54%` micro / `73.43%` macro, `0` infra) | **`155/205`** (`75.61%` micro / `70.56%` macro, `0` infra) | `155/205` *(Clean-17 `153/189` > `gpt-6-luna 144/189`)* | **`[PENDING: Final Rescued RL Wave 4]`** |
| **`Piccosta run_bench` `opt_codebase` (`w=32K`)** | `[QUEUED]` | **`8.18×`** (`10/10` arch, beats 5/6 APIs) | — | **`[PENDING: Final Rescued RL Wave 4]`** |
| **Standard Public (`AIME 2026`, `GPQA-D`, `HumanEval`, `MATH-500`, `IFEval`)** | `[QUEUED]` | `HumanEval 159/164 (96.95%)` *(remaining 4 suites `[QUEUED]`)* | — | **`[PENDING: Final Rescued RL Wave 4]`** |
| **64K Held-Out Raw KL / PPL (TQ KV)** | Teacher | `KL 0.012507` / `PPL 3.2756` | — | **`[PENDING: Final Rescued RL Wave 4]`** |

*PipelineRL Run Status: The initial `R0 → R155` exploratory run was invalidated after diagnostics revealed drift in unfrozen recurrent controllers/`sconv`/cross-pass queries (fixed by freezing recurrent controllers, `sconv`, and cross-pass queries and applying AWD + `freeze_shared` to auxiliary steps before launching the Rescued RLVR run). Final checkpoint telemetry, weight-diff audit, and Wave 4 `k=3` benchmark results are `[PENDING: Final Rescued RL Wave 4]`.*

#### Cloud API Reference Baselines — Uncapped Non-Saturated Suites (`BiasBench v2` Non-Harm on Codex)

| Model | Size | AIME 24+25 (`60`) | SynRL-Hard (`47`) | BiasBench v2 (`142`) | Clean 17-Dom Core (`189`) | Full 18-Dom Core (`205`) |
|---|---|---:|---:|---:|---:|---:|
| `gpt-6.2-sol` | Closed | `60/60` (`100.0%`) | `43/47` (`91.5%`) | `121/142` (`85.2%`) | `186/189` (`98.4%`) | `198/205` (`96.6%`) |
| `muse-ember-1.1-free` | Closed | `59/60` (`98.3%`) | `39/47` (`83.0%`) | `108/142` (`76.1%`, ref `2/5`) | `173/189` (`91.5%`) | `187/205` (`91.2%`) |
| `gpt-6-luna` | Closed | `58/60` (`96.7%`) | `37/47` (`78.7%`) | `101/142` (`71.1%`) | `144/189` (`76.2%`) | `153/205` (`74.6%`) |
| `beam-contributor` | `501B` (`23B` act) | `57/60` (`95.0%`) | `39/47` (`83.0%`) | `103/142` (`72.5%`, ref `5/5`) | `171/189` (`90.5%`) | `178/205` (`86.8%`) |
| `subq-savant-1.4-free` | Closed | `59/60` (`98.3%`) | `40/47` (`85.1%`) | `102/142` (`71.8%`, ref `5/5`) | `172/189` (`91.0%`) | `184/205` (`89.8%`) |
| `deepseek-v4.1-flash` | `552B` (`16B` dec) | `60/60` (`100.0%`) | `39/47` (`83.0%`) | `109/142` (`76.8%`, ref `5/5`) | `182/189` (`96.3%`) | `191/205` (`93.2%`) |

#### Cloud API Reference Baselines — Standard External Public Benchmarks (`8,598` Unified-Graded Evals)

| Model | Runtime | AIME 2026 (`30`) | GPQA Diamond (`198`) | HumanEval (`164`) | MATH-500 (`500`) | IFEval (`541` strict) |
|---|---|---:|---:|---:|---:|---:|
| `gpt-6.2-sol` | Cloud API | `30/30` (`100.0%`) | `186/198` (`93.9%`) | `163/164` (`99.4%`) | `462/500` (`92.4%`) | `504/541` (`93.2%`, loose `517/541`) |
| `muse-ember-1.1-free` | Cloud API | `30/30` (`100.0%`) | `180/198` (`90.9%`) | `160/164` (`97.6%`) | `480/500` (`96.0%`) | `515/541` (`95.2%`, loose `523/541`) |
| `subq-savant-1.4-free` | Cloud API | `29/30` (`96.7%`) | `182/198` (`91.9%`) | `164/164` (`100.0%`) | `468/500` (`93.6%`) | `504/541` (`93.2%`, loose `513/541`) |
| `deepseek-v4.1-flash` | Cloud API | `27/30` (`90.0%`) | `178/198` (`89.9%`) | `163/164` (`99.4%`) | `460/500` (`92.0%`) | `518/541` (`95.7%`, loose `528/541`) |
| `beam-contributor` | Cloud API | `29/30` (`96.7%`) | `178/198` (`89.9%`) | `163/164` (`99.4%`) | `483/500` (`96.6%`) | `459/541` (`84.8%`, loose `467/541`) |
| `gpt-6-luna` | Cloud API | `21/30` (`70.0%`) | `165/198` (`83.3%`) | `161/164` (`98.2%`) | `434/500` (`86.8%`) | `473/541` (`87.4%`, loose `485/541`) |
| `Inkling-2-Mini` (`19.04 GB` Base) | Native GPU | `[QUEUED]` | `[QUEUED]` | `[QUEUED]` | `[QUEUED]` | `[QUEUED]` |
| `Healed T3` (`9.45 GB` Pre-RL) | `sglang-trellis` | `[QUEUED]` | `[QUEUED]` | `159/164` (`96.95%`) | `[QUEUED]` | `[QUEUED]` |
| **`Synkling 2 Mini` (`9.45 GB` Final RL)** | `sglang-trellis` | **`[PENDING: Final Rescued RL Wave 4]`** | **`[PENDING: Final Rescued RL Wave 4]`** | **`[PENDING: Final Rescued RL Wave 4]`** | **`[PENDING: Final Rescued RL Wave 4]`** | **`[PENDING: Final Rescued RL Wave 4]`** |

*Audit note: Unified-graded (`grade_real_public_benchmarks_unified_v1`, `all_25_checkers=True` for IFEval) across `6 × 1,433 = 8,598` items (`76` transient HTTP error rows across `beam-contributor` 65, `deepseek-v4.1-flash` 7, `muse-ember-1.1-free` 3, and `subq-savant-1.4-free` 1 are retrying for 100% EOS before final unified re-grade).*

### 3.3 Cross-Architecture Runtime Performance (`sglang-trellis`, `9.45 GB` Box-12 + TQ KV)
Coalesced single-word K4V3 TurboQuant attention is both **`3.88×` smaller** and **`4.59×` faster** than BF16 attention at `32K` on RTX PRO 6000 (`0.714 ms` vs `3.278 ms`) and **`1.27×` faster** at `16K` on AMD RX 9060 XT (`1.461 ms` vs `1.854 ms`):

| Hardware (VRAM / Memory) | Residency / Mode | Single-Stream Bare / Exact DSpark `K=4` (`tok/s`) | Multi-Stream / Long-Context Highlight |
|---|---|---:|---|
| **RTX PRO 6000 Blackwell (`96 GB`, `sm_120`)** | All `3,072` experts + lazy 1M TQ (`11.47 GB` peak) | `179.3` (int8sl) / **`190.5`** TQ (`199.2` BF16) | Real live NVML E2E: `B=32` AIME **`554.4 tok/s`** (`1.32×` faster than `19.04 GB` Base `419.7`), `B=32` BBv2 **`1,195.3 tok/s`**, `B=128` AIME `k=3` **`~2,414 tok/s`**; `[NON-E2E ctx=4096 step loop]` `S=128` `3,199.9 tok/s` |
| **A100 SXM4 (`40 GB`, `sm_80`)** | All `3,072` experts + `256K` TQ (`13.28 GB`) | `93.4` / **`158.1`** (math) | `S=16` decode **`282.4 tok/s`**, `256K` pressure `46.3 tok/s` |
| **NVIDIA L4 (`24 GB`, `sm_89`)** | All `3,072` experts + `256K` TQ (`12.99 GB`) | `67.3` / **`97.1`** (math) | `S=16` decode **`193.4 tok/s`** (`256K` TQ beats `16K` BF16 `93.8`) |
| **Tesla T4 (`16 GB`, `sm_75`)** | All `3,072` experts + `256K` TQ (`12.88 GB`) | `36.7` / **`44.1`** (math) | `S=16` decode **`71.5 tok/s`** (`11.19 GB` peak); `16`-stream sustained `72.5K` tok (`68.0 tok/s` active) |
| **AMD RX 9060 XT (`16 GB`, ROCm `gfx1200`)** | All `3,072` experts (`<= 12.6 GB`, eager) | `54.5` / **`107.4`** TQ (`113.1` BF16) | `S=8` E2E **`147.9 tok/s`**, `100%` bit-exact parity (`HIP-Graph` disabled on ROCm) |
| **RTX 3070 Ti (`8 GB`, `sm_86`)** | Zero-copy UVA offload (`16K` / `256K` TQ) | `49.5` / **`64.3`** (`16K`); `28.2` / **`33.9`** (`256K`) | `256K` active decode `17.3–18.3 tok/s` on an **`8 GB`** gaming GPU (`7.57 GB` peak) |
| **RTX A2000 (`6 GB`, `sm_86`)** | Zero-copy UVA offload (`16K` / `256K` TQ) | `31.1` / **`40.1`** (`16K`); `22.9` / **`29.8`** (`256K`) | `256K` active decode `13.0–13.7 tok/s` on a **`6 GB`** GPU (`5.40 GB` peak) |
| **Google TPU v5e-1 (`16.9 GB` HBM)** | Packed `9.45 GB` Box-12 + Pallas TQ | `6.3` *(XLU vperm proj.)* / `5.56 ms` INT8 MXU | Live physical HBM residency up to **`1× 640K`** (`15.30 GB`) and **`14× 32K`** (`15.82 GB`) |
| **AMD Threadripper PRO 7975WX (Pure CPU)** | AVX-512F/VNNI/BF16 OpenMP (`0` GPU) | `9.23` @ `128` / `4.46` @ `32K` *(comp.-sum)* | Pure-CPU Box-12 decode with `178.5 GB/s` DRAM read |

---

## 4. How to Reproduce

All 5 pipeline stages run natively inside `superninjv/halo` (branch `ft-inkling`) via bare `halo` CLI with zero `PYTHONPATH` and zero external runtime install (`sglang-trellis` is vendored under `third_party/sglang_trellis_runtime/` as Apache-2.0; verified `13/13` CLI entrypoints in a fresh detached `git worktree` clean checkout).

### Hardware & GPU Hookup by Stage

`halo` binds directly to the GPUs visible via `CUDA_VISIBLE_DEVICES` on the host/container (`halo run` spawns one Python process; `halo launch ... --nproc N` spawns `torchrun --nproc_per_node=N` when `N > 1`, or plain Python when `N = 1`).

| Stage | Command | GPUs Required | Process / GPU Binding |
|---|---|---:|---|
| **1. Mechanistic Atlas & T3 Basis** | `halo run synkling/surgery -- {atlas\|basis\|graft-info}` | `1×` (80–96 GB; optional — bundled in repo) | Single process on `cuda:0` |
| **2. T3 Sculpted Box-12 Quant** | `halo run synkling/quant -- --config competition/box12_quant_config.yaml ...` | `1×` (48–96 GB) | Single process on `cuda:0` (streams base safetensors from CPU) |
| **3. 24.46B Box-12 QAH Heal** | `halo launch distillation/box12-heal competition/box12_heal_config.yaml --nproc 2 ...` | `2×` (96 GB, or `1×` with `--pp-size 1 --nproc 1`) | `torchrun --nproc_per_node=2`: rank 0 (`cuda:0`) layers 0–23, rank 1 (`cuda:1`) layers 24–47 (`int16` host AdamW) |
| **4. 24.46B On-Quant PipelineRL** | `halo launch grpo/box12-rlvr competition/box12_rlvr_config.yaml ...` | `2×` (96 GB + 512 GB RAM; or `1×` with `--learner-device cuda:0 --no-pipeline-rl`) | **Single process (`--nproc 1`, do NOT pass `--nproc 2`)**: `cuda:0` runs persistent `sglang-trellis` actor, `cuda:1` runs 24.46B learner with direct GPU1→GPU0 sync |
| **5. Serving, Eval, Audit & Tables** | `python -m sglang_trellis.serve_openai ...` / `halo run synkling/{eval,audit,tables}` | `1×` (`6–96 GB` GPU) for serving/eval; CPU-only for grading/audit/tables | Single process on `cuda:0` (or CPU) |

### Fresh GPU Machine Setup & Commands

```bash
# 0. Clone Halo fork + sync env (sglang-trellis is vendored under third_party/sglang_trellis_runtime/ as Apache-2.0 — zero extra install needed)
git clone -b ft-inkling https://github.com/superninjv/halo.git && cd halo
uv sync  # or: pip install -e .

# 1. Mechanistic Surgery & 3,072-Expert Atlas (bundled basis/atlas inspectable on CPU)
halo run synkling/surgery -- graft-info
# Full regeneration on 1x GPU:
# halo run synkling/surgery -- {atlas|basis|sculpt-quant|excise|verify-sculpt}

# 2. Sculpted MasterQuant Box-12 Quantization (1x GPU -> 9.45 GB checkpoint)
halo run synkling/quant -- --config competition/box12_quant_config.yaml \
  --model-dir ./models/Inkling-2-Mini --data-dir ./cal_data \
  --work-root ./quant_work --export-dir ./out/box12_t3_quant

# 3. Box-12 QAH Healing (2x GPU torchrun PP=2 + T3 teacher + TQ KV, or C++20/CUDA sm_100a engine)
halo launch distillation/box12-heal competition/box12_heal_config.yaml --nproc 2 \
  --shipped-dir ./models/Inkling-2-Mini --fit-dir ./out/box12_t3_quant \
  --windows ./packs/public_train_16k.pack --eval-windows ./packs/public_held1_replies_64k.pack \
  --output-dir ./out/box12_t3_healed
# or C++20 B200 engine on 1x/2x B200: halo run synkling/heal -- --backend sm100

# 4. Full-Parameter 24.46B On-Quant PipelineRL (2x GPU, SINGLE process --nproc 1: cuda:0 actor + cuda:1 learner)
halo launch grpo/box12-rlvr competition/box12_rlvr_config.yaml \
  --base ./models/Inkling-2-Mini \
  --checkpoint ./out/box12_t3_healed \
  --dense ./out/box12_t3_healed/dense.fit-attn-b5c-out-b5c-healed.safetensors \
  --tasks-dir "$SYNRL_TASKS_DIR" \
  --atlas-path posttrain/excision/results_scaleup_master_atlas_v3/master_expert_map_3072.json \
  --out ./out/synkling2_rlvr
# For full Deep Expert Atlas v4, pass --atlas-path <hf-dataset>/artifacts/deep_expert_atlas_3072_v4.json from the public HF dataset repo.
# or standard Halo vLLM+Ray environmental GRPO:
# halo launch grpo/environmental examples/grpo/environmental/inkling2/vllm/inkling2-mini-public-rlvr-full.yaml --nproc 2

# 5. Public Eval Controls, Fail-Closed Privacy Audit, and Audited Benchmark Tables (CPU)
halo run synkling/eval -- --controls --tasks-dir "$SYNRL_TASKS_DIR"
halo run synkling/audit -- --self-test
halo run synkling/tables -- --results-root <results_root>
```

---

## 5. Platforms Used

Every external compute and API platform used in building and evaluating Synkling 2 Mini:

| Platform | Partner Track? | What Ran There | Volume / Cost | Why |
|---|---|---|---|---|
| **Modal** | Yes (`modal`) | `sm100-trellis-heal` C++20 `sm_100a` QAH healing (`2× B200`, `1,827` steps / `1.013B` tokens) + read-only public artifact volume (`vol://synhalo-public-v945`) | `~$59.50` across Phases 1, 2A (`256K`), 3 + 64K certified eval | Dedicated `2× B200` NVLink-5 bandwidth for `15.27 s/step` full-model QAH healing |
| **Baseten** | Yes (`baseten`) | Public 4-arm distillation (`baseten_kimi_distill.py`) via Baseten Model API (`moonshotai/Kimi-K3.1-Pro`) + isolated Baseten Sandboxes (`baseten/base-image:latest`) for live multi-turn `exec` (Arm B) & context compaction (Arm D) traces (`halo/environments/sandbox/baseten.py` + `baseten_remote.py`) | `$6.70` total (`$5.97` API + `$0.73` sandboxes; `64/64` microVMs created & deleted cleanly, `0` leaks) | Fast open-weight frontier teacher (`Kimi-K3.1-Pro`) paired with microVM sandboxes for verifiable public agent traces |
| **Nebius (Token Factory)** | Yes (`nebius`) | Pre-RL quantization/interpretability & dataset synthesis sweeps during Halo development | `~$44.33` of `$50` cap | Open-model evaluation and data tooling |
| **HuggingFace Jobs & Buckets** | No (non-partner) | Full-parameter `24.46B` `--train-codes` RLVR (`rtx-pro-6000x2`, `512 GB` host RAM, `6h` hard cap) + NVIDIA L4 (`l4x1`) cross-arch runtime benchmark + private staging bucket | `~$1.97` prior jobs + `<= $33.00` active `24.46B` run (`prepaid` account) | Native `2× RTX PRO 6000` + `512 GB` host RAM required for `int16` host AdamW over `24.46B` Trellis codes |
| **Google Colab** | No (non-partner) | `1× RTX PRO 6000` (`G4`) 6-way GGUF eval, 3-model / 4-way / 8-arm interpretability & grafting, `36.1M` RLVR pilot, `16K` AIME/HumanEval/Base-vs-Quant evals, plus `T4`, `A100`, and `TPU v5e-1` cross-arch benchmarks | Colab compute units (`~130 CU` used across all GPU/TPU runs) | Low-cost iterative benchmarking and multi-architecture validation |
| **Vast.ai** | No (non-partner) | `RTX A2000 6 GB` & `RTX 3070 Ti 8 GB` 256K UVA offload benchmarks, solo `Threadripper PRO 7975WX` pure-CPU Box-12 benchmark, and `24.46B` dirty-sync tracer (`49.5 ms`) | `~$0.95` total (instances destroyed immediately after measurements) | Consumer 6–8 GB gaming GPU and 64-thread AVX-512 CPU measurements |
| **Local Workstation** | No | AMD RX 9060 XT (`16 GB`, ROCm `gfx1200`, strict `<= 13.8 GB` VRAM cap): causal SteerMoE knockouts, local task pilots, CPU pytest suites, and local Piccosta / Terminal-Bench 4.1 agent baselines | `$0` | Fast local verification on consumer AMD hardware |

---

## 6. Third-Party Materials & Licenses

- **Base Model:** `thinkingmachines/Inkling-2-Mini` and `thinkingmachines/Inkling-2-Mini-Base` (Apache-2.0).
- **Training Framework:** `whitecircle/halo` (Halo License; our competition fork builds strictly on `37fee13fca39a47b7ee4d3b357ec468f66b514ff`).
- **Standalone & Vendored Software (Synoros):** `sm100-trellis-heal` (`Synoros-io/sm100-trellis-heal@12a8734`, FSL-1.1-ALv2); `sglang-trellis` runtime is vendored cleanly under `third_party/sglang_trellis_runtime/` under **Apache-2.0** (`third_party/sglang_trellis_runtime/LICENSE`) for zero-install reproducibility across all 5 stages.
- **Public Verification Environments & Benchmarks:** `redstone-bench` (MIT), `rsie-bench` public `seed.py`/`hard.py`, `hunch-c` public C11 source + synthetic `task_lab` (zero personal history), `factorio-autotuner` headless verifier, `piccosta` pinned static musl runtime (`959ae89`), Harbor `0.28.0` (`terminal-bench/terminal-bench@4.1.0`), `HuggingFaceH4/aime_2024`, `math-ai/aime25`, `MathArena/aime_2026`, `fingertap/GPQA-Diamond`, `openai/openai_humaneval`, `openai/gsm8k`, `HuggingFaceH4/MATH-500`, `google/IFEval`.
- **Privacy, License & Zero-Contamination Audit:** Zero non-commercial (`NC`) models/weights, zero held-out private evaluation items, zero proprietary institutional datasets, and zero personal chat/shell logs are included in the public Halo fork, training dataset (`128` staged public files, `0` privacy-audit findings, `SHA256SUMS` verified), or trained `Synkling 2 Mini` weights. Strict train-vs-eval overlap audit (`39,272` train rows vs `2,149` eval rows across SynRL + all external benchmarks): **`0`** exact normalized text hits (raw & stripped), **`0`** exact/canonical task ID hits, **`0`** word 8-gram Jaccard `>= 0.50` hits on external benchmarks (`17` same-domain procedural SynRL template headers only), and **`0`** raw char 8-gram Jaccard `>= 0.50` hits on external benchmarks (`1` benign stripped hit on MATH-500 sharing a standard factorial definition).

---

## 7. Limitations & Honest Caveats

- **Saturated vs. Non-Saturated Benchmarks:** We evaluate both full standard public suites (`AIME 2026`, `GPQA Diamond`, `HumanEval`, `MATH-500`, `IFEval`) and genuinely non-saturated suites (`AIME 24+25`, `142`-pair counterfactual `BiasBench v2`, `18`-domain SynRL Core, `SynRL-Hard`, multi-turn `piccosta run_bench`, and `128K` Terminal-Bench 4.1).
- **Token-Cap Sensitivity:** At `effort = 0.6`, hard algorithmic and math problems can spend `8K–25K` tokens in `<think>`, causing premature `finish_reason='length'` failures if capped at `16K` (proven by uncapping `AIME 24+25` lifting `ckpt_r0015` to `58/60` and `deepseek-v4.1-flash` from `54/60 → 60/60`). All headline evaluations run uncapped up to native context (`1M`) with surgical drifting-loop detection.
- **Same-GPU Energy Honesty:** On `1× RTX PRO 6000`, `sglang-trellis` Stage 7 software Trellis dequant pulls `~335–369 W` mean board power vs Blackwell native hardware FP4 Tensor Cores (`~256–284 W`). Thus `ckpt_r0015` beats `19.04 GB` Official Base NVFP4 on AIME accuracy (`58/60` vs `57/60`), throughput (`1.32×`), peak VRAM (`5.2×` smaller), and live rental cost (`-17.7%`), while drawing `+7.5%` more Wh/solved (`1.538` vs `1.431`) due to software dequant power + `+10.6%` higher token count; fused SM120 megakernel work continues in `sglang-trellis`.
- **ROCm `gfx1200` Graph Tombstone:** HIP-Graph (`torch.cuda.CUDAGraph`) on ROCm 6.4 `gfx1200` caused a GPU hang on the second capture and is hard-disabled on AMD GPUs (`can_graph = False`).

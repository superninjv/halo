# Halo Competition — Team Playbook & Live Task Board (Jack + Pericles)

**Last Updated:** 2026-12-02 19:20 ET (Day 2)  
**Dates:** Dec 1 – Dec 10, 2026  
**Hard Cutoff:** **Dec 10, 5:59 PM ET** (11:59 PM CET / 10:59 PM UTC)  
**Reruns:** Dec 11–17 | **Winners:** Dec 18  
**Repos:**
- Private work repo (all branches live here until final submission): `https://github.com/superninjv/halo-private`
- Public submission fork (push final judged commits here BEFORE cutoff): `https://github.com/superninjv/halo`
- Base Halo commit (NEVER rebase past or edit `rows.yaml`): `37fee13fca39a47b7ee4d3b357ec468f66b514ff`
- Shared Drive folder: `WhiteCircleHaloTeamDir/` (promoted Run 3 public quant bundle: `WhiteCircleHaloTeamDir/fit-public_long1_v3-v945-bw-b5c`)

---

## 1. Pericles — First 30 Minutes Onboarding Checklist

1. **Accept the GitHub repo invite** (`superninjv/halo-private`, already sent to `@PericlesLelos`) and clone:
   ```bash
   git clone git@github.com:superninjv/halo-private.git
   cd halo-private
   ```
2. **Claim ALL your personal partner credits** using **`Halo_Competition_Credit_Claim_Guide.md`** in this exact same Google Drive folder.
   - **Teams pool credits!** Both Jack and Pericles get separate allocations on every partner — so claiming yours doubles our compute & API budget (~$400 Modal, 300 HF credits, 2× NVIDIA Brev, 2× OpenRouter, 2× Nebius, 2× Baseten, 2× Firecrawl, 2× Lovable, 2× White Circle).
   - **Priority order to claim first (gets us GPUs immediately):**
     1. **HuggingFace (150 credits)** — RTX 6000 PRO is `$2.75/hr` (~54 hrs!), H200 is `$5.00/hr`.
     2. **Modal ($200)** — H100 `$3.95/hr`, B200 `$6.25/hr` + sandboxes for RL rollouts.
     3. **NVIDIA Brev** — multi-GPU H100/H200/B200 VMs (needed for 2-GPU Gemma-4 & 4-GPU Inkling-2-Small / 8-GPU Nemotron benchmarks).
     4. **Baseten, OpenRouter, Nebius Token Factory, Firecrawl, White Circle, Lovable**.
3. **Install the 3 CLIs** on your machine:
   ```bash
   pip install -U huggingface_hub modal
   # Check: hf --version && modal --version
   ```
4. **Never commit secrets or private files** (`.env`, API keys, files > 10 MB, symlinks, submodules, or edits to `scripts/benchmarks/reference/rows.yaml`). Keep `superninjv/halo-private` **private** until results are out.

---

## 2. What Is ALREADY Built & Pushed (Timestamps Locked!)

Every 30 minutes, the Halo Competition GitHub App records the commit timestamp of every branch in `superninjv/halo-private` (this locks **Uniqueness priority = 20/100 pts**).

| Branch | Track | Status | What's Inside | Reference Benchmark Row |
| :--- | :--- | :--- | :--- | :--- |
| **`opt-inkling`** | Optimization: Inkling-2 | **PUSHED (`b3c106ae`)** — 180 CPU tests + 42 convention tests PASS | 4 fused Triton kernels for Inkling-2 & Inkling-2-Mini (`SoftcappedSwiGLU`, `BlockAttentionResidual` + `MessageAttentionResidual`, document-isolated `Static`/`DynamicShortConvolution`, opt-in `FrozenGroupedGEMM`) + distributed warmup | `inkling2-mini-sft-lora-1gpu` (1 GPU) & `inkling2-small-sft-lora-ep4` (4 GPUs) |
| **`opt-nemotron`** | Optimization: Nemotron | **PUSHED (`e46af4db`)** — 193 CPU tests PASS | Fused document-isolated Triton Mamba-2 SSD chunk scan (`halo/kernels/mamba2_ssd.py`, 1,538 lines) enabled by default + warmup | `nemotron-3.5-lightning-sft-ep8` (8 GPUs, full-param) |
| **`opt-gemma`** | Optimization: Gemma-4 | **PUSHED (`e605b0b4`)** — 88 CPU + interpreter tests PASS | Fused Split-D Triton `d_k=512` wide-head varlen attention (`wide_head_attention.py`) + chunked logit-softcap CE (`chunked_softcap_ce.py`, `gemma4_loss.py`) | `gemma4-26b-a4b-sft-ep2` (2 GPUs, full-param) & `ep8` |
| **`ft-inkling`** | Post-Training: Inkling-2-Mini (**FULL-PARAM, NO LoRA**) + Best Overall (`$30k`) | **PUSHED (Dec 2)** — `13/13` quant refit tests PASS; Run 3 quant promoted (`KL=0.010807`, `96.64%`) | Public Trellis `v945-bw-b5c` refit pipeline (`refit_public_v945.py`, `modal_refit_public_v945.py`, `curate_public_v3.py`), `halo/kernels/lowp/trellis_*.py`, TurboQuant KV QAH (`standalone_train.py`, `glob8_k4_v3_pk8`), zero-loop `temp=1.0` trace harvesters (Colab G4 / HF Jobs / Darkbloom), surgical excision (`excise_box12.py`), `PatchGuard` + `SynRL-Suite`, Lean 4 proofs, `HaloLens` | Public eval suite (3 seeds, base vs ours) |

### Day-2 Live Progress Snapshot (Dec 2, 19:20 ET)
- **Run 3 Public Quant (`fit-public_long1_v3-v945-bw-b5c`) DONE & EXPORTING TO DRIVE:** `KL = 0.010807` (`-20.4%`), `agree = 96.64%` on `public_held1_raw`; `KL = 0.012201`, `agree = 96.39%` on `public_held1_replies` assistant (`177/177` SHA-256 verified). Exporting to `WhiteCircleHaloTeamDir/fit-public_long1_v3-v945-bw-b5c`.
- **1B-Token Clean Native Trace Harvest LIVE (`temp=1.0, top_p=1.0`, zero loops):** 4× HF RTX 6000 PRO churning `~13,000 tok/s` (`$0.23/M`), Colab `G4` `synkling-g4-2` at `2,150 tok/s` (`$0` HF), OpenRouter Darkbloom at `$0.114/M` (`$0` GPU).
- **Stage 0 Excision Sweep (RX 9060 XT) & Stage 1 Step-0 TurboQuant KV Eval (`synhalo-heal-g4`) LIVE:** Verifying Run 3 excision steering behavior + BF16 vs `glob8_k4_v3_pk8` baseline before healing.

---

## 3. Clean Division of Labor (Zero Stepping on Each Other)

### Lane A — Optimization Tracks & Hopper/Blackwell Benchmarking
**Goal:** Win `$5k` each on `opt-inkling`, `opt-gemma`, `opt-nemotron` (ranked per GPU type: **RTX 6000 PRO, H100, H200, B200, B300**).
- **Task A1 (Immediate once HF/Modal credits land):** Run official Halo A/B benchmark on **`opt-inkling`** on **1× RTX 6000 PRO** (HF Jobs, `$2.75/hr`) and/or **1× H100/B200** (Modal):
  ```bash
  python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu \
    --base 37fee13fca39a47b7ee4d3b357ec468f66b514ff
  ```
  *(Must measure BOTH base commit and our commit in the SAME job, ≥3 repeats, all points `1k..32k` at BS=1 and max batch, zero missing points!)*
- **Task A2:** Run official A/B benchmark on **`opt-gemma`** (`gemma4-26b-a4b-sft-ep2` on 2× H100/B200 via Modal or Brev).
- **Task A3:** Run official A/B benchmark on **`opt-nemotron`** (`nemotron-3.5-lightning-sft-ep8` on 8× H100/B200 via Modal or Brev).
- **Task A4 (Round-2 kernel upgrades on `opt-inkling`):**
  - Token-chunked expert MLP forward/backward (eliminates the `4.4 GiB/1k` peak GLU activation tensor on long contexts `16k–32k`, boosting max batch size on both full-param and LoRA!).
  - Benchmark `HALO_FROZEN_BANK_FUSED_GEMM=1` on Hopper/Blackwell; if faster on `sm_90`/`sm_100`, flip default to `True`.

### Lane B — Core Post-Training (`ft-inkling`, NO LoRA) + Halo Runtime Quant Wiring + Partner Tracks
**Goal:** Compete for **`ft-inkling` (`$5k` + `$7k` Thinking Machines Tinker credits)**, **Best Overall Project (`$30k`)**, AND **Partner Best-Use tracks** (`modal`, `baseten`, `nebius`, `openrouter`, `firecrawl`, `white-circle`, `lovable`).
- **Task B1 (Data Pipeline — 100% Public & Reproducible — IN PROGRESS):**
  - Finish packing clean `temp=1.0` native `Inkling-2-Mini` NVFP4 traces (`varied4800` + Wave 2 + Darkbloom) alongside raw public corpora toward our 1B-token heal target; publish dataset repo to HuggingFace (private while working, public before cutoff).
- **Task B2 (Wire Trellis Quant + TurboQuant KV QAH + Excision Into Halo Runtime — NEXT PRIORITY):**
  - Connect our `halo/kernels/lowp/trellis_*.py` + `posttrain/trellis/heal/` machinery (`glob8_k4_v3_pk8` QAH, selective-expert excision/freeze hooks) directly into `whitecircle/halo`'s native `Inkling-2-Mini` training loop so healing + RLVR run 100% natively inside Halo.
- **Task B3 (Excision + QAH Heal + Verifiable Multi-Turn RL in Halo):**
  - Lock surgery mask from Stage 0 Run 3 sweep (`tier1_28` vs `tier1_top16`, excluding 4 verified false positives `L11.E024`, `L11.E124`, `L23.E054`, `L08.E111`; freezing Core Code/Tool/Real-Harm experts).
  - Run full public-data QAH + TQ-KV heal, then full-param Online SDPG/SDPO RLVR (`PatchGuard`, `SynRL-Suite`, coding/systems/charts) inside Halo.
- **Task B4 (Reproducible Eval Harness, Demo, Writeup & X Post — Required Before Cutoff!):**
  - ONE command (`eval_command` in `submission.yaml`) judges can run on base vs our checkpoint across 3 seeds with public HF eval data.
  - Public **Lovable** `HaloLens` demo + writeup (no login, `Team lead: @superninjv`, full **"Platforms used"** disclosure).
  - Public **HuggingFace** model repo + dataset repo + `trufflehog`-scanned agent trajectories.
  - **X (Twitter) post** linking the writeup (`finetune.post` in `submission.yaml` — required for `ft-*` tracks!).

---

## 4. Non-Negotiable Competition Rules (Read Before Pushing Anything)

1. **Everything must run on Halo.** A submission that doesn't train/optimize inside `whitecircle/halo` cannot win.
2. **Supported GPUs ONLY:** `H100`, `H200`, `B200`, `B300`, `RTX 6000 PRO`. (No A100/4090/Mac benchmarks count.)
3. **Never edit `scripts/benchmarks/reference/rows.yaml`** or reference configs/datasets.
4. **Same command on base and ours:** For `opt-*`, judges run the exact same command on `37fee13fca39` and on our branch with NO custom env vars and NO extra `pip install`s (our kernels are therefore **ON by default**!).
5. **Repo size limits:** No single file > 10 MB, total changed files < 100 MB, no symlinks, no submodules.
6. **Final submission checklist (Dec 10 BEFORE 5:59 PM ET):**
   - Set `final_review: true` in `competition/submission.yaml` on each final branch.
   - Fill `competition/SUBMISSION.md` naming the exact branch.
   - Push final branches to **public** fork `superninjv/halo`.
   - Make HF checkpoints, datasets, and trajectories **public**.
   - **Push NOTHING to GitHub or HF after 5:59 PM ET on Dec 10.**

# `synHalo1` — Current Trajectory & Execution Plan (Jack + Pericles)

**Last Updated:** 2026-12-01 (Day 1 of Halo Competition, cutoff Dec 10 5:59 PM ET)  
**Canonical Repo:** `https://github.com/superninjv/halo-private` (public submission fork: `https://github.com/superninjv/halo`)  
**Shared Drive Mirror:** `WhiteCircleHaloTeamDir/currentTrajectory.md`

---

## 1. Core Strategy (Why We're Swapping Public Data Into Our Proven Recipes First)

We do **not** want to commit our Vast / Colab / competition GPU spend to a private-data checkpoint that cannot be submitted or publicly verified. Instead, we keep the **exact same proven recipes** we already built and audited in `transformerTesting` / `inkling-runtime` and `synHalo1`, swap out every private corpus for our **100%-public mirror**, and validate the **pre-heal excision vs. post-heal excision** design locally at `$0` before spending cloud GPUs on the full `Inkling-2-Mini` heal.

### Unified End-to-End Pipeline (`thinkingmachines/Inkling-2-Mini`, Full-Param / Selective-Expert — NO LoRA)
1. **100%-Public Data Mirror (`posttrain/build_public_dataset.py`):**
   - `public_long1_cal` (calibration for Exact-RD Trellis PTQ), `public_held1_eval` (strictly disjoint held-out eval), `public_highctx_v1` (public healing prompt queues + open-license STEM/code/literature/reasoning packs), plus expanded pure-CE `identity_charter_v2`.
   - Zero private corpora (`favourites-50m`, private books, `slci/heldout`, UGA footage, WRDS/CRSP strictly excluded; cryptographic SHA-256 receipts).
2. **Pre-Heal vs. Post-Heal Surgical Excision Decision (Tested Locally at `$0` First!):**
   - **Tiny MoE local testbed:** **`microsoft/Phi-tiny-MoE-instruct`** (`32L × 16E`, top-2, 0 shared expert, `7.51 GB BF16`, fits cleanly on local RX 9060 XT — proven best local MoE testbed across `exp6a/6b/7/8/10`).
   - **What we're testing in the fake-heal A/B:**
     - **Arm A (Control):** Intact fake-heal (live teacher KL on clean public STEM/code/literature text).
     - **Arm B1 (Pre-Heal Excision — Transplant):** Reset targeted lecturing/slop experts (`~1%` of total experts, router intact, clean donor warm-start) **before** fake-heal → warm them on clean public passages (teacher KL ON) + pure-CE (`alpha=0`, zero teacher KL) directness/non-slop examples.
     - **Arm B2 (Pre-Heal Excision — Small Random Init `0.1×`):** Same as B1, cold `0.1×` init instead of donor transplant.
     - **Arm C (Post-Heal Phase-1.5 Warm Excision):** Intact fake-heal first → excise → short warm-up pass (clean public passages teacher KL + pure-CE directness).
   - **Decision rule:** Compare actual **verbatim held-out generations**, held-out clean KL, code retention, and prose `MATTR` — lock the winner BEFORE touching `Inkling-2-Mini` Vast/credit spend.
   - **Inkling-2-Mini excision masks ready (`posttrain/excision/inkling2_excision_masks_v2.json`):**
     - `tier1_top16_surgical`: `16 / 3,072` (`0.52%`)
     - `tier1_lecturing_clean`: `28 / 3,072` (`0.91%`, max 5/128 per layer)
     - `excise_lecturing_60`: `60 / 3,072` (`1.95%`, max 6/128 per layer — Tier-1 + Tier-2 Hydra backups)
     - 4 verified false positives stripped (`L11.E024` React `onChange`, `L11.E124` literary prose, `L23.E054` & `L08.E111` biosecurity safety); 6 real-harm experts explicitly protected & frozen; 32 Frontend→SciPaper/Charts donors (`cos = 0.6431`) mapped.
3. **Public-Data Trellis Requantization (`v945-bw-b5c` recipe):**
   - Refit all 163 Trellis 2–5 bit expert buckets + `b5c` dense projections on `public_long1_cal` (~25–30 min on 1× H100/RTX 6000 PRO/B200 via HF/Modal credits or Colab G4).
   - Re-verify interpretability & verbatim excision behavior on the public-data quant locally on RX 9060 XT (`$0`).
4. **Public-Data QAH + TurboQuant KV (`glob8_k4_v3_pk8`) Heal (Coordinated with `transformerTesting` `01a20678`):**
   - Run the exact Astra-verified `standalone_train.py` + `glob8_k4_v3_pk8` (85/15 TQ/BF16) + 2-pass `_DepthMixFnBackward` + 3-layer MTP pipeline on **100%-public packs** + winning pre-heal/warm-excision schedule (preserving Vast budget for the actual heal!).
   - Clean STEM/code/literature/arXiv/Gutenberg packs run under live BF16 teacher KL (zero pre-generation needed); public chat/reasoning reply packs use hybrid on-policy `public_highctx_v1` generations + open-license reasoning traces; expanded `identity_charter_v2` runs strictly pure-CE (`alpha=0`, `prompt_kl=0`, `hidden_align=0`).
5. **Full-Parameter Selective-Expert Online SDPG + SDPO Multi-Domain RLVR inside Halo (NO LoRA):**
   - Freeze Core Code/Tool/Real-Harm experts + Prose Forward-KL rehearsal anchor (`WritingDegradationProbe`).
   - Train dense attention + repurposed Frontend→SciPaper/Charts donors + target reasoning/systems slots across our unified verifiable RLVR suite:
     - `PatchGuard` (12 runnable multi-file security remediation tasks)
     - `SynRL-Suite` (`RsieSystemsCalibrationEnv`, `SlciCompetenceEnv` public, `GeoTrafficCalibEnv`, `TsfmPointInTimeEnv`)
     - `66` DS/Algo/Systems/Puzzle families + `18` 5-language Header/Interface library modules (`90` cells: `12` train + `6` held-out)
     - `PublicCompetitiveCodingEnv` (`21k`) + `PublicRepoSWEEnv` (`63k`) + Connect-4/Othello/Chess RSIE arenas
     - Scientific Paper Formatting & Chart-Making verifiable RLVR (LaTeX/PGFPlots/Typst/matplotlib)
   - Partner stack organically integrated: **Modal / Baseten** sandboxes, **White Circle** policy scoring, **OpenRouter / Nebius / Firecrawl** public data & eval, **Lovable** `HaloLens` live demo + **32 Lean 4.36 formal proofs**.

---

## 2. Live Branch & Asset Map in `superninjv/halo-private`

| Branch | Track(s) | Status | Contents |
| :--- | :--- | :--- | :--- |
| **`opt-inkling`** | Optimization: Inkling-2 | **PUSHED (`b3c106ae`)** — `180+42` tests PASS | Fused Triton `SoftcappedSwiGLU`, `Block/MessageAttentionResidual`, document-isolated `Static`/`DynamicShortConv`, opt-in `FrozenGroupedGEMM`, fenced warmup *(Next upgrade: 1-GPU grouped-GEMM `Inkling2LoopExperts` eliminating 6,144 host syncs/step!)* |
| **`opt-nemotron`** | Optimization: Nemotron | **PUSHED (`e46af4db`)** — `193` tests PASS | Fused document-isolated 5-stage Triton Mamba-2 SSD (`mamba2_ssd.py`) |
| **`opt-gemma`** | Optimization: Gemma-4 | **PUSHED (`e605b0b4`)** — `88+42` tests PASS | Split-D `d_k=512` wide-head varlen Triton attention + exact chunked softcap CE |
| **`ft-inkling`** | Post-Training: Inkling-2-Mini + Best Overall (`$30k`) + Partner Tracks | **UNIFIED & PUSHING NOW** | All 4 folders unified (~6 MB total, zero private data/secrets): `opt-inkling` kernels + Trellis `cut/`/`heal/`/`trellis_runtime.py` + `runtime_hip/` + `posttrain/excision/` (`INTERPRETABILITY_REPORT.md`, `inkling2_excision_masks_v2.json`, `surgical_excision.py`) + `posttrain/rlvr/` + `PatchGuard` + `SynRL-Suite` + `build_public_dataset.py` + `lean/` (32 theorems) + `lovable-app/` (`HaloLens`) |

---

## 3. Live Checklist & Compute Budget Discipline

- [x] Official repos created, GitHub App installed, `@PericlesLelos` invited, Drive team kit uploaded.
- [x] Day-1 timestamps locked on `opt-inkling`, `opt-nemotron`, `opt-gemma`.
- [x] Unified `ft-inkling` branch assembled with all 4 folders + interpretability report + cleaned surgical masks (`top16` / `tier1_28` / `tier12_60`).
- [x] First pass of `public_long1_cal` (410 records) and `public_held1_eval` (54 records) built & receipt-verified *(next: fix the `fetch_error` / low-count sources like `common_pile_gutenberg` & `peps` so `public_held1_eval` hits full 256-seq coverage, and build `public_highctx_v1`)*.
- [ ] **NEXT (Local RX 9060 XT, `$0`):** Run `Phi-tiny-MoE-instruct` **Fake-Heal Excision A/B** (Intact vs. Pre-Heal Transplant vs. Pre-Heal `0.1×` RandInit vs. Post-Heal Phase-1.5 Warm Excision) → lock exact excision timing & warm-up recipe.
- [ ] **NEXT (Sync with `transformerTesting` `01a20678`):** Align the `standalone_train.py` heal plan for 100%-public packs + winning pre-heal/warm-excision schedule + expanded `identity_charter_v2`.
- [ ] **NEXT (Colab G4 / HF RTX 6000 PRO / Modal credits — save Vast for full heal!):**
  1. Refit `Inkling-2-Mini` Trellis quant (`v945-bw-b5c`) on `public_long1_cal` (~25–30 min, 1 GPU).
  2. Excise & verify interpretability + verbatim outputs on the public quant locally on RX 9060 XT (`$0`).
  3. Run full public-data QAH + TQ-KV (`glob8_k4_v3_pk8`) heal (preserving Vast budget for the real heal!).
  4. Run full-param selective-expert Online SDPG/SDPO RLVR inside Halo + `compare.py` benchmarks on `opt-inkling`/`opt-gemma`/`opt-nemotron`.
  5. Publish public HF checkpoint/datasets/trajectories, Lovable `HaloLens` demo + writeup, X post, and final push to `superninjv/halo` before Dec 10 5:59 PM ET.

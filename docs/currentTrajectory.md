# `synHalo1` — Current Trajectory, Verified Results & Dec 13 Submission Plan (Jack + Pericles)

**Last Updated:** 2026-12-12 17:40 ET (Halo Competition Cutoff: Dec 13, 11:59 PM PT / Dec 14, 7:59 AM UTC)  
**Canonical Team Repo:** `https://github.com/superninjv/halo-private` (branch `ft-inkling`)  
**Public Competition Fork:** `https://github.com/superninjv/halo` (branch `ft-inkling`, rooted on `base_commit: 37fee13fca39a47b7ee4d3b357ec468f66b514ff`)  
**Published C++20 Healing Runtime:** `https://github.com/Synoros-io/sm100-trellis-heal` (`12a8734`, FSL-1.1-ALv2)  
**Shared Drive Folder:** `WhiteCircleHaloTeamDir/` (now includes `PAPER_RESULTS_COMPENDIUM.md`, `figures/` [4 PNG+PDF], `t3_qah_p3_final/` [syncing], and archived benchmark CSV/JSONs)

---

## 1. Headline Verified Results (Dec 11–12)

### A. Certified `9.45 GB` Box-12 Healed Checkpoint (`t3_qah_p3_final`) Dominates Larger Public GGUFs
- **Trained with zero-PyTorch C++20 `sm_100a` QAH (`sm100-trellis-heal`, `2× B200`, `15.27–15.41 s/step`):**
  - Certified `64K` held-out deltas vs unhealed `export_v945_refit_v2`: BF16 raw KL `0.011002 → 0.010524` (`-4.34%`, `96.69%` agree), **TurboQuant `glob8_k4_v3_pk8` raw KL `0.013101 → 0.012507` (`-4.53%`, `96.39%` agree)**, BF16 replies full KL `0.216523 → 0.159986` (`-26.1%`).
  - `157/157 SHA256SUMS OK` (`13c32b0977b82ce1...`), exact VRAM weight footprint **`9.4488 GB`** (`2.02×` smaller than base NVFP4 `19.04 GB`).
- **6-Way Quality + Speed Eval (`RTX PRO 6000 sm_120`, `16,384` raw + `16,384` replies tokens vs `base_nvfp4_bf16` teacher, `V=200,058`):**
  - **`healed_t3_bf16` (`9.45 GB`):** raw `KL = 0.01547` (`95.65%`), replies `KL = 0.24312` (`PPL = 31.64`)
  - **`healed_t3_tq` (`9.45 GB` + `3.88×` smaller KV):** raw `KL = 0.01689` (`95.50%`), replies `KL = 0.26511` (`PPL = 31.72`)
  - Beats **4 larger public GGUFs** up to **`11.65 GB`** (`GSQ-RCO-Q2_K_XL` `9.78 GB` `KL=0.06240`, `IQ3_XXS` `10.60 GB` `0.04344`, `IQ3_S` `11.41 GB` `0.03217`, `UD-IQ3_XXS` `11.65 GB` `0.01871`), and matches `13.62 GB` `UD-Q3_K_XL` (`replies KL 0.26984`) at **`4.17 GB` less VRAM** while running faster (`190.45–199.19 tok/s` DSpark vs `140.66–165.85 tok/s` `llama.cpp`).

### B. Dual-Target Standalone Engine (`sglang-trellis`: CUDA `sm_75–sm_120` + ROCm `gfx1200` + TPU v5e-1 + Pure CPU)
- **Coalesced K4V3 Warp-Shuffle TurboQuant KV (`glob8_k4_v3_pk8`, `132 B/tok` vs `512 B/tok` BF16 = `3.88×` smaller):**
  - Faster than BF16 attention at every long context: **`4.59×` faster at `32K`** on RTX PRO 6000 (`0.714 ms` vs `3.278 ms`), **`1.27×` faster at `16K`** on RX 9060 XT (`1.461 ms` vs `1.854 ms`).
- **Verified Cross-Architecture Throughput (`t3_qah_p3_final`, `100%` exact greedy DSpark `first_diff = -1`):**
  - **RTX PRO 6000 Blackwell (`96 GB sm_120`):** `B=1` TQ `135.8` bare → **`190.5 tok/s`** DSpark (`199.2` BF16); true multi-stream sampled CUDA Graph: **`S=8: 501.5`**, **`S=16: 507.4`**, **`S=32: 573.2 tok/s`** (`0.0` logit diff vs `S=1`).
  - **A100 SXM4 (`40 GB sm_80`, `256K` TQ KV, all `3,072` experts GPU-resident, `13.28 GB`):** `93.2 → 158.1 tok/s` DSpark; `S=8/16`: **`283.9 / 282.4 tok/s`**.
  - **Tesla T4 (`16 GB sm_75`, `256K` TQ KV, all `3,072` experts GPU-resident, `11.19–12.88 GB`):** `36.2 → 44.1 tok/s` DSpark (beats `16K` BF16!); `S=16` optimized **`71.5 tok/s`** (`16/16` real C++ multi-stream coding verified).
  - **Consumer Gaming `6–8 GB` Zero-Copy UVA Offload (`sm_86`, full `256K` TQ KV):**
    - **RTX 3070 Ti (`8 GB`, `7.47–7.60 GB`):** `16K` **`45.5–64.3 tok/s`** DSpark; full `256K` **`26.8–33.9 tok/s`** (`17.25 tok/s` bare at `256K` filled).
    - **RTX A2000 (`6 GB`, `5.31–5.43 GB`):** `16K` **`37.1–40.1 tok/s`** DSpark; full `256K` **`27.1–29.8 tok/s`** (`13.67 tok/s` bare at `256K` filled).
  - **Local Consumer AMD RX 9060 XT (`16 GB gfx1200`, eager only — HIP-Graph tombstoned on ROCm 6.4):** `54.7` bare → **`95.1–107.4 tok/s`** DSpark (`S=8`: `150.4 tok/s`, `<12.8 GB` VRAM).
  - **Google TPU v5e-1 (`16.91 GB` HBM):** `6/6` live physical HBM residency proofs with `9.45 GB` packed Box-12 up to **`1× 640K`** (`15.30/16.91 GB`) and **`14× 32K`** (`15.82/16.91 GB`); Pallas packed-`u32` TQ `18.7 ms` @ `256K` / `37.4 ms` @ `512K`.
  - **Pure Server CPU (`AMD Threadripper PRO 7975WX`, 32C/64T AVX-512, solo uncontended):** component-sum **`9.23 tok/s` @ `128`**, **`4.46 tok/s` @ `32K`**, **`0.96 tok/s` @ `256K`**.

### C. Mechanistic Archaeology & Surgical Sculpting (`Inkling-2-Mini-Base` vs `Post-Train` vs `Pre-Heal` vs `Healed`)
- Full `1,244/1,244` tensor weight diff + 4-way raw-vs-chat `ΔLL` + 8-arm Base-to-Post grafting (`PAPER_RESULTS_COMPENDIUM.md` §5):
  - Zero expert permutation (`mlp.gate.bias` frozen `0.000000` in post-training); Loop Entry `L06` & Pre-Loop Global `L05` carry peak post-training plasticity; Coda `wo_ud` carries behavioral subspace enrichment (`1.60–1.94×`).
  - `overref_benign` (`43` experts, led by `L01.E010`) is the #1 AI-slop engine (`3.7×` worse than `lecturing_orth`); `L13.E062` & `L08.E111` are lecturing bridges entangled in old `PROT6`, while `L09.E104`, `L10.E032`, `L10.E070` are pure real-harm experts (hard-locked at `0.0` drift in RL).
  - **Base-to-Post Grafting highlights:** swapping just 19 FP32 router rows (`4_graft_bad19_router_only`) cut AI-slop `-80%` (`5 → 1`) with zero quant snap-back; base-anchored Coda subspace reversion (`6_base_anchored_coda_subrev`) improved **every** behavioral axis at `raw KL = 0.00044` (`99.12%` agree).

### D. Native Halo On-Quant RLVR + Full `24.46B` `--train-codes` Pipeline (Zero LoRA)
- **Wired natively into `halo` (`superninjv/halo@4c6c559d`, updating now with review-hardened fixes):**
  - `RootlessBwrapSandbox` promoted into `halo/environments/sandbox/rootless_bwrap.py` (host + container `bwrap` verified `17/17` controls across all 5 languages C/C++/Python/Rust/Go).
  - `18` `synhalo_*` environments across `11` domains (`406` train / `171` eval public manifest) including real-repo adapters (`rsie_kernels`, `redstone`, `redstone_sim_rewrite`, `factorio`, `hunch_ranker`, `v100_self_runtime_env`), `subagent_delegation`, `ontology_lean`, and counterfactual **SLCI BiasBench** (`47` train / `47` eval pairs across 6 pillars + pure-CE `SYNKLING_CONSTITUTION` rehearsal).
  - **Coverage-Preserving RL (`coverage_psn.py` + `expert_policy.py`):** Router-Space PSN + bounded-gradient TIS + policy-masked Anchored Weight Decay (`AWD`) + per-policy/per-expert gradient masking with momentum-free `policy_step_guard` and per-expert CPU AdamW clocks.
  - **Full `24.46B` `--train-codes` Speedup:** Dirty-expert Viterbi resnap + version-cached actor code sync cut sync **`116×`** (`5,775.6 ms → 49.53 ms`, `3/168` buckets changed, `resnap = 21.9s`).
  - **External Eval Harnesses Ready:** `eval_external_public_bench.py` (HumanEval, GSM8K, MATH-500, IFEval), `eval_open_slci.py`, `eval_piccosta_exec_bench.py`, `eval_terminal_bench_harbor.py`, `prepare_halo_submission.py`.
  - **Public Baseten Kimi-K3.1-Pro + Baseten Sandbox Distillation (`baseten_kimi_distill.py`):** 3 strictly `split=="train"` arms (concise coding, 48 multi-turn `exec` tasks in Baseten Sandboxes, zero-slop symmetric BiasBench pairs); undergoing GPT 6.3 Astra code review before live run (staying strictly inside conservative `$100` combined Baseten budget).

---

## 2. Live Runs & Immediate Path to Dec 13 Submission

1. **Colab `g4-interp` (`RTX PRO 6000 96 GB`, Stage 2 → Stage 3):** Running 120-round `36.1M` RLVR proof (`69/120` done, `version=54`, Constitution CE `3.471 → 3.019`, RLHT slop `-0.619 → -0.853`) → auto-runs matched `eval_after` on `168` unseen prompts + `47` BiasBench pairs + `64K` KL.
2. **Vast `65524587` (`RTX PRO 6000 96 GB` + `503 GiB` RAM, `$0.82/hr`):** Finishing 3-round `24.46B` `--train-codes` tracer + GSM8K/MATH-500/IFEval/Open-SLCI baseline measurements → destroy immediately upon completion.
3. **Final Public Halo Submission Run (`HF Jobs rtx-pro-6000x2`, `192 GB` VRAM / `512 GB` RAM, `$104` HF credit):**
   - Strictly `100%` public publishable data (disjoint public RLVR + paired BiasBench + Constitution + Baseten Kimi-K3.1-Pro verified public SFT/exec traces — **zero** personal RLHT/journals/heldout!).
   - Dedicated Actor (`cuda:0`) + Dedicated Learner (`cuda:1`, full `24.46B` `--train-codes` + `offload_gpu_grad_accum=True` + deferred `dW`) -> publish checkpoint + full dataset + eval logs to public HF, verify `prepare_halo_submission.py`, set `final_review: true` in `competition/submission.yaml` before Dec 13 11:59 PM PT.

---

## 3. Files in `WhiteCircleHaloTeamDir/` (Updated 2026-12-12)
- `currentTrajectory.md` — this status & plan
- `PAPER_RESULTS_COMPENDIUM.md` — complete verified experimental compendium (§§0–8)
- `figures/` — 4 publication figures (`fig1_pareto_vram_quality`, `fig2_cross_arch_scaling`, `fig3_archaeology_grafting`, `fig4_rlvr_biasbench_delta`, PNG + PDF)
- `t3_qah_p3_final/` — certified 64K healed `9.45 GB` Box-12 checkpoint (`157/157 SHA256SUMS OK`)
- `benchmarks_20261212/` — verified `pack_kl_results.json`, `wave2.csv`, `v5e1_results.json`, `cpu_7975wx_box12_bench_20261212.txt`

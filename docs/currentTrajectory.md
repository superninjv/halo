# `synHalo1` — Current Trajectory & Execution Plan (Jack + Pericles)

**Last Updated:** 2026-12-02 19:20 ET (Day 2 of Halo Competition, cutoff Dec 10 5:59 PM ET)  
**Canonical Repo:** `https://github.com/superninjv/halo-private` (public submission fork: `https://github.com/superninjv/halo`)  
**Shared Drive Mirror:** `WhiteCircleHaloTeamDir/currentTrajectory.md`  
**Promoted Public Quant Bundle (Drive):** `WhiteCircleHaloTeamDir/fit-public_long1_v3-v945-bw-b5c` (`177/177` SHA-256 verified, `9.11 GiB`, exporting now)

---

## 1. Day-2 Verified Milestones (100% Public Provenance)

1. **Run 3 Public-Data Trellis Requantization (`fit-public_long1_v3-v945-bw-b5c`) — COMPLETE, VERIFIED & PROMOTED:**
   - Refit all 163 Trellis 2–5 bit expert buckets + `b5c` dense projections on strictly 100%-public `public_long1_v3` (`run_id=4f3886993402854b`, `quant_artifacts_sha256=70223052c3cd7ddbfaf7090e53d1e6d795f338442577696024cb438f690158d0`, `177/177` `SHA256SUMS` verified, `13/13` `pytest` passing in `posttrain/tests/test_refit_public_v945.py`).
   - **Held-out parity (huge leap over Run 2):**
     - `public_held1_raw` (`872,789` pos): **`KL = 0.010807`** (`-20.4%` vs Run 2 `0.013580`), **`top-1 agree = 96.64%`** (`+0.52%`).
     - `public_held1_replies` assistant (`104,338` pos): **`KL = 0.012201`** (`-19.4%` vs `0.015146`), **`agree = 96.39%`** (`+0.52%`); full packed scope (`404,761` pos): `KL = 0.212822`, `agree = 89.17%`.
   - Exported to shared team Drive: **`gdrive:WhiteCircleHaloTeamDir/fit-public_long1_v3-v945-bw-b5c`**.

2. **100%-Public Native Trace Harvest Toward 1B-Token Heal Corpus — LIVE AT FULL THROTTLE:**
   - **Critical root-cause discovery & fix:** `Inkling-2-Mini`'s native `generation_config.json` specifies `{"do_sample": true, "temperature": 1.0}`. Overriding to `temperature=0.7` triggered 64K-token repetition loops (`uniq8 = 0.03–0.12`) on `effort="high"` traces. Locking native **`--temperature 1.0 --top-p 1.0`** eliminated loops (`uniq8_min = 0.66–0.88`, `med = 0.91–0.95`, **`0` loops** in audited `stop` shards).
   - **Zero-Docker OCI Chroot Colab Blackwell `G4` Harvester (`posttrain/colab_vllm_generate_traces.py`):** Proven live on `synkling-g4-2` (`$0` HF spend) at **`2,150 tok/s`**, `kv_max ~70%`, **`835 / 1,201` done** on `wave2_slice0` (`26` shards / `809` rows SHA-256 synced locally).
   - **4× HF Jobs `rtx-pro-6000` (`posttrain/hf_jobs_generate_traces.py`) on `varied4800` (`slice0..3`):** All 4 running at **`3,186–3,300 tok/s` per GPU (`~13,000 tok/s` aggregate, `~$0.23/M`)**, `29` resumed `temp=1.0` shards (`143+ MB`) already published to `JohnVaught/synkling-traces`.
   - **OpenRouter Darkbloom NVFP4 (`$0` GPU, `$0.114/M` out):** `high_output_stem` (`94/94`) complete; `mid_32k_58k` underway (`41/135`, `0` errors on `temp=1.0`).
   - **Baseline packed corpus before today's `temp=1.0` wave:** `469.05M` clean tokens (`400.54M` raw public text + `68.51M` native traces) + `~40M+` and climbing rapidly from the live `temp=1.0` fleet.

3. **Surgical Excision Interpretability (Stage 0) & TurboQuant KV (`glob8_k4_v3_pk8`) Baseline (Stage 1) — LIVE NOW:**
   - **Stage 0 (Local RX 9060 XT, `$0`):** Running full 10-arm × 30-prompt sweep directly on promoted Run 3 (`fit-public_long1_v3-v945-bw-b5c`) via `inkling_serve`, comparing intact vs. `tier1_28` (`28/3,072` experts) + steering arms to lock exact surgery mask & `<think>` stabilization behavior before healing.
   - **Stage 1 (Colab `G4` `synhalo-heal-g4`, `$0` HF):** Staging Run 3 + `public_held1_{raw,replies}_64k.pack` + teacher weights to run Step-0 paired BF16 vs. **`glob8_k4_v3_pk8`** (`K4/V3` on 8 global visits, first 8 prefix BF16, `~2.7×` smaller KV) baseline eval, followed by a 15-min `transplant` vs. `rand_init_small` repurposed-slot QAH A/B bench once Jack signs off on the surgery mask.

4. **Wiring Trellis Quant + QAH + Excision Directly Into `whitecircle/halo` Runtime (Competition Requirement):**
   - `halo/kernels/lowp/` already contains our fused Triton `trellis_codebook.py`, `trellis_gemm.py` (`_trellis_grouped_gemm_fwd_kernel`, `TrellisDequantSTE`), and `trellis_distill.py` (benchmarked in `scripts/bench_synhalo1.py`).
   - **Next high-priority engineering step:** Wire the Trellis mixed-bit expert bank + `glob8_k4_v3_pk8` TurboQuant KV QAH + selective-expert excision/freeze hooks directly into `halo`'s `Inkling-2-Mini` model/trainer path so the entire healing + RLVR post-training run executes natively inside `whitecircle/halo`.

---

## 2. Live Branch & Asset Map in `superninjv/halo-private`

| Branch | Track(s) | Status | Contents |
| :--- | :--- | :--- | :--- |
| **`opt-inkling`** | Optimization: Inkling-2 | **PUSHED (`b3c106ae`)** — `180+42` tests PASS | Fused Triton `SoftcappedSwiGLU`, `Block/MessageAttentionResidual`, document-isolated `Static`/`DynamicShortConv`, opt-in `FrozenGroupedGEMM`, fenced warmup |
| **`opt-nemotron`** | Optimization: Nemotron | **PUSHED (`e46af4db`)** — `193` tests PASS | Fused document-isolated 5-stage Triton Mamba-2 SSD (`mamba2_ssd.py`) |
| **`opt-gemma`** | Optimization: Gemma-4 | **PUSHED (`e605b0b4`)** — `88+42` tests PASS | Split-D `d_k=512` wide-head varlen Triton attention + exact chunked softcap CE |
| **`ft-inkling`** | Post-Training: Inkling-2-Mini + Best Overall (`$30k`) + Partner Tracks | **ACTIVE & PUSHED (Dec 2)** | Full Day-2 public quant refit pipeline (`refit_public_v945.py`, `modal_refit_public_v945.py`, `test_refit_public_v945.py`, `curate_public_v3.py`), `trellis/cut/` + `trellis/heal/` (`standalone_train.py`, `excise_box12.py`, `turboquant_kv.py`), zero-Docker Colab `G4` + HF Jobs + OpenRouter trace harvesters, `halo/kernels/lowp/trellis_*.py`, `posttrain/excision/`, `PatchGuard`, `SynRL-Suite`, `lean/`, `lovable-app/` |

---

## 3. Live Checklist & Compute Discipline (Dec 2 → Dec 10)

- [x] Official repos created, GitHub App installed, `@PericlesLelos` invited, Drive team kit uploaded.
- [x] Day-1 timestamps locked on `opt-inkling`, `opt-nemotron`, `opt-gemma`, `ft-inkling`.
- [x] 100%-public `public_long1_v3` calibration/held packs curated & SHA-256 receipted (`0` private corpora, `0` held-only repo leakage).
- [x] **Run 3 public Trellis quant (`fit-public_long1_v3-v945-bw-b5c`) refit, verified (`KL=0.010807`, `96.64%`), promoted & exported to Drive.**
- [x] **`temp=1.0, top_p=1.0` native trace harvest pipeline proven zero-loop & running across 4× HF RTX 6000 PRO + Colab `G4` + Darkbloom.**
- [ ] **IN PROGRESS (Tonight):**
  1. Complete Stage 0 Run 3 excision sweep on RX 9060 XT + Stage 1 Step-0 BF16 vs `glob8_k4_v3_pk8` TurboQuant KV eval on `synhalo-heal-g4`.
  2. Roll `synkling-g4-2` through Wave 2 slices (`$0` HF spend), download/loop-filter/pack all completed `varied4800` + Wave 2 + Darkbloom shards toward the 1B-token heal target.
  3. Lock surgery mask with Jack → run 15-min `transplant` vs `rand_init_small` QAH A/B on `synhalo-heal-g4`.
- [ ] **NEXT (Dec 3–7):**
  1. **Wire Trellis quant + TurboQuant KV QAH + excision hooks directly into `halo`'s native `Inkling-2-Mini` runtime/trainer** (satisfying *"Everything must run on Halo"*).
  2. Run full public-data QAH + TQ-KV heal (B200 via Baseten `$105` / HF / Modal credits).
  3. Run full-param selective-expert Online SDPG/SDPO RLVR inside Halo (`PatchGuard`, `SynRL-Suite`, coding/systems/charts) + official `compare.py` A/B benchmarks on `opt-inkling`, `opt-gemma`, `opt-nemotron`.
  4. Publish public HF checkpoints/datasets/trajectories, Lovable `HaloLens` demo + writeup, X post, and final push to `superninjv/halo` before **Dec 10, 5:59 PM ET**.

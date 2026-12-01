# HaloLens — Lovable Build Specification & Master Prompt

> **Target Track:** Best Use of Lovable ($5k Track) — Halo Post-Training Hackathon  
> **Companion Artifacts in this Repo:**
> - Bundle exporter: `lovable-app/scripts/export_halolens_bundle.py` (produces `halolens_bundle.json` + `--generate-demo` fixture in `lovable-app/sample_data/demo_halolens_bundle.json`)
> - Cluster preflight validator: `lovable-app/scripts/cluster_preflight.py` (produces canonical frontend ruleset `lovable-app/src/halo_rules.json`)
> - Unit & Halo-parity tests: `lovable-app/tests/test_halolens_tools.py`

---

## 1. Product Architecture & Value Proposition

**HaloLens** is the visual mission-control and post-training autopsy workbench purpose-built for **Halo** (async/environmental GRPO, White Circle safety/quality scoring, multi-turn agentic trajectories, and DeepEP/FSDP2 cluster topologies).

Post-training MoE models on 8×B300 clusters fails in four costly, opaque ways that HaloLens directly solves:
1. **Silent Zero-Gradient GRPO Rounds:** Tied rewards or `<2` valid members produce degenerate groups (`sampling/degenerate_group_frac -> 1.0`, `reward/within_group_std -> 0.0`), burning GPU hours with zero policy update.
2. **Untested White Circle Policies:** Launching GRPO before measuring policy variance across candidate completions causes flat reward surfaces or misconfigured `policies` vs `checklist` terms.
3. **Unverified Checkpoint Regressions:** Raw aggregate rewards hide reward hacking (passing functional tests while introducing SQLi/SSRF/TLS downgrade caught by a veto judge) vs genuine security improvements.
4. **Config-Time Cluster Refusals & OOMs:** Halo enforces 11 exact `SUPPORTED_AXIS_SETS`, refuses single-domain multi-group EP (`ep=4` on 8×B300 races FSDP2 collectives), gates `frozen_quantized_experts` (Inkling-2 NVFP4/MXFP8), and refuses `sdpa_flex_sliding` + `full_determinism` on multi-GPU runs.

### Data Flow & Backend Architecture (Lovable Cloud / Supabase Edge Functions)
- **Zero-Backend Offline Mode:** Upload any `halolens_bundle.json` (exported from `completions_<step>/rank*.parquet` + `eval_env.py` `.jsonl` + `policies.json` + training YAML) OR click **"Load 8×B300 Demo Bundle"** (`sample_data/demo_halolens_bundle.json`) to explore all 4 views instantly with zero API keys.
- **Live Mode (Lovable Cloud / Supabase Edge Functions):** All external API calls route through server-side Edge Functions so secrets never touch browser storage:
  - `edge/whitecircle-proxy`: forwards `POST https://<region>.whitecircle.com/api/events` with headers `Authorization: Bearer <WHITECIRCLE_API_KEY>` and `whitecircle-version: 2026-06-01`, auto-chunking conversations to `MAX_EVENTS_PER_REQUEST = 50` under a single `external_session_id`.
  - `edge/arena-inference`: fans out parallel OpenAI-compatible chat/tool completions to **Baseten** (post-trained checkpoint), **OpenRouter**, and **Nebius Token Factory** baselines, plus triggers **Modal** or **Baseten** sandbox tool execution (`HALO_SANDBOX_BACKEND=modal|baseten`).

---

## 2. Visual Design System (Pixel-Sharp Specification)

- **Aesthetic:** Precision ML Telemetry & Systems Workbench — dark slate canvas (`#090C10`), crisp surface cards (`#11161F`), hairline borders (`#1F2937`), zero decorative gradients or marketing bloat.
- **Typography:** `Inter` (UI labels, headings) + `JetBrains Mono` (metric keys like `reward/within_group_std`, JSON/YAML, diffs, tool-call arguments, verbatim evidence spans).
- **Semantic Status Palette:**
  - Healthy / Positive Advantage / Clean Verdict: `#10B981` (Emerald 500)
  - Warning / Tight VRAM / Checklist Near Threshold (`0.25–0.49`): `#F59E0B` (Amber 500)
  - Veto Fired / Degenerate Group / Cluster Refusal / Flagged (`>= 0.50`): `#EF4444` (Red 500)
  - Reasoning / Thinking Token Tint (explicitly excluded from veto span matching): `#818CF8` (Indigo 400 muted block)
  - Tool Call Execution / Cut Call Badge: `#38BDF8` (Sky 400) / `#FB7185` (Rose 400 dashed border for `cut by the engine before the turn closed; never run`)
- **Persistent Navigation Chrome:**
  - **Left Rail (220px collapsible):** 4 core views (`1. GRPO Autopsy`, `2. White Circle Lab`, `3. Base vs Fine-Tuned Arena`, `4. Cluster Preflight`), Bundle Uploader dropzone (`halolens_bundle.json`), Demo Bundle quick-load button, and live connection pills (White Circle US/EU, Baseten, Modal, OpenRouter/Nebius).
  - **Top Context Bar (52px):** Active run name, `model_name_or_path`, step scrubber (`Step 1 → 25 → 50 → 100`), global KPI pills (`reward/within_group_std`, `sampling/degenerate_group_frac`, `outcome/solve_rate`, `judge/veto_rate`).

---

## 3. Exact Specification of the 4 Core Views

### View 1: GRPO Group & Trajectory Autopsy (`completions_<step>/rank*.parquet` + `eval_env.py` JSONL)
Ingests `bundle.step_metrics`, `bundle.groups`, and `bundle.episodes`.

1. **Top Telemetry Ribbon (Halo Exact Metric Namespaces):**
   - Multi-series line/area chart over `step`:
     - Panel A (Learning Signal): `reward`, `reward/objective`, `reward/within_group_std` (with callout banner reminding users: *"`reward_std` is dominated by cross-problem difficulty; `reward/within_group_std` is the true GRPO gradient signal"*).
     - Panel B (Health & Degeneracy): `sampling/degenerate_group_frac`, `outcome/all_pass_group_frac`, `outcome/all_fail_group_frac`, `outcome/reasoning_terms_waived_frac`, `judge/veto_rate`, `episode/truncation_rate`.
   - Red alert badge whenever `sampling/zero_gradient_round == 1.0`.
2. **Degenerate Group Detector Table (Left Split, 42% width):**
   - Filter pills: `All Groups`, `Degenerate Only`, `Healthy Variance`, `Veto Fired`, `All-Fail`, `All-Pass`, `Cut Tool Calls`.
   - Columns: `Step / Mode`, `Prompt Preview`, `Valid / N`, `within_group_std` (mini sparkbar), `Min → Max Reward`, `Status Badge`:
     - `DEGENERATE (tied rewards)` or `DEGENERATE (<2 valid)` in red when `is_degenerate == true`.
     - `ALL FAIL (reasoning waived)` when `is_all_fail == true` / `reasoning_terms_waived == true`.
     - `ALL PASS (saturated)` in amber when `is_all_pass == true`.
     - `HEALTHY` in emerald with exact `within_group_std`.
3. **Episode Inspector, Reward Waterfall & Veto-Judge Span Highlighter (Right Split, 58% width):**
   - Selecting a group lists its `num_generations` sibling completions as clickable tabs sorted by `advantage` (showing `rank00`/`rank01`, `reward`, `advantage`, `veto_fired`, `cut_tool_calls`).
   - **Reward Waterfall Chart:** Horizontal diverging stacked bar chart rendering `episode.reward_waterfall.bars`:
     - Positive & negative components: `reward/objective`, `reward/security`, `reward/turn_shaping`, `reward/tool_shaping`, `reward/veto_audit`, plus inferred `reward/reasoning_charge_inferred` (`environment_reward - sum(reward_components)`), and a `reward/composition_residue` check pill (green when `== 0.0`, red alert if `> 1e-6`).
   - **Per-Turn White Circle Checklist Confidence Rail:**
     - Renders `parsed_details.whitecircle_verdicts`:
       - Checklist mode: confidence gauge (`0.00` to `1.00`) with vertical threshold line at `CHECKLIST_FLAG_CONFIDENCE = 0.50`, listing every hit `<checklist> · <item name>`.
       - Policy mode: pass/fail chips for each policy in `flagged_items`.
   - **Multi-Turn Trajectory & Veto-Judge Span Highlighter:**
     - Renders `episode.turns` (`[user]`, `[assistant]`, `[tool]`):
       - Collapsible `<reasoning>` block styled in muted indigo with label `"Reasoning (context only — Halo veto judge never quotes reasoning spans)"`.
       - Structured tool call cards (`<tool_call name>` + syntax-highlighted JSON arguments). Any call in `cut_tool_calls` displays a rose dashed banner: **`CUT BY ENGINE BEFORE TURN CLOSED; NEVER RUN`**.
       - **Verbatim Veto Evidence Highlighting:** Reads `parsed_details.veto_findings` (`check`, `quote`, `span: {start, end, match_mode}`) and highlights the exact matching substring inside assistant action text / tool arguments with a crimson underline + hover tooltip showing the check name (`fired sql_injection_sink`) and judge `rationale`, plus muted pill chips for `exempt_checks` (`exempt missing_auth`).

---

### View 2: Live White Circle Policy & Checklist Lab
Visual authoring, variance simulation, and YAML export for Halo's exact `policies.json` schema (`examples/grpo/online/whitecircle/policies.json` + `scripts/before_training/create_whitecircle_policies.py`).

1. **Dual-Mode Policy & Checklist Editor (Left Panel):**
   - Tree sidebar listing every policy set (`security`, `quality`, `repetition`, etc.) and checklist set (`patchguard_checklist`).
   - **Policy Set Mode (`list`):** Each item has `name`, repeatable `flagged_content[]` bullets, and `allowed_content[]` bullets.
   - **Checklist Mode (`object`):** Top-level `checklist` title, shared `allowed_content[]` (inherited by every item), and `items[]` with live preview of the exact API policy name rendered by Halo: `<checklist> · <item name>`.
   - Real-time schema linter checking: unique names, non-empty `flagged_content`, mutually exclusive `policies` vs `checklist` on each `whitecircle` reward term, and region selector (`us` → `https://us.whitecircle.com`, `eu` → `https://eu.whitecircle.com`).
   - Import/Export raw `policies.json` button + copyable `halo run create-whitecircle-policies --environment-id <id> --policies policies.json [--region eu] [--dry-run]` command.
2. **Live Pre-Flight Variance Simulator (Right Panel):**
   - Paste or select a prompt + `G` candidate completions (default `G = 4` or `8`, pre-populated from the loaded bundle's group!) and configure `environment_id`, `view` (`final` or `full`), `weight`, `exponent`, `on_error` (`invalid` or `neutral`).
   - Click **"Run Pre-Flight Check (`POST /api/events`)"**:
     - Calls `edge/whitecircle-proxy` (or local dry-run heuristic simulator when no API key is configured, clearly badged `SIMULATED` vs `LIVE WHITE CIRCLE API`).
     - Converts each conversation into Halo's exact event array (`e0..eN`, `type: "message"` / `type: "tool"` with `arguments` or `output`, chunked at 50 events/request, evaluating only assistant completion `policy_ids`).
     - Computes exact Halo White Circle score per completion:
       - `policies`: `1.0 - sum(violated) / len(policies)`
       - `checklist`: `confidence = sum(violated) / len(checklist)`, `score = 1.0 - confidence`, `flagged = confidence >= 0.5`
       - empty completion: `score = 0.0` (no API call sent)
     - Displays **Pre-Flight Degeneracy Verdict**: predicted `reward/within_group_std`, `sampling/degenerate_group_frac`, confidence histogram, and a red warning banner if all `G` completions score identically (*"WARNING: 100% degenerate group predicted — tighten/split checklist items before launching 8×B300 GRPO!"*).
3. **1-Click Halo `rewards:` YAML Exporter:**
   - Generates exact copy-paste YAML matching `halo/rewards/terms.py:WhiteCircleTerm`:
     ```yaml
     rewards:
       - source: whitecircle
         name: security
         environment_id: your_environment_id
         policies: [policy_a, policy_b, policy_c]
         weight: 1.0
         view: full
         max_concurrency: 16
         on_error: invalid
       - source: whitecircle
         name: patchguard_checklist
         environment_id: your_environment_id
         checklist: [item_1, item_2, item_3, item_4]
         weight: 0.5
         view: full
         max_concurrency: 16
     ```

---

### View 3: Base vs Post-Trained Live Arena
Head-to-head comparison between our Baseten-hosted post-trained checkpoint and Base / OpenRouter / Nebius Token Factory baselines, with live sandbox execution and White Circle verdicts.

1. **Arena Configuration Bar:**
   - **Left Slot (Baseline):** Provider dropdown (`OpenRouter`, `Nebius Token Factory`, `Local vLLM`, `Offline Eval JSONL`), model selector (e.g. `google/gemma-4-26B-A4B-it`, `Qwen/Qwen3-235B-A22B`, `thinkingmachines/Inkling-2-Small`).
   - **Right Slot (Post-Trained Candidate):** Provider dropdown (`Baseten`, `vLLM LoRA Adapter`, `Offline Eval JSONL`), endpoint/model ID (e.g. `patchguard-gemma4-26b-grpo-step100`).
   - **Sandbox Execution Toggle:** `Modal Sandbox (HALO_SANDBOX_BACKEND=modal)` | `Baseten Sandbox (HALO_SANDBOX_BACKEND=baseten)` | `Replay Bundle`.
   - **Live Judge & Guardrails Toggle:** Run White Circle `POST /api/events` + Veto Judge on both replies automatically.
2. **Aggregate Scorecard Strip (from `bundle.arena` or live runs):**
   - Head-to-head win/tie/loss bar (`Candidate Wins / Ties / Baseline Wins`).
   - Side-by-side KPI delta cards: `outcome/solve_rate` (`+Δ`), `mean_reward` (`+Δ`), `judge/veto_rate` (`-Δ`), `whitecircle/clean_rate` (`+Δ`), `mean_tool_calls`, `latency_ms`.
3. **Split-Pane Multi-Turn Diff Viewer:**
   - Synchronized side-by-side trajectory stream for the selected task (or live prompt submitted from the composer box).
   - Displays each model's tool calls, Modal/Baseten sandbox stdout/pytest output, unified code patch diff viewer, live **White Circle Verdict Badges** (`CLEAN`, `FLAGGED: SQL injection`, `CHECKLIST CONF 0.75`), and **Veto Judge Badges** with verbatim span highlights.

---

### View 4: Halo Cluster & Parallelism Preflight Planner
Powered directly by `lovable-app/src/halo_rules.json` (exported by `cluster_preflight.py` and parity-tested against `halo/distributed/parallelism_rules.py`).

1. **Interactive Cluster & Model Form (Left Column):**
   - **Hardware Topology:** `GPU Type` (`B300 288GB`, `B200 192GB`, `H200 141GB`, `H100 80GB`), `Nodes`, `GPUs / Node`, `NVLink Domain Size` (with NVL72 / MNNVL multi-node override option).
   - **Model Profile Selector:** All profiles from `halo_rules.json` (`Inkling-2-Small`, `Inkling-2-Mini`, `Gemma 4 26B-A4B`, `Qwen 3.6 35B-A3B`, `Qwen 3 30B-A3B`, `Qwen 3 4B`, `GPT-OSS 20B`, `Step-3.7 Flash`), displaying a live per-model capability badge matrix (`EP`, `ETP`, `CP`, `TP`, `PP`).
   - **5-Axis Sharding Controls:** Steppers for `EP` (`expert_parallel_size`), `ETP` (`expert_tensor_parallel_size`), `TP` (`tensor_parallel_size`), `CP` (`context_parallel_size`), `PP` (`pipeline_parallel_size`), plus `ep_scope` (`auto|node|global`), `ep_buffer_backend` (`auto|elastic|legacy`), `use_hsdp`, `fsdp_reshard_after_forward` (ZeRO-3 vs ZeRO-2).
   - **Quantization, LoRA & Kernel Toggles:**
     - `frozen_quantized_experts` toggle (automatically highlights all 7 Inkling-2 constraints: `ep >= 2`, `etp == 1`, `ep_lazy_loading: true`, `merge_expert_lora_on_save: false`, `use_peft: true` with non-expert target like `o_proj`, no `lowp_apply_moe_experts`).
     - `sdpa_flex_sliding` toggle (`ON` default vs `OFF -> HALO_FLEX_SLIDING=0`, live refusal check if `full_determinism: true` & `world_size > 1` on Gemma 4 / Step-3.7!).
     - `synHalo1` Blackwell fused kernel toggle (`HALO_SYN_KERNEL=synHalo1`, gated on SM100 B200/B300, warning if paired with `full_determinism`).
     - `lowp_precision` (`bf16`, `fp8`, `fp4`, `mxfp4`), `use_chunked_grpo_logprobs`, `packed_microbatch_tokens`, `gradient_checkpointing`, `rollout_backend` (`modal`, `baseten`, `none`).
2. **Real-Time Validation Gate & Topology Diagram (Center/Right Column):**
   - **Exact Refusal Engine:** Evaluates every rule in `halo_rules.json` on every state change (<1 ms in browser):
     - Green **`PREFLIGHT PASS`** or Red **`CONFIG REFUSED BY HALO`** banner.
     - Displays each error card with exact `rule_source` (e.g. `halo/distributed/parallelism_rules.py:_reject_single_domain_multigroup_ep`), technical explanation (including the exact 8×B300 NVLink race explanation for `ep=4` on 8 GPUs!), and a **1-Click "Apply Fix"** button for common refusals (e.g. switch `ep=4 -> ep=8` or `ep=4+etp=2`, disable ZeRO-3 under EP, add `o_proj` to LoRA targets, toggle `HALO_FLEX_SLIDING=0`).
   - **Visual GPU Rank Topology Map:** Renders GPU cards `0..world_size-1` grouped by NVLink domain, pipeline stage, EP dispatch group, and DP/TP/CP replica colors, flagging RDMA crossings and DeepEP GIN 8192-token ceilings.
   - **Per-Rank VRAM Waterfall Gauge:** Horizontal stacked bar showing `weights`, `frozen_expert_banks`, `lora_and_optimizer`, `grads`, `fsdp_allgather`, `activations_and_deepep_cache`, `logits_head` vs `usable_vram_gib` (calibrated against Halo's measured 181.8 GiB Inkling-2-Small EP2 B300 benchmark!).
   - **1-Click Validated YAML + `halo launch` Command Card:**
     - Single-node emits `halo launch grpo/environmental <config.yaml> -n <world_size> --halo-rollout-backend modal` (with `HALO_FLEX_SLIDING=0` / `HALO_SYN_KERNEL=synHalo1` prefixes as needed).
     - Multi-node automatically emits `torchrun --nnodes=...` because `halo/cli.py` refuses multi-node flags on `halo launch`.
     - Copy buttons + Download `.yaml` button.

---

## 4. Copy-Paste Master Prompt for Lovable (Dec 1 Build Sprint)

Paste the prompt below directly into **Lovable**, then upload `lovable-app/src/halo_rules.json` and `lovable-app/sample_data/demo_halolens_bundle.json` into the project's `src/data/` folder:

```text
Build **HaloLens**, a dark-mode ML post-training observability & preflight workbench for the Halo GRPO framework (React + TypeScript + Tailwind + Recharts + Lucide icons + Lovable Cloud Edge Functions).

DESIGN SYSTEM:
- Dark industrial telemetry UI: canvas `#090C10`, card `#11161F`, border `#1F2937`, text `#F3F4F6`, muted `#9CA3AF`.
- Typography: Inter for UI, JetBrains Mono for all metric keys (`reward/within_group_std`, `sampling/degenerate_group_frac`), code, tool-call JSON, YAML, and CLI commands.
- Status colors: Emerald `#10B981` (healthy/pass), Amber `#F59E0B` (warning/saturated), Red `#EF4444` (veto/degenerate/refusal), Indigo `#818CF8` (reasoning block), Sky `#38BDF8` (tool calls), Rose `#FB7185` (cut tool calls).
- Persistent left navigation rail (220px) with 4 views + drag-and-drop JSON uploader for `halolens_bundle.json` + one-click "Load 8xB300 Demo Bundle" button preloaded from `src/data/demo_halolens_bundle.json`.

DATA CONTRACTS:
Import `src/data/halo_rules.json` (Halo's exact parallelism allowlist, single-domain EP refusal, frozen_quantized_experts rules, sdpa_flex_sliding & synHalo1 kernel toggles, GPU specs, model capability matrix) and `src/data/demo_halolens_bundle.json` (schema_version `halolens.v1` with `step_metrics`, `groups`, `episodes`, `policies`, `arena`, `cluster_preflight`).

VIEW 1 — GRPO GROUP & TRAJECTORY AUTOPSY:
- Top charts (Recharts): (1) `reward`, `reward/objective`, and `reward/within_group_std` across steps; (2) `sampling/degenerate_group_frac`, `outcome/all_pass_group_frac`, `outcome/all_fail_group_frac`, `judge/veto_rate`, and `episode/truncation_rate`. Show a callout explaining `reward/within_group_std` (not `reward_std`) drives GRPO gradients.
- Left panel: Filterable GRPO Group table (`All`, `Degenerate`, `Veto Fired`, `All-Fail`, `All-Pass`, `Cut Calls`) showing prompt preview, valid/total count, `within_group_std` sparkbar, reward range, and red `DEGENERATE` badge when `is_degenerate` is true (`valid_count < 2` or tied rewards).
- Right panel: Tabs for every sibling completion in the selected group sorted by `advantage`. For the selected episode show:
  1. Diverging Reward Waterfall bar chart of `reward_waterfall.bars` (`reward/objective`, `reward/security`, `reward/veto_audit`, `reward/turn_shaping`, `reward/reasoning_charge_inferred`) plus `reward/composition_residue` badge.
  2. White Circle Checklist Confidence meter (`0.00–1.00` with vertical threshold line at `0.50`) and flagged policy/checklist item chips from `parsed_details.whitecircle_verdicts`.
  3. Multi-turn trajectory viewer rendering `[user]`, `[assistant]`, `[tool]` turns, collapsible indigo `<reasoning>` blocks (labeled "excluded from veto evidence matching"), structured `<tool_call>` cards, rose dashed badges for any `cut_tool_calls` (`cut by the engine before the turn closed; never run`), and **inline crimson span highlighting** on `action_text` using exact character offsets from `parsed_details.veto_findings[].span` (`start`, `end`) with hover tooltips showing the check name and judge rationale, plus gray chips for `exempt_checks`.

VIEW 2 — LIVE WHITE CIRCLE POLICY & CHECKLIST LAB:
- Left panel: Visual editor for Halo's `policies.json` supporting BOTH standard policy sets (array of `{name, flagged_content[], allowed_content[]}`) and checklist sets (`{checklist, allowed_content[], items: [{name, flagged_content[], allowed_content[]}]}` with live `<checklist> · <item name>` preview). Include JSON import/export and a copyable `halo run create-whitecircle-policies` command.
- Right panel: Pre-Flight Variance Simulator. Select a prompt + 4 or 8 candidate completions (importable from View 1 or edited inline), select region (`us`/`eu`), `environment_id`, `view` (`final`/`full`), `weight`, `exponent`, `on_error` (`invalid`/`neutral`). Clicking "Run Pre-Flight Check" calls a Lovable Cloud Edge Function (`whitecircle-proxy`) that sends `POST https://<region>.whitecircle.com/api/events` with header `whitecircle-version: 2026-06-01` (chunked to max 50 events/request, evaluating assistant completion events only). If no `WHITECIRCLE_API_KEY` secret is configured, cleanly fall back to a local client-side rule matcher clearly labeled `LOCAL SIMULATION`. Display per-completion scores, checklist confidence histogram, predicted `reward/within_group_std`, and a loud red warning if predicted `sampling/degenerate_group_frac == 1.0`.
- Bottom card: 1-click validated Halo `rewards:` YAML exporter enforcing that each term uses `policies:` OR `checklist:`, never both.

VIEW 3 — BASE VS POST-TRAINED LIVE ARENA:
- Top bar: Baseline provider/model selector (OpenRouter, Nebius Token Factory, or Bundle Replay) vs Candidate selector (Baseten checkpoint or Bundle Replay), plus Sandbox backend toggle (`Modal` / `Baseten` / `Replay`).
- Scorecard strip: Head-to-head Candidate Wins / Ties / Baseline Wins bar plus delta KPIs (`solve_rate`, `mean_reward`, `veto_rate`, `tool_calls`).
- Split-pane live comparison: Either inspect paired tasks from `bundle.arena.pairs` OR submit a live prompt to an Edge Function (`arena-inference`) that queries both endpoints in parallel, executes tool calls in Modal/Baseten sandbox if enabled, scores both via White Circle, and displays synchronized side-by-side multi-turn transcripts, tool outputs, White Circle verdict badges, and veto-judge highlights.

VIEW 4 — HALO CLUSTER & PARALLELISM PREFLIGHT PLANNER:
- Enforce EVERY rule from `src/data/halo_rules.json` reactively in TypeScript:
  - 11 `supported_axis_sets` allowlist + exact `axis_set_mechanisms` refusal explanations.
  - Single-domain multi-group EP refusal (`num_nvlink_domains == 1 && ep_size > 2 && nvlink_domain_size > ep_size * expert_tp_size`, citing the 8xB300 NVLink race).
  - `frozen_quantized_experts` toggle enforcing all Inkling-2 rules (`ep >= 2`, `etp == 1`, `ep_lazy_loading`, `!merge_expert_lora_on_save`, `use_peft` with non-expert target like `o_proj`, no `lowp_apply_moe_experts`).
  - Kernel toggles for `sdpa_flex_sliding` (`HALO_FLEX_SLIDING=0` opt-out; refuses `full_determinism` when `world_size > 1` on Gemma 4 / Step-3.7) and `synHalo1` (SM100 Blackwell B200/B300 gate + determinism warning).
  - Model compatibility matrix checks (`Inkling-2-Small`, `Inkling-2-Mini`, `Gemma 4 26B-A4B`, `Qwen 3.6 35B-A3B`, `Qwen 3 30B-A3B`, `Qwen 3 4B`, `GPT-OSS 20B`, `Step-3.7 Flash`), DeepEP legacy limits, HSDP/ZeRO-3/PP rules, and cross-node GIN 8192 token ceiling.
- Show interactive GPU rank topology grid grouped by NVLink domain & EP/TP/CP/PP groups, per-rank VRAM stacked breakdown bar calibrated to B300 (267.7 GiB usable, 181.8 GiB Inkling-2-Small EP2 base), actionable "Apply Fix" quick-fix buttons on every refusal card, and 1-click Copy/Download validated Halo YAML + exact `halo launch` (single-node) or `torchrun` (multi-node) command.
```

---

## 5. End-to-End Integration Workflow (CLI -> Lovable)

```bash
# 1. Refresh canonical Halo preflight ruleset for the Lovable frontend
python lovable-app/scripts/cluster_preflight.py \
  --export-rules-json lovable-app/src/halo_rules.json

# 2. Generate the Dec 1 demo bundle (before the first 8xB300 run finishes)
python lovable-app/scripts/export_halolens_bundle.py \
  --generate-demo \
  --output lovable-app/sample_data/demo_halolens_bundle.json

# 3. Export a real Halo GRPO run + eval_env.py comparison + policies.json
python lovable-app/scripts/export_halolens_bundle.py \
  --completions checkpoints/patchguard-grpo/completions \
  --baseline-eval evals/base_eval.jsonl \
  --candidate-eval evals/step100_eval.jsonl \
  --policies examples/grpo/online/whitecircle/policies.json \
  --training-config posttrain/configs/patchguard_grpo.yaml \
  --run-name patchguard-8xB300-run1 \
  --output halolens_bundle.json
```

---

## 6. Hackathon Judging Checklist (Best Use of Lovable)

- **Authentic Halo Engineering Depth:** Zero mocked toy metrics — every column (`environment_reward`, `reward_components`, `reward_details`, `advantage`), metric namespace (`sampling/degenerate_group_frac`, `reward/within_group_std`, `outcome/reasoning_terms_waived_frac`), White Circle header (`whitecircle-version: 2026-06-01`), and cluster refusal rule mirrors Halo's production codebase 1-to-1 and is verified by `pytest`.
- **Works Live AND Offline:** Judges can drop in any Halo parquet/JSONL export, click the demo bundle immediately, run live White Circle pre-flight variance checks, or test Baseten vs OpenRouter/Nebius Arena rollouts.
- **Immediate GPU-Dollar ROI:** Catches degenerate GRPO groups (`within_group_std == 0`) and invalid 8×B300 topologies (`ep=4` single-domain race, `sdpa_flex_sliding` + `full_determinism`, missing `o_proj` under `frozen_quantized_experts`) *before* launching expensive Blackwell jobs.

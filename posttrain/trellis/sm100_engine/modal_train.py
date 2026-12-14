#!/usr/bin/env python3
# SPDX-License-Identifier: FSL-1.1-ALv2
"""Validated Modal launcher for the compiled pure C++20/CUDA sm_100a 2x B200 QAH Engine (`sm100_train`).

Zero PyTorch in the runtime!
  - `--mode stage-packs-cpu` ($0 GPU): stages pinned `JohnVaught/synkling-public-heal-packs-v2@473ef10914cb`
    plus `drop_windows_public_v2.tsv` & `turboquant_kv_signs_20261201.safetensors` onto `/vol/packs/`.
  - `--mode evaluate` / `train-p1` / `train-long` / `train-p3` (2x B200, explicit approval only):
    enforces validated per-phase launch contracts (matching mode/preset, reference LRs/warmups/hidden_align,
    mandatory unique `output_dir`, mandatory healed predecessor for P2A/P3, fail-closed retry overwrite guard,
    `RUN_SPEC.json`, and post-commit `COMPLETE.json` checkpoint transaction receipts).
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import select
import shutil
import subprocess
import time

import modal

app = modal.App("synhalo-sm100-engine-train")

# Minimal CUDA 13.0 runtime image for 2x B200 (zero PyTorch, zero Python ML stack!)
runtime_image = modal.Image.from_registry("nvidia/cuda:13.0.3-runtime-ubuntu24.04", add_python="3.12")
# Tiny CPU image for $0 HuggingFace pack staging onto Modal Volume
stage_image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub>=0.26.0")

VOL = modal.Volume.from_name("synhalo-public-v945")

PINNED_PACKS_REPO = "JohnVaught/synkling-public-heal-packs-v2"
PINNED_PACKS_REV  = "473ef10914cb1f2ffaf64c8597539fece5a1ff67"
PACK_ROOT         = "/vol/packs/public_heal_v2"
NVFP4_TRACES_DIR  = "nvfp4_traces_gen_20261203T111943Z_28989_b293909d"
NVFP4_LONGCTX_DIR = "nvfp4_longctx_gen_20261206T025155Z_1922852_b9c40b84"
CHARTER_PACK      = "/vol/packs/synkling_identity_charter_v2_16k.pack"
DROP_MASK_REMOTE  = "/vol/packs/drop_windows_public_v2.tsv"
DROP_MASK_LOCAL   = pathlib.Path(__file__).resolve().parent / "drop_windows_public_v2.tsv"
TQ_SIGNS_REMOTE   = "/vol/packs/turboquant_kv_signs_20261201.safetensors"
TQ_SIGNS_LOCAL    = pathlib.Path(__file__).resolve().parent / "turboquant_kv_signs_20261201.safetensors"
ORIGINAL_REFIT    = "/vol/export/refit_v2_945"


def build_p1_curriculum_stages(root: str = PACK_ROOT) -> tuple[str, str]:
    """3-stage progressive ascending-quality Phase 1 curriculum (steps 0-450 -> 450-1000 -> 1000-1400)."""
    p = lambda name: f"{root}/{name}"
    stage_1a = ",".join([
        f"{p('public_shisuiki_agent_long_64k.pack')}:0.65:fixrole",
        f"{p('public_curated_prose_64k.pack')}:0.80",
        f"{p('public_agent_nielsr_64k.pack')}:1.50",
        f"{p('public_lean_code_64k.pack')}:0.55",
        f"{p('public_curated_code_64k.pack')}:0.55",
        f"{p('public_curated_papers_64k.pack')}:1.00",
        f"{p('public_bf16_short_64k.pack')}:0.80",
        f"{p('public_existing_native_64k.pack')}:0.80",
        f"{p(NVFP4_TRACES_DIR + '/public_nvfp4_traces_64k.pack')}:0.50",
        f"{p('public_shisuiki_reasoning_64k.pack')}:0.60",
        f"{p('public_t3_wave3_64k.pack')}:1.00",
        f"{p('public_nebius_small_scicharts_64k.pack')}:1.00",
    ])
    stage_1b = ",".join([
        f"{p('public_shisuiki_agent_long_64k.pack')}:0.15:fixrole",
        f"{p('public_curated_prose_64k.pack')}:0.25",
        f"{p('public_agent_nielsr_64k.pack')}:0.50",
        f"{p('public_lean_code_64k.pack')}:0.65",
        f"{p('public_curated_code_64k.pack')}:0.65",
        f"{p('public_curated_papers_64k.pack')}:1.20",
        f"{p('public_bf16_short_64k.pack')}:0.90",
        f"{p('public_existing_native_64k.pack')}:0.90",
        f"{p(NVFP4_TRACES_DIR + '/public_nvfp4_traces_64k.pack')}:1.00",
        f"{p('public_shisuiki_reasoning_64k.pack')}:1.30",
        f"{p('public_t3_wave3_64k.pack')}:2.50",
        f"{p('public_nebius_small_scicharts_64k.pack')}:2.50",
    ])
    stage_1c = ",".join([
        f"{p('public_lean_code_64k.pack')}:0.45",
        f"{p('public_curated_code_64k.pack')}:0.45",
        f"{p('public_curated_papers_64k.pack')}:0.80",
        f"{p('public_bf16_short_64k.pack')}:0.65",
        f"{p('public_existing_native_64k.pack')}:0.75",
        f"{p(NVFP4_TRACES_DIR + '/public_nvfp4_traces_64k.pack')}:1.15",
        f"{p('public_shisuiki_reasoning_64k.pack')}:1.60",
        f"{p('public_t3_wave3_64k.pack')}:3.20",
        f"{p('public_nebius_small_scicharts_64k.pack')}:3.20",
        f"{CHARTER_PACK}:1.00",
    ])
    return f"{stage_1a}|{stage_1b}|{stage_1c}", "450,1000"


def build_p2a_256k_specs(root: str = PACK_ROOT) -> tuple[str, str]:
    """Phase 2A (256K resident, 6-visit block AC ~135 GiB/GPU) + 33% Tier 2/3 short replay."""
    p = lambda name: f"{root}/{name}"
    long_256k = ",".join([
        f"{p(NVFP4_LONGCTX_DIR + '/public_nvfp4_longctx_256k.pack')}:3.0",
        f"{p('public_nebius_small_longctx_256k.pack')}:3.0",
        f"{p(NVFP4_LONGCTX_DIR + '/public_nvfp4_longctx_512k.pack')}:2.0",
        f"{p('public_nebius_small_longctx_512k.pack')}:2.0",
        f"{p(NVFP4_TRACES_DIR + '/public_nvfp4_traces_256k.pack')}:1.0",
    ])
    replay_16k = ",".join([
        f"{p('public_t3_wave3_64k.pack')}:3.0",
        f"{p('public_nebius_small_scicharts_64k.pack')}:3.0",
        f"{p(NVFP4_TRACES_DIR + '/public_nvfp4_traces_64k.pack')}:1.0",
        f"{p('public_shisuiki_reasoning_64k.pack')}:1.5",
        f"{p('public_curated_code_64k.pack')}:0.5",
        f"{p('public_lean_code_64k.pack')}:0.5",
        f"{p('public_bf16_short_64k.pack')}:0.8",
    ])
    return long_256k, replay_16k


def build_p3_cooldown_spec(root: str = PACK_ROOT) -> str:
    """Phase 3 CDMA cooldown (16K, frozen codes, min_lr_ratio=0.30 + Continuous EMA)."""
    p = lambda name: f"{root}/{name}"
    return ",".join([
        f"{p('public_t3_wave3_64k.pack')}:3.0",
        f"{p('public_nebius_small_scicharts_64k.pack')}:3.0",
        f"{p(NVFP4_TRACES_DIR + '/public_nvfp4_traces_64k.pack')}:1.1",
        f"{p('public_shisuiki_reasoning_64k.pack')}:1.5",
        f"{p('public_lean_code_64k.pack')}:0.45",
        f"{p('public_curated_code_64k.pack')}:0.45",
        f"{p('public_curated_papers_64k.pack')}:0.8",
        f"{p('public_bf16_short_64k.pack')}:0.7",
        f"{p('public_existing_native_64k.pack')}:0.7",
        f"{p(NVFP4_LONGCTX_DIR + '/public_nvfp4_longctx_256k.pack')}:0.4",
        f"{p('public_nebius_small_longctx_512k.pack')}:0.4",
        f"{CHARTER_PACK}:1.5",
    ])


# Reference phase contracts (exact provenance: heal/run_public_t3_qah.sh:582-694)
PHASE_CONTRACTS = {
    "p1-curriculum": {
        "mode": "train-p1",
        "max_steps": 1400,
        "warmup_steps": 60,
        "min_lr_ratio": 0.45,
        "lr_2b": 2.5e-3,
        "lr_scale": 1.0e-5,
        "lr_table": 1.0e-4,
        "lr_controllers": 2.0e-5,
        "lr_sconv": 2.0e-5,
        "lr_queries": 3.0e-5,
        "hidden_align_weight": 0.05,
        "resnap_every": 8,
        "eval_every": 200,
        "save_every": 350,
    },
    "p2a-256k": {
        "mode": "train-long",
        "max_steps": 27,
        "warmup_steps": 4,
        "min_lr_ratio": 0.10,
        "lr_2b": 0.0,
        "lr_scale": 6.0e-6,
        "lr_table": 5.0e-5,
        "lr_controllers": 1.2e-5,
        "lr_sconv": 1.2e-5,
        "lr_queries": 2.0e-5,
        "hidden_align_weight": 0.05,
        "resnap_every": 0,
        "eval_every": 0,
        "save_every": 9,
    },
    "p3-cooldown": {
        "mode": "train-p3",
        "max_steps": 400,
        "warmup_steps": 20,
        "min_lr_ratio": 0.30,
        "lr_2b": 0.0,
        "lr_scale": 5.0e-6,
        "lr_table": 3.0e-5,
        "lr_controllers": 1.0e-5,
        "lr_sconv": 1.0e-5,
        "lr_queries": 1.5e-5,
        "hidden_align_weight": 0.0,
        "resnap_every": 0,
        "eval_every": 100,
        "save_every": 100,
    },
}


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@app.function(
    image=stage_image,
    cpu=4.0,
    memory=16384,
    timeout=1800,
    volumes={"/vol": VOL},
    secrets=[modal.Secret.from_name("synhalo-hf-token")],
)
def stage_packs_cpu(drop_mask_text: str, tq_signs_bytes: bytes):
    import os
    from huggingface_hub import snapshot_download

    hf_token = os.environ.get("HF_TOKEN", "").strip() or None
    dst = pathlib.Path(PACK_ROOT)
    dst.mkdir(parents=True, exist_ok=True)
    print(f"=== [$0 CPU] Staging {PINNED_PACKS_REPO}@{PINNED_PACKS_REV[:12]} -> {dst} ===", flush=True)
    snapshot_download(
        repo_id=PINNED_PACKS_REPO,
        repo_type="dataset",
        revision=PINNED_PACKS_REV,
        local_dir=str(dst),
        token=hf_token,
        ignore_patterns=[
            "openrouter_packs_gen*",
            "openrouter_packs_gen*/**",
            "OPENROUTER_PACKS_ACTIVE_MANIFEST.json",
            "*.lock",
            "*.partial",
        ],
    )
    cache_dir = dst / ".cache"
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    pathlib.Path(DROP_MASK_REMOTE).write_text(drop_mask_text)
    pathlib.Path(TQ_SIGNS_REMOTE).write_bytes(tq_signs_bytes)
    VOL.commit()
    packs = sorted(p.relative_to(dst).as_posix() for p in dst.rglob("manifest.json"))
    print(f"=== [$0 CPU] Staged {len(packs)} packs + {DROP_MASK_REMOTE} ===", flush=True)
    for p in packs:
        print("  -", p, flush=True)


@app.function(
    image=runtime_image,
    gpu="B200:2",
    cpu=4.0,
    memory=40960,
    timeout=43200,
    retries=0,
    volumes={"/vol": VOL},
)
def run_sm100_train_2xb200(
    cli_args: list[str],
    output_dir: str = "",
    fit_dir: str = "",
    require_predecessor_complete: bool = False,
    allow_overwrite: bool = False,
    commit_vol: bool = True,
):
    VOL.reload()
    bin_path = pathlib.Path("/vol/bin/sm100_train")
    if not bin_path.exists():
        raise RuntimeError("Missing /vol/bin/sm100_train — run modal_stage1.py --mode compile-cpu --target train first ($0)")

    # 1. Fail-closed predecessor & retry overwrite guards BEFORE initializing GPUs!
    if require_predecessor_complete and fit_dir:
        pred_complete = pathlib.Path(fit_dir) / "COMPLETE.json"
        if not pred_complete.exists():
            raise RuntimeError(
                f"Refusing to start phase from uncertified predecessor {fit_dir}: missing {pred_complete}"
            )
        if "--start-step" in cli_args:
            idx_ss = cli_args.index("--start-step")
            want_step = int(cli_args[idx_ss + 1])
            meta_p = pathlib.Path(fit_dir) / "checkpoint_meta.json"
            if not meta_p.exists():
                raise RuntimeError(f"Refusing to resume --start-step {want_step}: missing {meta_p}")
            got_step = int(json.loads(meta_p.read_text()).get("step", -1))
            if got_step != want_step:
                raise RuntimeError(
                    f"Refusing to resume: --start-step {want_step} != {meta_p} step={got_step}"
                )
    if output_dir:
        out_p = pathlib.Path(output_dir)
        final_done = out_p / "final" / "COMPLETE.json"
        existing_spec = out_p / "RUN_SPEC.json"
        if (final_done.exists() or existing_spec.exists()) and not allow_overwrite:
            marker = final_done if final_done.exists() else existing_spec
            raise RuntimeError(
                f"Refusing to re-enter or overwrite existing run at {output_dir} ({marker} already exists — "
                "blocks silent Modal preemption restarts from Step 0!). "
                "Use a fresh --output-dir (with --start-step N if resuming) or pass --allow-overwrite."
            )
        out_p.mkdir(parents=True, exist_ok=True)
        fit_sums = pathlib.Path(fit_dir) / "SHA256SUMS" if fit_dir else None
        spec = {
            "schema": "sm100_run_spec.v1",
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "binary_path": str(bin_path),
            "binary_sha256": _sha256_file(bin_path),
            "fit_dir": fit_dir,
            "fit_sha256sums_sha256": _sha256_file(fit_sums) if (fit_sums and fit_sums.exists()) else "",
            "output_dir": output_dir,
            "cli_args": cli_args,
        }
        (out_p / "RUN_SPEC.json").write_text(json.dumps(spec, indent=2) + "\n")
        if commit_vol:
            VOL.commit()

    cmd = [str(bin_path), *cli_args]
    print("=== [2x B200] Launching pure C++/CUDA sm100_train (0s GPU compile!) ===", flush=True)
    print(f"BIN_SHA256: {_sha256_file(bin_path)}", flush=True)
    print("CMD:", " ".join(cmd), flush=True)

    export_re = re.compile(r"\[Export OK\] wrote (\d+) files \+ SHA256SUMS \(([0-9a-f]+)\) to (\S+)")
    exported_dirs: list[tuple[str, int, str]] = []
    published_receipts: set[str] = set()
    bin_sha = _sha256_file(bin_path)

    def _publish_receipt(exp_dir: str, n_files: int) -> None:
        exp_p = pathlib.Path(exp_dir)
        sums_p = exp_p / "SHA256SUMS"
        comp_p = exp_p / "COMPLETE.json"
        if not sums_p.exists():
            raise RuntimeError(f"Missing {sums_p} before commit")
        VOL.commit()
        receipt = {
            "schema": "sm100_checkpoint_complete.v1",
            "committed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "export_dir": exp_dir,
            "file_count": n_files,
            "sha256sums_sha256": _sha256_file(sums_p),
            "binary_sha256": bin_sha,
            "fit_dir": fit_dir,
        }
        tmp_c = exp_p / "COMPLETE.json.tmp"
        tmp_c.write_text(json.dumps(receipt, indent=2) + "\n")
        tmp_c.replace(comp_p)
        try:
            VOL.commit()
        except Exception:
            comp_p.unlink(missing_ok=True)
            raise
        published_receipts.add(exp_dir)

    # 360-second stdout-silence watchdog (fail-closed: never burn 2x B200 money on a silent hang!)
    STALL_TIMEOUT_S = 360.0
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0)
    assert proc.stdout is not None
    fd = proc.stdout.fileno()
    buf = b""
    last_out = time.monotonic()

    def _handle_line(line: str) -> None:
        print(line, end="", flush=True)
        m = export_re.search(line)
        if m and commit_vol:
            n_files, sums_prefix, exp_dir = int(m.group(1)), m.group(2), m.group(3)
            exported_dirs.append((exp_dir, n_files, sums_prefix))
            try:
                _publish_receipt(exp_dir, n_files)
                print(f"=== [Modal Volume] Committed & certified {exp_dir}/COMPLETE.json ===", flush=True)
            except Exception as exc:
                print(
                    f"=== [Modal Volume] Mid-run commit failed for {exp_dir} ({exc}); COMPLETE.json NOT published ===",
                    flush=True,
                )

    while True:
        rlist, _, _ = select.select([fd], [], [], 10.0)
        if rlist:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            last_out = time.monotonic()
            buf += chunk
            while b"\n" in buf:
                raw_line, buf = buf.split(b"\n", 1)
                _handle_line(raw_line.decode("utf-8", errors="replace") + "\n")
        else:
            if proc.poll() is not None:
                break
            silent_s = time.monotonic() - last_out
            if silent_s >= STALL_TIMEOUT_S:
                print(
                    f"=== [WATCHDOG ABORT] No stdout from sm100_train for {silent_s:.0f}s (>= {STALL_TIMEOUT_S:.0f}s) — terminating! ===",
                    flush=True,
                )
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)
                raise RuntimeError(f"sm100_train stalled with no output for {silent_s:.0f}s")
    if buf:
        _handle_line(buf.decode("utf-8", errors="replace"))

    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"sm100_train exited {rc} (refusing to certify partial state)")

    if commit_vol and exported_dirs:
        # Fail-closed finalization: retry any export not confirmed committed in published_receipts
        for exp_dir, n_files, _ in exported_dirs:
            if exp_dir not in published_receipts:
                _publish_receipt(exp_dir, n_files)
                print(f"=== [Modal Volume] Finalized & certified {exp_dir}/COMPLETE.json ===", flush=True)


@app.local_entrypoint()
def main(
    mode: str = "evaluate",
    preset: str = "",
    fit_dir: str = ORIGINAL_REFIT,
    start_step: int = 0,
    max_steps: int = -1,
    eval_seq_len: int = 0,
    eval_max_windows: int = 0,
    eval_every: int = -1,
    save_every: int = -1,
    resnap_every: int = -1,
    warmup_steps: int = -1,
    min_lr_ratio: float = -1.0,
    lr_2b: float = -1.0,
    lr_scale: float = -1.0,
    lr_table: float = -1.0,
    lr_controllers: float = -1.0,
    lr_sconv: float = -1.0,
    lr_queries: float = -1.0,
    hidden_align_weight: float = -1.0,
    reload_target_kl: float = -1.0,
    reload_max_delta: float = 1.0e-4,
    output_dir: str = "",
    verify_step0_export: str = "",
    skip_step0_verify: bool = False,
    skip_input_sha_check: bool = False,
    allow_no_save: bool = False,
    allow_unhealed_fit: bool = False,
    allow_overwrite: bool = False,
    profile_step: int = 0,
    train_packs: str = "",
    drop_windows: str = DROP_MASK_REMOTE,
    eval_pack: str = f"{PACK_ROOT}/public_held1_raw_64k.pack",
    eval_replies: str = f"{PACK_ROOT}/public_held1_replies_64k.pack",
    spawn: bool = False,
):
    if mode == "stage-packs-cpu":
        stage_packs_cpu.remote(DROP_MASK_LOCAL.read_text(), TQ_SIGNS_LOCAL.read_bytes())
        return

    # 1. Strict preset <-> mode launch contract validation BEFORE touching any Modal GPU!
    contract = PHASE_CONTRACTS.get(preset)
    if preset and contract is None:
        raise ValueError(f"Unknown preset {preset!r}; expected one of {sorted(PHASE_CONTRACTS)}")
    if contract is not None and mode != contract["mode"]:
        raise ValueError(
            f"Launch contract violation: preset={preset!r} requires --mode {contract['mode']!r}, got --mode {mode!r}"
        )

    is_train = mode in ("train-p1", "train-long", "train-p3")
    if is_train and not output_dir and not allow_no_save:
        raise ValueError(
            f"Launch contract violation: --mode {mode} requires non-empty --output-dir "
            "(or pass --allow-no-save explicitly for a no-checkpoint smoke run)"
        )
    if is_train and output_dir:
        resolved_out = pathlib.Path(output_dir).resolve()
        if not resolved_out.is_relative_to(pathlib.Path("/vol")):
            raise ValueError(
                f"Launch contract violation: --output-dir {output_dir!r} must resolve under /vol "
                "so RUN_SPEC.json and checkpoints persist across preemption!"
            )

    require_pred_complete = False
    if (preset in ("p2a-256k", "p3-cooldown") or start_step > 0) and not allow_unhealed_fit:
        if fit_dir.rstrip("/") == ORIGINAL_REFIT.rstrip("/"):
            raise ValueError(
                f"Launch contract violation: preset={preset!r} (start_step={start_step}) cannot start from unhealed {ORIGINAL_REFIT}. "
                "Pass the predecessor phase's certified --fit-dir (e.g. /vol/runs/.../final or step_N) or --allow-unhealed-fit."
            )
        require_pred_complete = True

    def pick(val, key, fallback):
        if isinstance(val, float):
            return val if val >= 0.0 else (contract[key] if contract else fallback)
        return val if val >= 0 else (contract[key] if contract else fallback)

    eff_max_steps = pick(max_steps, "max_steps", 5)
    eff_warmup    = pick(warmup_steps, "warmup_steps", 60)
    eff_min_lr    = pick(min_lr_ratio, "min_lr_ratio", 0.45)
    eff_eval_ev   = pick(eval_every, "eval_every", 200)
    eff_save_ev   = pick(save_every, "save_every", 350)
    eff_resnap_ev = pick(resnap_every, "resnap_every", 8)
    eff_lr_2b     = pick(lr_2b, "lr_2b", 2.5e-3)
    eff_lr_scale  = pick(lr_scale, "lr_scale", 1.0e-5)
    eff_lr_table  = pick(lr_table, "lr_table", 1.0e-4)
    eff_lr_ctrl   = pick(lr_controllers, "lr_controllers", 2.0e-5)
    eff_lr_sconv  = pick(lr_sconv, "lr_sconv", 2.0e-5)
    eff_lr_q      = pick(lr_queries, "lr_queries", 3.0e-5)
    eff_hid_w     = pick(hidden_align_weight, "hidden_align_weight", 0.05)

    args = [
        "--mode", mode,
        "--model-dir", "/vol/models/Inkling-2-Mini",
        "--fit-dir", fit_dir,
        "--t3-basis-st", "/vol/sculptor_basis/teacher_sculptor_basis_L6_L23.safetensors",
        "--t3-basis-pt", "/vol/sculptor_basis/teacher_sculptor_basis_L6_L23.pt",
        "--tq-signs-file", TQ_SIGNS_REMOTE,
        "--eval-pack", eval_pack,
        "--eval-replies", eval_replies,
        "--max-steps", str(eff_max_steps),
    ]
    if start_step > 0:
        args += ["--start-step", str(start_step)]
    if drop_windows and is_train:
        args += ["--drop-windows", drop_windows]
    if is_train:
        args += [
            "--warmup-steps", str(eff_warmup),
            "--min-lr-ratio", f"{eff_min_lr:.6g}",
            "--eval-every", str(eff_eval_ev),
            "--save-every", str(eff_save_ev),
            "--resnap-every", str(eff_resnap_ev),
            "--lr-2b", f"{eff_lr_2b:.6g}",
            "--lr-scale", f"{eff_lr_scale:.6g}",
            "--lr-table", f"{eff_lr_table:.6g}",
            "--lr-controllers", f"{eff_lr_ctrl:.6g}",
            "--lr-sconv", f"{eff_lr_sconv:.6g}",
            "--lr-queries", f"{eff_lr_q:.6g}",
            "--hidden-align-weight", f"{eff_hid_w:.6g}",
        ]

    if preset == "p1-curriculum":
        stages, ends = build_p1_curriculum_stages()
        args += ["--curriculum-stages", stages, "--stage-ends", ends, "--teacher-pack-mbs", "1", "--ac-stride", "0"]
    elif preset == "p2a-256k":
        long_spec, replay_spec = build_p2a_256k_specs()
        args += [
            "--seq-len", "262144", "--grad-accum", "1", "--teacher-pack-mbs", "1", "--ac-stride", "1",
            "--train-packs", long_spec,
            "--replay-packs", replay_spec, "--replay-seq-len", "16384", "--replay-every", "3", "--replay-grad-accum", "16",
            "--skip-step0-verify",
        ]
    elif preset == "p3-cooldown":
        args += ["--train-packs", build_p3_cooldown_spec(), "--teacher-pack-mbs", "1", "--ac-stride", "0", "--skip-step0-verify"]
    elif train_packs:
        args += ["--train-packs", train_packs]

    eff_eval_seq = eval_seq_len if eval_seq_len > 0 else (65536 if mode == "evaluate" else 16384)
    args += ["--eval-seq-len", str(eff_eval_seq)]
    if eval_max_windows > 0:
        args += ["--eval-max-windows", str(eval_max_windows)]
    if reload_target_kl >= 0.0:
        args += ["--reload-target-kl", f"{reload_target_kl:.8f}", "--reload-max-delta", f"{reload_max_delta:.6g}"]
    if output_dir:
        args += ["--output-dir", output_dir]
    if verify_step0_export:
        args += ["--verify-step0-export", verify_step0_export]
    if skip_step0_verify and "--skip-step0-verify" not in args:
        args += ["--skip-step0-verify"]
    if skip_input_sha_check:
        args += ["--skip-input-sha-check"]
    if profile_step > 0:
        args += ["--profile-step", str(profile_step)]

    print(f"=== [Local Preflight Contract OK] mode={mode} preset={preset or 'custom'} fit={fit_dir} out={output_dir or '<none>'} steps={start_step}..{eff_max_steps} ===", flush=True)
    if spawn:
        fc = run_sm100_train_2xb200.spawn(
            args,
            output_dir=output_dir,
            fit_dir=fit_dir,
            require_predecessor_complete=require_pred_complete,
            allow_overwrite=allow_overwrite,
        )
        print(f"=== [Modal Detached Spawn OK] function_call_id={fc.object_id} ===", flush=True)
    else:
        run_sm100_train_2xb200.remote(
            args,
            output_dir=output_dir,
            fit_dir=fit_dir,
            require_predecessor_complete=require_pred_complete,
            allow_overwrite=allow_overwrite,
        )

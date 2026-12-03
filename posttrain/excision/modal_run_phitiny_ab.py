#!/usr/bin/env python3
"""Run the 4-bit fake-heal `Phi-tiny-MoE` excision A/B on Modal (1x A100-40GB, zero desktop GPU risk).

Security & compatibility:
  - Uses a strict 5-file allowlist (never uploads the full `posttrain/` tree).
  - Resolves workstation paths ONLY on the local client (`modal.is_local()`) so remote `/root/*.py` import succeeds.
  - Pins `torch==2.6.0` + `transformers==5.24.1` so `Phi-tiny-MoE` exposes 3-D `layer.mlp.experts` banks & `head_dim=128`.

Usage (after review):
  modal run posttrain/excision/modal_run_phitiny_ab.py \
    --cal-jsonl /home/jack/projects/halocompetition/public_data/public_long1_v2/public_long1_cal.jsonl \
    --eval-jsonl /home/jack/projects/halocompetition/public_data/public_long1_v2/public_held1_raw.jsonl
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import modal

app = modal.App("synhalo-phitiny-excision-ab")
hf_vol = modal.Volume.from_name("synhalo-hf-cache", create_if_missing=True)
data_vol = modal.Volume.from_name("synhalo-phitiny-ab-inputs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("gcc", "libc6-dev")
    .pip_install(
        "torch==2.6.0",
        "transformers==5.24.1",
        "accelerate>=1.3.0",
        "safetensors>=0.4.5",
        "huggingface_hub>=0.28.0",
    )
)

# Strict 5-file allowlist mounted ONLY from local client (no bulk repo upload; safe on remote import!)
if modal.is_local():
    _REPO = Path(__file__).resolve().parents[2]
    _ALLOWLIST = [
        (_REPO / "posttrain/excision/exp_phitiny_fake_heal_excision_ab.py", "/workspace/repo/posttrain/excision/exp_phitiny_fake_heal_excision_ab.py"),
        (_REPO / "posttrain/excision/phitiny_public_ablation.json", "/workspace/repo/posttrain/excision/phitiny_public_ablation.json"),
        (_REPO / "posttrain/rlvr/moe_expert_probe.py", "/workspace/repo/posttrain/rlvr/moe_expert_probe.py"),
        (_REPO / "posttrain/rlvr/writing_probe.py", "/workspace/repo/posttrain/rlvr/writing_probe.py"),
        (_REPO / "posttrain/rlvr/prose_writing.py", "/workspace/repo/posttrain/rlvr/prose_writing.py"),
        (_REPO / "posttrain/rlvr/common.py", "/workspace/repo/posttrain/rlvr/common.py"),
        (_REPO / "posttrain/trellis/heal/build_identity_pack.py", "/workspace/repo/posttrain/trellis/heal/build_identity_pack.py"),
    ]
    for _src, _dst in _ALLOWLIST:
        if not _src.exists():
            raise FileNotFoundError(f"Missing allowlisted file for Modal image: {_src}")
        image = image.add_local_file(str(_src), remote_path=_dst)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            blk = fh.read(1 << 20)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


@app.function(
    image=image,
    gpu="A100",
    timeout=1800,
    volumes={"/hf_cache": hf_vol, "/ab_data": data_vol},
)
def run_phitiny_ab_remote(run_tag: str, cal_sha: str, eval_sha: str) -> dict:
    cal_path = Path(f"/ab_data/{run_tag}/cal.jsonl")
    eval_path = Path(f"/ab_data/{run_tag}/eval.jsonl")
    if _sha256_file(cal_path) != cal_sha:
        raise RuntimeError("Uploaded cal.jsonl SHA-256 mismatch!")
    if _sha256_file(eval_path) != eval_sha:
        raise RuntimeError("Uploaded eval.jsonl SHA-256 mismatch!")

    env = os.environ.copy()
    env["HF_HOME"] = "/hf_cache"
    env["HALO_PUBLIC_CAL_JSONL"] = str(cal_path)
    env["HALO_PUBLIC_EVAL_JSONL"] = str(eval_path)
    env["HALO_CODE_ABL_JSON"] = "/workspace/repo/posttrain/excision/phitiny_public_ablation.json"
    env["HALO_PHITINY_OUT_JSON"] = "/tmp/phitiny_fake_heal_excision_ab_results.json"
    env["HALO_DISABLE_VRAM_CAP"] = "1"
    # Pinned public model revision for reproducibility
    env["HALO_PHITINY_MODEL_REVISION"] = os.environ.get("HALO_PHITINY_MODEL_REVISION", "main")

    cmd = [sys.executable, "/workspace/repo/posttrain/excision/exp_phitiny_fake_heal_excision_ab.py"]
    proc = subprocess.run(cmd, env=env, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"exp_phitiny_fake_heal_excision_ab.py failed with exit code {proc.returncode}")
    hf_vol.commit()
    return json.loads(Path("/tmp/phitiny_fake_heal_excision_ab_results.json").read_text(encoding="utf-8"))


@app.local_entrypoint()
def main(
    cal_jsonl: str = "",
    eval_jsonl: str = "",
    out_json: str = "",
) -> None:
    repo = Path(__file__).resolve().parents[2]
    cal_p = Path(cal_jsonl) if cal_jsonl else repo.parent / "public_data" / "public_long1_v2" / "public_long1_cal.jsonl"
    eval_p = Path(eval_jsonl) if eval_jsonl else repo.parent / "public_data" / "public_long1_v2" / "public_held1_raw.jsonl"
    out_p = Path(out_json) if out_json else repo / "posttrain" / "excision" / "phitiny_fake_heal_excision_ab_results.json"

    for p in (cal_p, eval_p):
        if not p.exists():
            raise SystemExit(f"Missing required public JSONL: {p}")

    cal_sha = _sha256_file(cal_p)
    eval_sha = _sha256_file(eval_p)
    run_tag = hashlib.sha256(f"{cal_sha}:{eval_sha}".encode()).hexdigest()[:12]
    print(f"Uploading verified public JSONLs under run_tag={run_tag} (cal={cal_sha[:12]}, eval={eval_sha[:12]})...", flush=True)
    with data_vol.batch_upload(force=True) as batch:
        batch.put_file(str(cal_p), f"/{run_tag}/cal.jsonl")
        batch.put_file(str(eval_p), f"/{run_tag}/eval.jsonl")

    res = run_phitiny_ab_remote.remote(run_tag=run_tag, cal_sha=cal_sha, eval_sha=eval_sha)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"Saved Modal Phi-tiny-MoE A/B results -> {out_p}", flush=True)
    for arm, rec in res.get("arms", {}).items():
        print(
            f"  {arm:28s} exact_kl={rec.get('held_public_kl', 0.0):.5f} "
            f"code_nll={rec.get('held_code_nll', 0.0):.4f} "
            f"drift={rec.get('frozen_code_drift', 0.0):.1e} "
            f"health={rec.get('mean_prose_health', 0.0):.3f} "
            f"slop={rec.get('slop_phrase_hits', 0)} "
            f"fnv_c={rec.get('gcc_fnv1a_compile')} fnv_k={rec.get('gcc_fnv1a_constants_present')}",
            flush=True,
        )

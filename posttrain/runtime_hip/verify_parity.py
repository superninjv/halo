#!/usr/bin/env python3
"""End-to-end 48-visit logit & token parity tracer: native `runtime_hip/inkling_hip` vs exact PyTorch `cut/streamed.py`."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def run_pytorch_ref(
    fit_dir: str,
    fit_tag: str,
    dense_name: str,
    prompt_ids: list[int],
    model_dir: Path | None = None,
) -> np.ndarray:
    resolved_model_dir = model_dir or Path(
        os.environ.get(
            "INKLING_WEIGHTS_DIRECTORY_HERE",
            os.environ.get("INKLING_MODEL_DIR", str(Path.cwd() / "models" / "Inkling-2-Mini")),
        )
    )
    os.environ["INKLING_WEIGHTS_DIRECTORY_HERE"] = str(resolved_model_dir)
    os.environ["INKLING_CUT_CACHE"] = fit_dir
    from cut.grids import MemberCut
    from cut.streamed import final_states, load_model, logits as streamed_logits
    from reference.model import Settings

    cut = MemberCut([
        f"0-23:gate-up:fit={fit_tag}",
        f"0-23:down:fit={fit_tag}",
        f"0-23:attention:fit={dense_name}",
        f"0-23:output:fit={dense_name}",
    ], 24)
    model = load_model(resolved_model_dir, torch.device("cuda"), cut)
    model.settings = Settings(round_expert_inputs=False, round_to_bfloat16=False)
    with torch.no_grad():
        states = final_states(model, [prompt_ids])[0]
        lg = streamed_logits(model, states[-1:])
    return lg[0].float().cpu().numpy()


def main() -> None:
    default_model_dir = Path(
        os.environ.get(
            "INKLING_MODEL_DIR",
            os.environ.get("INKLING_WEIGHTS_DIRECTORY_HERE", str(Path.cwd() / "models" / "Inkling-2-Mini")),
        )
    )
    default_cut_cache = Path(os.environ.get("INKLING_CUT_CACHE", str(Path.cwd() / "cut-cache")))
    default_fit_dir = default_cut_cache / "bw-fits"

    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=default_model_dir)
    ap.add_argument("--cut-cache", type=Path, default=default_cut_cache)
    ap.add_argument("--fit-dir", default=str(default_fit_dir))
    ap.add_argument("--fit-tag", default="v945-bw-kkt")
    ap.add_argument("--dense-file", default=str(default_fit_dir / "dense.fit-attn-b5c64-out-b5c64.safetensors"))
    ap.add_argument("--dense-name", default="attn-b5c64-out-b5c64")
    ap.add_argument(
        "--held-raw",
        type=Path,
        default=Path(os.environ.get("INKLING_HELD_RAW_IDS", str(Path.cwd() / "test-text" / "held-v1" / "raw.whole.ids"))),
    )
    ap.add_argument("--prompt-len", type=int, default=32)
    args = ap.parse_args()

    held_raw = args.held_raw
    prompt_ids = [int(x) for x in held_raw.read_text().splitlines()[0].split()[: args.prompt_len]]
    csv_ids = ",".join(str(x) for x in prompt_ids)
    bin_path = Path(__file__).resolve().parent / "inkling_hip"

    out_dir = Path("/tmp/hip_parity")
    out_dir.mkdir(parents=True, exist_ok=True)
    hip_logits = {}
    for kv in ("bf16", "q8"):
        out_f = out_dir / f"hip_{kv}.f32"
        subprocess.run([
            str(bin_path),
            "--fit-dir", args.fit_dir,
            "--fit-tag", args.fit_tag,
            "--dense-file", args.dense_file,
            "--kv-dtype", kv,
            "--max-ctx", "2048",
            "--prompt-ids", csv_ids,
            "--dump-logits", str(out_f),
        ], check=True)
        hip_logits[kv] = np.fromfile(out_f, dtype=np.float32)

    diff_kv = np.abs(hip_logits["bf16"] - hip_logits["q8"])
    p_bf = torch.softmax(torch.from_numpy(hip_logits["bf16"]).double(), dim=-1)
    p_q8 = torch.softmax(torch.from_numpy(hip_logits["q8"]).double(), dim=-1)
    kl_q8 = float((p_bf * (p_bf.clamp(min=1e-30).log() - p_q8.clamp(min=1e-30).log())).sum().item())
    t1_bf, t1_q8 = int(hip_logits["bf16"].argmax()), int(hip_logits["q8"].argmax())
    print(f"[KV Q8 vs BF16] top1: bf16={t1_bf} q8={t1_q8} match={t1_bf==t1_q8} | max_err={diff_kv.max():.4e} mean_err={diff_kv.mean():.4e} KL={kl_q8:.6e}")

    # Copy trellis tables into fit_dir symlinks if not already present so cut.trellis finds them
    for b in (2, 3, 4, 5):
        dst = Path(args.fit_dir) / f"trellis-table-{b}bit.safetensors"
        src = args.cut_cache / f"trellis-table-{b}bit.safetensors"
        if not dst.exists() and src.exists():
            dst.symlink_to(src)

    ref = run_pytorch_ref(args.fit_dir, args.fit_tag, args.dense_name, prompt_ids, model_dir=args.model_dir)
    for kv in ("bf16", "q8"):
        d = np.abs(ref - hip_logits[kv])
        pr = torch.softmax(torch.from_numpy(ref).double(), dim=-1)
        ph = torch.softmax(torch.from_numpy(hip_logits[kv]).double(), dim=-1)
        kl = float((pr * (pr.clamp(min=1e-30).log() - ph.clamp(min=1e-30).log())).sum().item())
        t1_r, t1_h = int(ref.argmax()), int(hip_logits[kv].argmax())
        top10_r = set(np.argsort(ref)[-10:].tolist())
        top10_h = set(np.argsort(hip_logits[kv])[-10:].tolist())
        print(
            f"[HIP {kv} vs PyTorch REF] top1: ref={t1_r} hip={t1_h} match={t1_r==t1_h} | "
            f"top10_overlap={len(top10_r & top10_h)}/10 | max_err={d.max():.4e} mean_err={d.mean():.4e} KL={kl:.6e}"
        )


if __name__ == "__main__":
    main()

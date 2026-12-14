# SPDX-License-Identifier: FSL-1.1-ALv2
"""Fast standalone disk-teacher top-k precomputer for packed `.pack/` directories.

Designed for single-card Colab A100-40GB rehearsal where holding a live 53 GB BF16 teacher
beside the student is impossible: precomputes exact uncut Inkling 2 Mini top-k (default k=64)
log-probabilities directly into a `.pack/` directory (`ids.i32`, `log_probs.f16`, `teacher.json`).

Two backends:
- `--backend fast_bf16` (default on 64GB+ cards like CMP/A100-80GB): resident BF16 Triton pass
  from `cut/fast_bf16.py` (~5,000 tok/s -> 400 x 4,096 = 1.64M tok in ~5.5 min).
- `--backend streamed` (default on 40GB Colab A100!): streams 1 expert layer at a time via
  `cut/streamed.py` (~18 GB peak VRAM on 1x A100-40GB!), batching multiple packs per layer load
  so each of the 24 layers is read once per super-batch instead of once per pack!

Run:
  python -m heal.precompute_disk_teacher \\
      --checkpoint /path/to/Inkling-2-Mini \\
      --pack-dir /path/to/rehearsal_4k.pack \\
      --output-dir /path/to/rehearsal_4k_teacher.pack \\
      --max-packs 400 --k 64 --backend streamed
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

_TRELLIS_ROOT = Path(__file__).resolve().parents[1]
if str(_TRELLIS_ROOT) not in sys.path:
    sys.path.insert(0, str(_TRELLIS_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from heal.distill import DEFAULT_CHUNK, teacher_top_k  # noqa: E402
from heal.pack_shards import PAD_SENTINEL  # noqa: E402

os.umask(0o077)


def _split_pack_into_documents(
    input_ids_row: np.ndarray,
    position_ids_row: np.ndarray,
    padding_mask_row: np.ndarray,
) -> list[tuple[int, int, list[int]]]:
    """Recover exact `(start_col, end_col, token_list)` spans for each packed document in a row."""
    seq_len = int(input_ids_row.shape[0])
    docs: list[tuple[int, int, list[int]]] = []
    start: int | None = None
    for i in range(seq_len):
        if padding_mask_row[i]:
            if start is not None:
                docs.append((start, i, input_ids_row[start:i].astype(int).tolist()))
                start = None
            continue
        if start is None:
            start = i
        elif int(position_ids_row[i]) == 0:
            docs.append((start, i, input_ids_row[start:i].astype(int).tolist()))
            start = i
    if start is not None:
        docs.append((start, seq_len, input_ids_row[start:seq_len].astype(int).tolist()))
    return docs


@torch.no_grad()
def precompute_pack_teacher(
    checkpoint_dir: Path,
    pack_dir: Path,
    output_dir: Path,
    *,
    k: int = 64,
    max_packs: int = 0,
    backend: str = "streamed",
    packs_per_superbatch: int = 8,
    chunk: int = DEFAULT_CHUNK,
    round_expert_inputs: bool = False,
    device: str = "cuda",
) -> dict:
    """Compute uncut teacher top-k predictions for each pack in `pack_dir`, writing into `output_dir`."""
    pack_dir = Path(pack_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((pack_dir / "manifest.json").read_text())
    total_packs = int(manifest["packs"])
    seq_len = int(manifest["seq_len"])
    count = min(max_packs, total_packs) if max_packs > 0 else total_packs
    pad_sentinel = int(manifest.get("pad_sentinel", PAD_SENTINEL))

    # Copy or slice the packed inputs into output_dir so output_dir is a self-contained `.pack/` dir.
    src_ids = np.memmap(pack_dir / "input_ids.u32", dtype=np.uint32, mode="r", shape=(total_packs, seq_len))
    src_lbl = np.memmap(pack_dir / "labels.i32", dtype=np.int32, mode="r", shape=(total_packs, seq_len))
    src_pos = np.memmap(pack_dir / "position_ids.i32", dtype=np.int32, mode="r", shape=(total_packs, seq_len))
    src_kr = np.memmap(pack_dir / "kind_role.u8", dtype=np.uint8, mode="r", shape=(total_packs, seq_len))

    if output_dir.resolve() != pack_dir.resolve():
        for name, arr in (
            ("input_ids.u32", src_ids[:count]),
            ("labels.i32", src_lbl[:count]),
            ("position_ids.i32", src_pos[:count]),
            ("kind_role.u8", src_kr[:count]),
        ):
            np.asarray(arr).tofile(output_dir / name)
        out_manifest = dict(manifest)
        out_manifest["packs"] = count
        (output_dir / "manifest.json").write_text(json.dumps(out_manifest, indent=2) + "\n")

    out_ids = np.memmap(output_dir / "ids.i32", dtype=np.int32, mode="w+", shape=(count, seq_len, k))
    out_lp = np.memmap(output_dir / "log_probs.f16", dtype=np.float16, mode="w+", shape=(count, seq_len, k))

    from cut.streamed import final_states as streamed_final_states
    from cut.streamed import load_model

    resident = backend == "fast_bf16"
    if resident and "INKLING_CARD_MEMORY_GB" not in os.environ and torch.cuda.is_available():
        tot_gb = torch.cuda.get_device_properties(device).total_memory / 1e9
        os.environ["INKLING_CARD_MEMORY_GB"] = f"{tot_gb * 0.96:.1f}"
    model = load_model(Path(checkpoint_dir), device=device, cut=None, resident=resident)
    model.settings.round_expert_inputs = bool(round_expert_inputs)
    if backend == "fast_bf16":
        from cut import fast_bf16

        run_finals = lambda docs: fast_bf16.final_states(model, docs)
    elif backend == "streamed":
        run_finals = lambda docs: streamed_final_states(model, docs)
    else:
        raise ValueError(f"unknown backend {backend!r}; expected 'streamed' or 'fast_bf16'")

    head_dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
    head = model.host_unembedding.to(device=device, dtype=head_dtype)
    cap = float(model.config.final_logit_cap)
    started = time.perf_counter()
    processed_tokens = 0

    for p0 in range(0, count, packs_per_superbatch):
        p1 = min(count, p0 + packs_per_superbatch)
        flat_docs: list[list[int]] = []
        placements: list[tuple[int, int, int]] = []  # (pack_idx, col_start, col_end)
        for pidx in range(p0, p1):
            pmask = np.asarray(src_kr[pidx]) == pad_sentinel
            for c0, c1, tok_list in _split_pack_into_documents(src_ids[pidx], src_pos[pidx], pmask):
                flat_docs.append(tok_list)
                placements.append((pidx, c0, c1))
                processed_tokens += len(tok_list)

        finals = run_finals(flat_docs)
        for (pidx, c0, c1), h_doc in zip(placements, finals):
            top_i, top_lp = teacher_top_k(h_doc.to(device), head, cap, k, chunk=chunk)
            out_ids[pidx, c0:c1] = top_i.cpu().numpy()
            out_lp[pidx, c0:c1] = top_lp.half().cpu().numpy()

        elapsed = max(1e-6, time.perf_counter() - started)
        print(
            f"[precompute_disk_teacher] packs {p1}/{count} ({processed_tokens:,} tok, "
            f"{processed_tokens / elapsed:.1f} tok/s)",
            flush=True,
        )

    out_ids.flush()
    out_lp.flush()
    tmeta = {
        "packs": count,
        "windows": count,
        "seq_len": seq_len,
        "k": k,
        "source": str(pack_dir),
        "teacher": str(checkpoint_dir),
        "backend": backend,
        "round_expert_inputs": bool(round_expert_inputs),
    }
    (output_dir / "teacher.json").write_text(json.dumps(tmeta, indent=2) + "\n")
    return tmeta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--pack-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--max-packs", type=int, default=0)
    ap.add_argument("--backend", choices=("streamed", "fast_bf16"), default="streamed")
    ap.add_argument("--packs-per-superbatch", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=DEFAULT_CHUNK)
    ap.add_argument("--round-expert-inputs", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    precompute_pack_teacher(
        args.checkpoint,
        args.pack_dir,
        args.output_dir,
        k=args.k,
        max_packs=args.max_packs,
        backend=args.backend,
        packs_per_superbatch=args.packs_per_superbatch,
        chunk=args.chunk,
        round_expert_inputs=args.round_expert_inputs,
        device=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

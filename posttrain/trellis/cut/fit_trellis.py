# SPDX-License-Identifier: FSL-1.1-ALv2
"""Fit the trellis table for one number of bits a weight, on the model's own expert weights.

Run: python -m cut.fit_trellis BITS
One table serves the whole model: every expert matrix, divided by its root mean square, has
the same spread of values (measured 2026-11-21: kurtosis 3.1, rows of equal size, in layers
0, 9 and 19). The table is fitted on FIT_ROWS rows drawn from FIT_LAYERS and saved where
cut/trellis.py looks for it, with the squared error it reached on rows it was not fitted on.
"""

from __future__ import annotations

import math
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from cut.grids import lloyd_levels
from cut.streamed import cap_card_memory, checkpoint_directory
from cut.trellis import Trellis, starting_table, table_path
from reference import expert_formats
from reference.model import CHECKPOINT_FILE, TEXT_PREFIX

# Layers the fitting rows come from, spread over the stack's NVFP4 layers, and the experts
# taken in each. The last expert's rows are held out to measure the fitted table.
FIT_LAYERS = (0, 5, 9, 14, 19)
FIT_EXPERTS = (3, 77)
HELD_OUT_EXPERT = 120
# Rows taken from each matrix: enough weights (about 2.7 million a matrix) for 2^(8 + bits)
# table entries, few enough that a fit takes a minute.
FIT_ROWS = 512


def rows_of(checkpoint, layer: int, expert: int, byte_table, device) -> torch.Tensor:
    """FIT_ROWS evenly spaced rows of one expert's gate-and-up matrix, over its root mean square."""
    prefix = f"{TEXT_PREFIX}layers.{layer}.mlp.experts.w13_weight"
    codes = checkpoint.get_slice(prefix)[expert : expert + 1][0].to(device)
    scales = checkpoint.get_slice(prefix + "_scale")[expert : expert + 1][0].to(device)
    matrix = expert_formats.unpack_nvfp4(codes, scales, torch.ones(1, device=device), byte_table)
    # Evenly spread over the rows, both parities: stored rows alternate gate and up.
    chosen = torch.linspace(0, matrix.shape[0] - 1, FIT_ROWS, device=device).long()
    return (matrix / matrix.square().mean().sqrt())[chosen]


def main() -> None:
    bits = int(sys.argv[1])
    if bits not in (1, 2, 3, 4, 5):
        raise SystemExit(f"unsupported trellis bit width: {bits} (expected 1..5)")
    cap_card_memory()
    device = "cuda"
    byte_table = expert_formats.nvfp4_byte_table(device)
    with safe_open(checkpoint_directory() / CHECKPOINT_FILE, framework="pt", device="cpu") as checkpoint:
        fit_rows = torch.cat(
            [rows_of(checkpoint, layer, expert, byte_table, device) for layer in FIT_LAYERS for expert in FIT_EXPERTS]
        )
        held_out = torch.cat([rows_of(checkpoint, layer, HELD_OUT_EXPERT, byte_table, device) for layer in FIT_LAYERS])
    # The start: a grid of 2^(bits + 1) fitted levels dealt to the four subsets.
    levels = lloyd_levels(fit_rows.reshape(-1)[::8].contiguous(), bits + 1)
    trellis = Trellis(starting_table(levels))
    errors = trellis.fit(fit_rows)
    held_out_error = (held_out - trellis.code(held_out)).square().mean().item()
    decibels = lambda error: -10.0 * math.log10(error)
    dst = table_path(bits)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".partial")
    save_file(
        {"table": trellis.table.cpu().contiguous()},
        tmp,
        metadata={"fit_db": f"{decibels(errors[-1]):.3f}", "held_out_db": f"{decibels(held_out_error):.3f}"},
    )
    tmp.rename(dst)
    print(
        f"bits {bits}: fitted {decibels(errors[0]):.2f} -> {decibels(errors[-1]):.2f} dB, "
        f"held out {decibels(held_out_error):.2f} dB",
        flush=True,
    )


if __name__ == "__main__":
    main()

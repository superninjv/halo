# SPDX-License-Identifier: FSL-1.1-ALv2
"""Model byte-footprint and per-token bandwidth accounting across quantized cuts."""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

from safetensors import safe_open

from cut.grids import ATTENTION_MATRICES
from cut.score import results_directory
from cut.streamed import checkpoint_directory
from cut.trellis import packed_files
from reference.config import read_text_config
from reference.model import CHECKPOINT_FILE, TEXT_PREFIX


def read_header(path: Path) -> dict[str, dict]:
    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hdr_len))
    header.pop("__metadata__", None)
    return header


def piece_of(name: str) -> tuple[str, int | None]:
    if name == "embed.weight":
        return ("input table (host)", None)
    if name == "unembed.weight":
        return ("output table", None)
    if not name.startswith("layers."):
        return ("other", None)
    parts = name.split(".")
    layer = int(parts[1])
    rest = ".".join(parts[2:])
    if rest.startswith("mlp.experts.w13"):
        return ("experts gate/up", layer)
    if rest.startswith("mlp.experts.w2"):
        return ("experts down", layer)
    if rest.startswith("attn."):
        return ("attention", layer)
    if rest.startswith("controllers."):
        return ("loop gates", layer)
    return ("other", layer)


class Sizes:
    def __init__(self) -> None:
        ckpt_dir = checkpoint_directory()
        self.config = read_text_config(ckpt_dir)
        self.visits_of: dict[int, int] = {}
        for layer, _ in self.config.visit_order():
            self.visits_of[layer] = self.visits_of.get(layer, 0) + 1
        self.stored: dict[tuple[str, int | None], int] = {}
        self.tensor_bytes: dict[str, int] = {}
        for full, meta in read_header(ckpt_dir / CHECKPOINT_FILE).items():
            if not full.startswith(TEXT_PREFIX):
                continue
            short = full[len(TEXT_PREFIX) :]
            nbytes = int(meta["data_offsets"][1] - meta["data_offsets"][0])
            self.tensor_bytes[short] = nbytes
            k = piece_of(short)
            self.stored[k] = self.stored.get(k, 0) + nbytes

    def expert_weights(self, part: str) -> int:
        c = self.config
        nrows = {"gate-up": 2 * c.expert_intermediate_size, "down": c.hidden_size}.get(part, c.expert_intermediate_size)
        ncols = c.expert_intermediate_size if part == "down" else c.hidden_size
        return c.experts * nrows * ncols

    def share_read(self, piece: str, layer: int | None) -> float:
        if piece.startswith("experts"):
            return self.visits_of[layer] * self.config.experts_per_token / self.config.experts
        if piece == "loop gates":
            return float(self.visits_of[layer] - 1)
        if piece == "input table (host)":
            return 0.0
        return 1.0 if layer is None else float(self.visits_of[layer])

    def read_shipped(self) -> float:
        return sum(sz * self.share_read(*k) for k, sz in self.stored.items())

    def layers_of(self, spec: str) -> list[int]:
        if spec == "*":
            return list(range(self.config.num_layers))
        lo, _, hi = spec.partition("-")
        return list(range(int(lo), int(hi or lo) + 1))


def bits_of_expert_method(method: str, layer: int, part: str, rows: int, columns: int) -> float | None:
    if method.startswith("fit="):
        tot_bits = 0.0
        tot_rows = 0.0
        for p in packed_files(f"layer{layer}.{part}.fit-{method[4:]}"):
            with safe_open(p, framework="pt", device="cpu") as f:
                keys = set(f.keys())
                bits = float(sum(k.startswith(("plane.", "index.")) for k in keys))
                if "tile_experts" in keys:
                    ntiles, t_rows = f.get_slice("start_state").get_shape()
                    held = float(ntiles * t_rows)
                    eff = bits + 8.0 / columns + 8.0 / (t_rows * columns)
                else:
                    n_e = (
                        f.get_slice("experts").get_shape()[0]
                        if "experts" in keys
                        else f.get_slice("scale" if "scale" in keys else "levels").get_shape()[0]
                    )
                    held = float(n_e * rows)
                    eff = (
                        bits
                        + ("row_scale" in keys) * (16.0 / columns)
                        + ("order" in keys) * (16.0 / rows)
                        + ("start_state" in keys) * (8.0 / columns)
                    )
                tot_bits += held * eff
                tot_rows += held
        return (tot_bits / tot_rows) if tot_rows > 0 else 0.0
    kind, bits = method[:-1], int(method[-1])
    return {"night": bits + 0.5, "lloyd": float(bits), "trellis": bits + 8.0 / columns}[kind]


def dense_bits_of(method: str, tensor_name: str, default_bits: float, columns: int = 2304) -> float:
    scale_ovh: float | None = None
    if method.startswith("fit="):
        from cut.fit_dense import dense_path

        p = dense_path(method[4:])
        if not p.exists():
            return default_bits
        with safe_open(p, framework="pt", device="cpu") as f:
            keys = set(f.keys())
            grid = (f.metadata() or {}).get(f"{tensor_name}.grid")
            if f"{tensor_name}.plane.0" in keys:
                columns = f.get_slice(f"{tensor_name}.plane.0").get_shape()[-1] * 8
            elif f"{tensor_name}.numbers" in keys and f"{tensor_name}.scales" in keys:
                ncols = f.get_slice(f"{tensor_name}.numbers").get_shape()[-1]
                nsc = f.get_slice(f"{tensor_name}.scales").get_shape()[-1]
                if nsc > 1:
                    scale_ovh = 16.0 * nsc / ncols
        if not grid:
            return default_bits
        method = grid
    if method.startswith("block"):
        return float(int(method[5:])) + (scale_ovh if scale_ovh is not None else 0.5)
    if method.startswith("rows"):
        return float(int(method[4:]))
    if method.startswith("trellis"):
        return float(int(method[7:])) + 8.0 / columns
    return default_bits


def today_runs(sizes: Sizes) -> list[dict]:
    cfg = sizes.config
    runs: list[dict] = []
    for p in sorted(results_directory().glob("*.json"), key=lambda x: x.stat().st_mtime):
        rep = json.loads(p.read_text())
        if "agree" not in rep:
            continue
        on_card = sum(sz for (pc, _), sz in sizes.stored.items() if pc != "input table (host)")
        read = sizes.read_shipped()
        for member in rep["cut"]:
            lspec, pspec, method = member.split(":")
            part, _, matrix = pspec.partition(".")
            for layer in sizes.layers_of(lspec):
                if part in ("gate-up", "gate", "up", "down"):
                    pc = "experts down" if part == "down" else "experts gate/up"
                    nw = sizes.expert_weights(part)
                    tot_w = sizes.expert_weights("down" if part == "down" else "gate-up")
                    cols = cfg.expert_intermediate_size if part == "down" else cfg.hidden_size
                    bpw = bits_of_expert_method(method, layer, part, nw // cfg.experts // cols, cols)
                    if bpw is None:
                        continue
                    saved = sizes.stored[(pc, layer)] * nw / tot_w - nw * bpw / 8.0
                    share = sizes.share_read(pc, layer)
                elif part == "attention":
                    saved = 0.0
                    for mname in (matrix,) if matrix else ATTENTION_MATRICES:
                        tname = f"layers.{layer}.attn.{mname}.weight"
                        orig = sizes.tensor_bytes[tname]
                        bpw = dense_bits_of(method, tname, 8.5 if ("block" in method or method.startswith("fit=")) else 8.0)
                        saved += orig - orig * (bpw / 16.0)
                    share = sizes.share_read("attention", layer)
                else:
                    break
                on_card -= saved
                read -= saved * share
            if part == "output":
                orig = sizes.stored[("output table", None)]
                bpw = dense_bits_of(method, "unembed.weight", 8.0)
                kept = orig * (bpw / 16.0)
                on_card -= orig - kept
                read -= orig - kept
        runs.append(
            {
                "name": rep["name"],
                "on_card": on_card,
                "read": read,
                "agree": rep["agree"],
                "kl": rep["kl"],
                "cuts": rep["cut"],
            }
        )
    return runs


def print_runs(title: str, runs: list[dict]) -> None:
    print(title)
    print(f"{'run':46s} {'card GB':>8s} {'read GB':>8s} {'agree %':>8s} {'KL':>9s}  cuts")
    for r in runs:
        print(
            f"{r['name'][-46:]:46s} {r['on_card'] / 1e9:8.3f} {r['read'] / 1e9:8.3f} "
            f"{100.0 * r['agree']:8.2f} {r['kl']:9.5f}  {' '.join(r['cuts'])}"
        )


def main() -> None:
    sizes = Sizes()
    shipped = sum(sizes.stored.values())
    print(f"shipped: {shipped / 1e9:.3f} GB total, {sizes.read_shipped() / 1e9:.3f} GB/tok\n")
    print_runs("scored cuts", today_runs(sizes))


if __name__ == "__main__":
    main()

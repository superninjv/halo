# SPDX-License-Identifier: FSL-1.1-ALv2
"""Quantization cut specifications (`MemberCut`) and uniform / Lloyd / Trellis weight grids."""

from __future__ import annotations

import re

import torch

from cut.streamed import Cut

EXPERT_PARTS = ("gate-up", "gate", "up", "down")
DENSE_PARTS = ("attention", "output", "unquant")
ATTENTION_MATRICES = ("gate_attn", "wq_du", "wk_dv", "wv_dv", "wr_du", "wo_ud")
ATTENTION_NAME = re.compile(r"layers\.(\d+)\.attn\.(\w+)\.weight")
OUTPUT_TABLE = "unembed.weight"
BLOCK_GROUP = 32
NIGHT_GROUP = 32
LLOYD_SAMPLE = 262_144
LLOYD_PASSES = 24


def night_grid(values: torch.Tensor, bits: int) -> torch.Tensor:
    mid = 1 << (bits - 1)
    grp = values.unflatten(-1, (-1, NIGHT_GROUP))
    amax = grp.abs().amax(dim=-1, keepdim=True)
    pos = (grp == amax).any(dim=-1, keepdim=True)
    ext = torch.where(pos, amax, -amax)
    sc = (ext / -mid).half().float()
    safe = torch.where(sc == 0, torch.ones_like(sc), sc)
    q = torch.clamp(torch.round(grp / safe), -mid, mid - 1)
    return (q * sc).reshape(values.shape)


def lloyd_levels(sample: torch.Tensor, bits: int) -> torch.Tensor:
    n = 1 << bits
    qs = (torch.arange(n, device=sample.device, dtype=sample.dtype) + 0.5) / n
    lvls = torch.quantile(sample, qs)
    for _ in range(LLOYD_PASSES):
        idx = torch.bucketize(sample, 0.5 * (lvls[:-1] + lvls[1:]))
        s = torch.zeros_like(lvls).index_add_(0, idx, sample)
        c = torch.zeros_like(lvls).index_add_(0, idx, torch.ones_like(sample))
        lvls = torch.where(c > 0, s / c.clamp(min=1.0), lvls).sort().values
    return lvls


def lloyd_grid(matrix: torch.Tensor, bits: int) -> torch.Tensor:
    flat = matrix.reshape(-1)
    stride = max(1, flat.numel() // LLOYD_SAMPLE) | 1
    lvls = lloyd_levels(flat[::stride].contiguous(), bits)
    idx = torch.bucketize(flat, 0.5 * (lvls[:-1] + lvls[1:]))
    return lvls[idx].reshape(matrix.shape)


def row_grid(matrix: torch.Tensor, bits: int) -> torch.Tensor:
    top = (1 << (bits - 1)) - 1
    sc = matrix.abs().amax(dim=-1, keepdim=True) / top
    sc = torch.where(sc == 0, torch.ones_like(sc), sc)
    return torch.round(matrix / sc).clamp_(-top, top).mul_(sc)


def block_grid(matrix: torch.Tensor, bits: int, group: int = BLOCK_GROUP) -> torch.Tensor:
    top = (1 << (bits - 1)) - 1
    grp = matrix.unflatten(-1, (-1, group))
    sc = (grp.abs().amax(dim=-1, keepdim=True) / top).half().float()
    safe = torch.where(sc == 0, torch.ones_like(sc), sc)
    return (torch.round(grp / safe).clamp_(-top, top) * sc).reshape(matrix.shape)


def dense_method_by_name(name: str):
    if name.startswith("fit="):
        from cut import fit_dense

        tag = name[4:]
        return lambda tensor_name, matrix: fit_dense.load_fitted(tag, tensor_name, matrix)
    kind, bits = name[:-1], int(name[-1])
    if kind == "rows":
        return lambda _tensor_name, matrix: row_grid(matrix, bits)
    if kind == "block":
        return lambda _tensor_name, matrix: block_grid(matrix, bits)
    raise SystemExit(f"unsupported dense method: {name}")


def per_matrix(fn):
    def apply_layer(_layer: int, _part: str, matrices: torch.Tensor) -> torch.Tensor:
        for i in range(matrices.shape[0]):
            matrices[i] = fn(matrices[i])
        return matrices

    return apply_layer


def method_by_name(name: str):
    if name.startswith("fit="):
        from cut import trellis

        tag = name[4:]

        def load_fit(layer: int, part: str, matrices: torch.Tensor) -> torch.Tensor:
            trellis.decode_layer(f"layer{layer}.{part}.fit-{tag}", matrices)
            return matrices

        return load_fit
    kind, bits = name[:-1], int(name[-1])
    if kind == "night":
        return per_matrix(lambda m: night_grid(m, bits))
    if kind == "lloyd":
        return per_matrix(lambda m: lloyd_grid(m, bits))
    if kind == "trellis":
        from cut import trellis

        def encode_trellis(layer: int, part: str, matrices: torch.Tensor) -> torch.Tensor:
            tbl = trellis.load_trellis(bits, matrices.device)
            return trellis.code_layer(tbl, bits, f"layer{layer}.{part}.{name}", matrices)

        return encode_trellis
    raise SystemExit(f"unsupported expert method: {name}")


def parse_layers(spec: str, layer_count: int) -> range:
    if spec == "*":
        return range(layer_count)
    lo, _, hi = spec.partition("-")
    return range(int(lo), int(hi or lo) + 1)


class MemberCut(Cut):
    def __init__(self, members: list[str], layer_count: int):
        self.members = []
        for entry in members:
            layers_s, part_s, method_s = entry.split(":")
            part, _, matrix = part_s.partition(".")
            if part not in EXPERT_PARTS + DENSE_PARTS or (
                matrix and (part != "attention" or matrix not in ATTENTION_MATRICES)
            ):
                raise SystemExit(f"invalid cut part: {entry}")
            resolver = method_by_name if part in EXPERT_PARTS else dense_method_by_name
            self.members.append((parse_layers(layers_s, layer_count), (part, matrix), resolver(method_s)))

    def dense(self, name: str, weight: torch.Tensor) -> torch.Tensor:
        for layers, (part, matrix), fn in self.members:
            if part == "output" and name in (OUTPUT_TABLE, "norm.weight"):
                weight = fn(name, weight)
            elif part == "unquant":
                weight = fn(name, weight)
            elif part == "attention":
                m = ATTENTION_NAME.fullmatch(name)
                if m and int(m[1]) in layers and m[2] in ((matrix,) if matrix else ATTENTION_MATRICES):
                    weight = fn(name, weight)
        return weight

    def experts(self, layer: int, gate_up: torch.Tensor, down: torch.Tensor) -> None:
        for layers, (part, _), fn in self.members:
            if layer not in layers or part in DENSE_PARTS:
                continue
            if part == "down":
                fn(layer, part, down)
            elif part == "gate-up":
                fn(layer, part, gate_up)
            else:
                sl = slice(0 if part == "gate" else 1, None, 2)
                gate_up[:, sl] = fn(layer, part, gate_up[:, sl].contiguous())

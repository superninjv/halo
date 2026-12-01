# SPDX-License-Identifier: FSL-1.1-ALv2
"""8-state Trellis-Coded Quantization (TCQ) codec, Viterbi encoder, and GPU bitplane unpacker."""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

CACHE_ENVIRONMENT = "INKLING_CUT_CACHE"
DEFAULT_CACHE = Path(__file__).resolve().parent.parent / ".scratch" / "cut-cache"

STATE_BITS = 8
UNGERBOECK_CHECKS = {
    2: (0o5, 0o2),
    3: (0o13, 0o04),
    4: (0o23, 0o04),
    5: (0o45, 0o10),
    6: (0o103, 0o024),
    7: (0o235, 0o126),
    8: (0o515, 0o362),
}
COMMIT_COLUMNS = 128
ERROR_BINS = 16_384
ERROR_RANGE = 8.0
ROWS_AT_A_TIME = 36_864
FIT_PASSES = 12

_UNPACK_SHIFTS = (7, 6, 5, 4, 3, 2, 1, 0)
_DECODE_EXPERTS_CHUNK = 16


def parity(values: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(values)
    v = values
    while v.any():
        out = out ^ (v & 1)
        v = v >> 1
    return out


def starting_table(levels: torch.Tensor, state_bits: int = STATE_BITS) -> torch.Tensor:
    h0, h1 = UNGERBOECK_CHECKS[state_bits]
    win = torch.arange(1 << (state_bits + 1), device=levels.device)
    sub = (parity(win & h0) << 1) | parity(win & h1)
    return levels.view(-1, 4).T[sub]


class Trellis:
    def __init__(self, table: torch.Tensor):
        self.state_bits = table.shape[0].bit_length() - 2
        st = torch.arange(1 << self.state_bits, device=table.device)
        self.before = torch.stack([(st >> 1) | (top << (self.state_bits - 1)) for top in (0, 1)], dim=0)
        self.window = torch.stack([st | (top << self.state_bits) for top in (0, 1)], dim=0)
        self.set_table(table)

    def set_table(self, table: torch.Tensor) -> None:
        self.table = table
        grid = torch.linspace(-ERROR_RANGE, ERROR_RANGE, ERROR_BINS, device=table.device)
        self.error_of = torch.cat(
            [(grid[i : i + 1024, None, None] - table).square().amin(dim=-1) for i in range(0, ERROR_BINS, 1024)],
            dim=0,
        )

    def step(
        self,
        cost: torch.Tensor,
        values: torch.Tensor,
        weight: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scale = (ERROR_BINS - 1) / (2.0 * ERROR_RANGE)
        idx = ((values + ERROR_RANGE) * scale).round_().clamp_(0, ERROR_BINS - 1).to(torch.int64)
        err = self.error_of[idx]
        if weight is not None:
            err = err * weight.unsqueeze(1)
        nstates = 1 << self.state_bits
        cand = cost.view(-1, 2, nstates // 2).repeat_interleave(2, dim=2) + err.view(-1, 2, nstates)
        return torch.minimum(cand[:, 0], cand[:, 1]), cand[:, 1] < cand[:, 0]

    def search(self, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        nrows, ncols = rows.shape
        r_idx = torch.arange(nrows, device=rows.device)
        windows = torch.empty((nrows, ncols), dtype=torch.int64, device=rows.device)
        choices = torch.empty_like(windows)
        cost = rows.new_zeros((nrows, 1 << self.state_bits))

        for c0 in range(0, ncols, COMMIT_COLUMNS):
            c1 = min(ncols, c0 + COMMIT_COLUMNS)
            back = []
            for c in range(c0, c1):
                cost, top = self.step(cost, rows[:, c])
                back.append(top)
            st = cost.argmin(dim=-1)
            end_st = st
            for c in range(c1 - 1, c0 - 1, -1):
                tbit = back[c - c0][r_idx, st].to(torch.int64)
                windows[:, c] = st | (tbit << self.state_bits)
                st = (st >> 1) | (tbit << (self.state_bits - 1))
            sl = slice(c0, c1)
            choices[:, sl] = (rows[:, sl, None] - self.table[windows[:, sl]]).abs().argmin(dim=-1)
            cost.fill_(float("inf"))
            cost[r_idx, end_st] = 0.0
        return windows, choices

    def values(self, windows: torch.Tensor, choice: torch.Tensor) -> torch.Tensor:
        return self.table[windows, choice]

    def code(self, rows: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(rows)
        for r0 in range(0, rows.shape[0], ROWS_AT_A_TIME):
            sl = slice(r0, r0 + ROWS_AT_A_TIME)
            w, ch = self.search(rows[sl])
            out[sl] = self.values(w, ch)
        return out

    def fit(self, rows: torch.Tensor) -> list[float]:
        mses: list[float] = []
        n_entries = self.table.numel()
        n_choices = self.table.shape[1]
        for _ in range(FIT_PASSES):
            w, ch = self.search(rows)
            mses.append((rows - self.values(w, ch)).square().mean().item())
            flat = (w * n_choices + ch).reshape(-1)
            vals = rows.reshape(-1)
            sums = torch.zeros(n_entries, device=rows.device, dtype=rows.dtype).index_add_(0, flat, vals)
            cnts = torch.zeros_like(sums).index_add_(0, flat, torch.ones_like(vals))
            updated = torch.where(cnts > 0, sums / cnts.clamp(min=1.0), self.table.reshape(-1))
            self.set_table(updated.view_as(self.table))
        return mses


def pack_bits(bits: torch.Tensor) -> torch.Tensor:
    return torch.from_numpy(np.packbits(bits.to(torch.uint8).cpu().numpy(), axis=-1))


def unpack_bits(packed: torch.Tensor, columns: int, device: torch.device | str) -> torch.Tensor:
    return torch.from_numpy(np.unpackbits(packed.numpy(), axis=-1, count=columns)).to(device)


def unpack_bits_device(packed: torch.Tensor, columns: int, shifts: torch.Tensor) -> torch.Tensor:
    bits = (packed.unsqueeze(-1) >> shifts) & 1
    return bits.reshape(*packed.shape[:-1], -1)[..., :columns]


def windows_from_path(start_state: torch.Tensor, path: torch.Tensor, state_bits: int) -> torch.Tensor:
    init = torch.stack([(start_state.to(torch.int64) >> k) & 1 for k in range(state_bits - 1, -1, -1)], dim=-1)
    seq = torch.cat([init, path.to(torch.int64)], dim=-1)
    ncols = path.shape[-1]
    win = torch.zeros_like(path, dtype=torch.int64)
    for k in range(state_bits + 1):
        win |= seq[..., state_bits - k : state_bits - k + ncols] << k
    return win


def cache_directory() -> Path:
    d = Path(os.environ.get(CACHE_ENVIRONMENT, DEFAULT_CACHE))
    d.mkdir(parents=True, exist_ok=True)
    return d


def table_hash(table: torch.Tensor) -> str:
    return hashlib.sha256(table.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def table_path(bits: int) -> Path:
    return cache_directory() / f"trellis-table-{bits}bit.safetensors"


def load_trellis(bits: int, device: torch.device | str) -> Trellis:
    p = table_path(bits)
    if not p.exists():
        raise SystemExit(f"missing trellis table: {p}")
    return Trellis(load_file(p, device=str(device))["table"])


def pack_code(windows: torch.Tensor, choice: torch.Tensor, bits: int) -> tuple[torch.Tensor, list[torch.Tensor]]:
    start = (windows[..., 0] >> 1).to(torch.uint8).cpu()
    planes = [pack_bits(windows & 1)] + [pack_bits((choice >> (p - 1)) & 1) for p in range(1, bits)]
    return start, planes


def save_packed(path: Path, starts: list[torch.Tensor], planes: list[list[torch.Tensor]], extra: dict[str, torch.Tensor]) -> None:
    payload = {f"plane.{p}": torch.cat(grp) for p, grp in enumerate(zip(*planes))}
    payload["start_state"] = torch.cat(starts)
    for k, v in extra.items():
        payload[k] = v.cpu()
    bits = len(planes[0])
    tmp = path.with_suffix(".partial")
    save_file(payload, tmp, metadata={"table_sha256": table_hash(load_file(table_path(bits))["table"])})
    tmp.rename(path)


def save_levels(path: Path, index: list[torch.Tensor], bits: int, extra: dict[str, torch.Tensor]) -> None:
    payload = {f"index.{p}": torch.cat([pack_bits((grp >> p) & 1) for grp in index]) for p in range(bits)}
    for k, v in extra.items():
        payload[k] = v.cpu()
    tmp = path.with_suffix(".partial")
    save_file(payload, tmp)
    tmp.rename(path)


def decoded_experts(path: Path, columns: int, device: torch.device | str):
    with safe_open(path, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        shifts = torch.tensor(_UNPACK_SHIFTS, dtype=torch.uint8, device=device)
        is_levels = "levels" in keys
        if is_levels:
            lvls = f.get_tensor("levels").to(device)
            n_exp = lvls.shape[0]
            n_planes = sum(k.startswith("index.") for k in keys)
            trellis = None
            scale = None
        else:
            bits = sum(k.startswith("plane.") for k in keys)
            trellis = load_trellis(bits, device)
            sha = (f.metadata() or {}).get("table_sha256")
            if sha and sha != table_hash(trellis.table):
                raise SystemExit(f"{path}: table_sha256 mismatch for {bits}-bit trellis table")
            scale = f.get_tensor("scale").to(device)
            n_exp = scale.shape[0]
            lvls = None
            n_planes = bits

        has_rscale = "row_scale" in keys
        has_order = "order" in keys

        for e0 in range(0, n_exp, _DECODE_EXPERTS_CHUNK):
            e1 = min(e0 + _DECODE_EXPERTS_CHUNK, n_exp)
            sl = slice(e0, e1)
            if is_levels:
                idx = unpack_bits_device(f.get_slice("index.0")[sl].to(device), columns, shifts).to(torch.int64)
                for p in range(1, n_planes):
                    idx |= unpack_bits_device(f.get_slice(f"index.{p}")[sl].to(device), columns, shifts).to(torch.int64) << p
                batch = torch.stack([lvls[e0 + i][idx[i]] for i in range(e1 - e0)], dim=0)
            else:
                p0 = unpack_bits_device(f.get_slice("plane.0")[sl].to(device), columns, shifts)
                starts = f.get_slice("start_state")[sl].to(device)
                win = windows_from_path(starts, p0, trellis.state_bits)
                ch = torch.zeros_like(win)
                for p in range(1, n_planes):
                    ch |= unpack_bits_device(f.get_slice(f"plane.{p}")[sl].to(device), columns, shifts).to(torch.int64) << (p - 1)
                batch = trellis.values(win, ch) * scale[sl, None, None]

            if has_rscale:
                batch = batch * f.get_slice("row_scale")[sl].to(device).float().unsqueeze(-1)
            if has_order:
                ord_t = f.get_slice("order")[sl].to(device).to(torch.int64)
                for i in range(e1 - e0):
                    restored = torch.empty_like(batch[i])
                    restored[:, ord_t[i]] = batch[i]
                    yield restored
            else:
                for i in range(e1 - e0):
                    yield batch[i]


def code_layer(trellis: Trellis, bits: int, name: str, matrices: torch.Tensor) -> torch.Tensor:
    path = cache_directory() / f"{name}.safetensors"
    n_exp, nrows, ncols = matrices.shape
    if not path.exists():
        sc = matrices.square().mean(dim=(1, 2)).sqrt()
        starts, planes = [], []
        step = max(1, ROWS_AT_A_TIME // nrows)
        for e0 in range(0, n_exp, step):
            sl = slice(e0, e0 + step)
            unit = (matrices[sl] / sc[sl, None, None]).reshape(-1, ncols)
            w, ch = trellis.search(unit)
            st, pl = pack_code(w.view(-1, nrows, ncols), ch.view(-1, nrows, ncols), bits)
            starts.append(st)
            planes.append(pl)
        save_packed(path, starts, planes, {"scale": sc})
    decode_layer(name, matrices)
    return matrices


def packed_files(name: str) -> list[Path]:
    single = cache_directory() / f"{name}.safetensors"
    return [single] if single.exists() else sorted(cache_directory().glob(f"{name}.b*.safetensors"))


def decoded_layer(name: str, columns: int, device: torch.device | str):
    files = packed_files(name)
    if not files:
        raise SystemExit(f"no packed file for {name} in {cache_directory()}")
    for p in files:
        with safe_open(p, framework="pt", device="cpu") as f:
            eids = f.get_tensor("experts").tolist() if "experts" in f.keys() else None
        for idx, mat in enumerate(decoded_experts(p, columns, device)):
            yield (idx if eids is None else eids[idx]), mat


def decode_layer(name: str, matrices: torch.Tensor) -> None:
    files = packed_files(name)
    if not files:
        raise SystemExit(f"no packed file for {name} in {cache_directory()}")
    with safe_open(files[0], framework="pt", device="cpu") as probe:
        is_tiled = "tile_experts" in probe.keys()

    sq_err = 0.0
    sq_ref = 0.0
    if not is_tiled:
        seen = 0
        for eid, mat in decoded_layer(name, matrices.shape[-1], matrices.device):
            sq_err += (mat - matrices[eid]).square().sum().item()
            sq_ref += matrices[eid].square().sum().item()
            matrices[eid] = mat
            seen += 1
        if seen != matrices.shape[0]:
            raise SystemExit(f"{name}: found {seen}/{matrices.shape[0]} experts")
    else:
        n_exp, nrows, ncols = matrices.shape
        dev = matrices.device
        shifts = torch.tensor(_UNPACK_SHIFTS, dtype=torch.uint8, device=dev)
        covered = torch.zeros((n_exp, nrows), dtype=torch.bool, device="cpu")
        chunk = 256
        for p in files:
            with safe_open(p, framework="pt", device="cpu") as f:
                keys = set(f.keys())
                bits = sum(k.startswith("plane.") for k in keys)
                trellis = load_trellis(bits, dev)
                sha = (f.metadata() or {}).get("table_sha256")
                if sha and sha != table_hash(trellis.table):
                    raise SystemExit(f"{p}: table_sha256 mismatch for {bits}-bit trellis table")
                t_exp = f.get_tensor("tile_experts").tolist()
                t_row = f.get_tensor("tile_row_starts").tolist()
                sc = f.get_tensor("scale").to(dev)
                t_h = f.get_slice("start_state").get_shape()[1]
                ntiles = len(t_exp)
                for t0 in range(0, ntiles, chunk):
                    t1 = min(t0 + chunk, ntiles)
                    sl = slice(t0, t1)
                    p0 = unpack_bits_device(f.get_slice("plane.0")[sl].to(dev), ncols, shifts)
                    win = windows_from_path(f.get_slice("start_state")[sl].to(dev), p0, trellis.state_bits)
                    ch = torch.zeros_like(win)
                    for b_i in range(1, bits):
                        ch |= unpack_bits_device(f.get_slice(f"plane.{b_i}")[sl].to(dev), ncols, shifts).to(torch.int64) << (b_i - 1)
                    dec = trellis.values(win, ch) * sc[sl, None, None]
                    for loc_i, glob_i in enumerate(range(t0, t1)):
                        ei = t_exp[glob_i]
                        r0 = t_row[glob_i]
                        tgt = matrices[ei, r0 : r0 + t_h]
                        sq_err += (dec[loc_i] - tgt).square().sum().item()
                        sq_ref += tgt.square().sum().item()
                        matrices[ei, r0 : r0 + t_h] = dec[loc_i]
                        covered[ei, r0 : r0 + t_h] = True
        if not covered.all():
            raise SystemExit(f"{name}: tiled pack left {int((~covered).sum().item())} rows uncovered")

    snr = f"{-10.0 * math.log10(sq_err / sq_ref):.2f} dB" if sq_err and sq_ref else "exact"
    total_bytes = sum(p.stat().st_size for p in files)
    print(f"{name}: decoded from {total_bytes} bytes, {snr}", flush=True)

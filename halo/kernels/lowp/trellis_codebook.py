"""Trellis-coded quantization codebook, bitplane codec, and 256-state Triton Viterbi encoder.

Each weight in a row is represented by ``bits`` bits (``bits in {2, 3, 4, 5}``):
- 1 path bit shifted into an 8-bit state register (producing a 9-bit window in ``[0, 512)``),
- ``bits - 1`` choice bits selecting one of ``2^(bits - 1)`` entries in that window's row of the
  codebook table ``table[window, choice]``, scaled by one per-expert FP32 scale.

The codebook initializes from Ungerboeck's 8-state amplitude-modulation parity checks
``(0o515, 0o362)`` (Marcellin & Fischer, 1990) and can be refined by alternating Viterbi search
with exact centroid updates. Both a pure-PyTorch reference path and a bit-exact 256-state Triton
Viterbi kernel + zero-temp bitplane unpacker are provided.
"""

from __future__ import annotations

import hashlib

import numpy as np
import torch
import triton
import triton.language as tl

STATE_BITS: int = 8
NUM_STATES: int = 1 << STATE_BITS  # 256
NUM_WINDOWS: int = 1 << (STATE_BITS + 1)  # 512
BIT_WIDTHS: tuple[int, ...] = (2, 3, 4, 5)
UNGERBOECK_CHECKS: dict[int, tuple[int, int]] = {
    2: (0o5, 0o2),
    3: (0o13, 0o04),
    4: (0o23, 0o04),
    5: (0o45, 0o10),
    6: (0o103, 0o024),
    7: (0o235, 0o126),
    8: (0o515, 0o362),
}
COMMIT_COLUMNS: int = 128
ERROR_BINS: int = 16_384
ERROR_RANGE: float = 8.0
ROWS_AT_A_TIME: int = 36_864
FIT_PASSES: int = 12
UNPACK_SHIFTS: tuple[int, ...] = (7, 6, 5, 4, 3, 2, 1, 0)

# Empirically calibrated bit-width half-step multipliers for PV-Trellis STE latent updates:
# measured normalized half-steps on fitted 8-state tables: b2=0.2292, b3=0.1233, b4=0.0454, b5=0.0207.
BIT_LR_MULTIPLIERS: dict[int, float] = {2: 1.0, 3: 0.54, 4: 0.20, 5: 0.09}


def parity(values: torch.Tensor) -> torch.Tensor:
    """Bitwise parity (XOR of set bits) for each non-negative integer in ``values``."""
    v = values.clone()
    result = torch.zeros_like(v)
    while bool(v.any().item()):
        result ^= v & 1
        v = v >> 1
    return result


def gaussian_lloyd_levels(bits: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """Sorted symmetric starting grid of ``2^(bits + 1)`` levels for unit-variance Gaussian weights."""
    if bits not in BIT_WIDTHS:
        raise ValueError(f"bits must be in {BIT_WIDTHS}, got {bits}")
    n_levels = 1 << (bits + 1)
    # Inverse-normal quantile midpoints clamped cleanly inside ERROR_RANGE for stable initialization.
    probs = (torch.arange(n_levels, dtype=torch.float64, device=device) + 0.5) / n_levels
    levels = torch.erfinv(2.0 * probs - 1.0) * (2.0**0.5)
    return levels.to(torch.float32)


def starting_table(levels: torch.Tensor, state_bits: int = STATE_BITS) -> torch.Tensor:
    """Construct the initial ``[2^(state_bits + 1), len(levels) // 4]`` Ungerboeck Trellis table.

    Level ``j`` belongs to subset ``j mod 4``. Window ``w`` (last ``state_bits + 1`` path bits,
    newest lowest) maps to subset ``2 * parity(w & h0) + parity(w & h1)``. Because ``h0`` has bit 0
    set and ``h1`` has bit 0 clear, the two outgoing transitions from any state always land in
    subsets 2 apart (``{0, 2}`` or ``{1, 3}``), maximizing free Euclidean distance.
    """
    if state_bits not in UNGERBOECK_CHECKS:
        raise ValueError(f"unsupported state_bits={state_bits}; expected one of {sorted(UNGERBOECK_CHECKS)}")
    if levels.ndim != 1 or levels.numel() < 4 or levels.numel() % 4 != 0:
        raise ValueError(f"levels must be 1-D with length a positive multiple of 4, got {tuple(levels.shape)}")
    check_high, check_low = UNGERBOECK_CHECKS[state_bits]
    windows = torch.arange(1 << (state_bits + 1), device=levels.device, dtype=torch.int64)
    subset = 2 * parity(windows & check_high) + parity(windows & check_low)
    return levels.to(torch.float32).view(-1, 4).T[subset].contiguous()


def sha256_table(table: torch.Tensor) -> str:
    """Bit-exact SHA-256 hex digest of an FP32 contiguous codebook table."""
    return hashlib.sha256(table.detach().cpu().float().contiguous().numpy().tobytes()).hexdigest()


def pack_bits(bits: torch.Tensor) -> torch.Tensor:
    """Pack a ``[..., columns]`` tensor of ``0/1`` entries into MSB-first uint8 bytes ``[..., ceil(columns/8)]``."""
    arr = bits.detach().to(torch.uint8).cpu().contiguous().numpy()
    return torch.from_numpy(np.packbits(arr, axis=-1))


def unpack_bits(packed: torch.Tensor, columns: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """Unpack MSB-first uint8 bytes ``[..., ceil(columns/8)]`` into ``[..., columns]`` uint8 ``0/1`` entries."""
    arr = packed.detach().to(torch.uint8).cpu().contiguous().numpy()
    return torch.from_numpy(np.unpackbits(arr, axis=-1, count=columns)).to(device)


def unpack_bits_device(packed: torch.Tensor, columns: int, shifts: torch.Tensor | None = None) -> torch.Tensor:
    """Unpack MSB-first packed uint8 bytes ``[..., ceil(columns/8)]`` on-device -> ``[..., columns]`` uint8."""
    if shifts is None:
        shifts = torch.tensor(UNPACK_SHIFTS, dtype=torch.uint8, device=packed.device)
    unpacked = (packed.unsqueeze(-1) >> shifts) & 1
    return unpacked.reshape(*packed.shape[:-1], -1)[..., :columns]


def windows_from_path(start_state: torch.Tensor, path: torch.Tensor, state_bits: int = STATE_BITS) -> torch.Tensor:
    """Reconstruct ``[..., rows, columns]`` int64 windows sequentially from ``start_state`` and ``path`` bits."""
    before = torch.stack([(start_state.long() >> age) & 1 for age in range(state_bits - 1, -1, -1)], dim=-1)
    row = torch.cat([before, path.long()], dim=-1)
    columns = path.shape[-1]
    windows = torch.zeros_like(path, dtype=torch.int64)
    for age in range(state_bits + 1):
        windows |= row[..., state_bits - age : state_bits - age + columns] << age
    return windows


def pack_code(windows: torch.Tensor, choice: torch.Tensor, bits: int) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Pack ``(windows, choice)`` into ``(start_state [..., rows] uint8, planes: bits x [..., rows, ceil(C/8)] uint8)``.

    Plane 0 carries the newest path bit ``windows & 1``; plane ``p >= 1`` carries bit ``p - 1`` of ``choice``.
    """
    if bits not in BIT_WIDTHS:
        raise ValueError(f"bits must be in {BIT_WIDTHS}, got {bits}")
    if windows.shape[-1] == 0:
        raise ValueError("cannot pack zero-column trellis code")
    start_state = (windows[..., 0] >> 1).to(torch.uint8).cpu().contiguous()
    planes = [pack_bits(windows & 1)]
    for p_idx in range(1, bits):
        planes.append(pack_bits((choice >> (p_idx - 1)) & 1))
    return start_state, planes


@triton.jit
def _trellis_unpack_flat_z_kernel(
    start_ptr,
    p0_ptr,
    p1_ptr,
    p2_ptr,
    p3_ptr,
    p4_ptr,
    z_ptr,
    c_bytes,
    columns,
    BITS: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Unpack packed uint8 planes ``[N_rows, C_bytes]`` -> int16 flat LUT index ``[N_rows, C]`` with 0 temps."""
    row_id = tl.program_id(0).to(tl.int64)
    b_tile = tl.program_id(1).to(tl.int64)
    b_offs = b_tile * BLOCK_B + tl.arange(0, BLOCK_B).to(tl.int64)
    b_mask = b_offs < c_bytes
    row_b_base = row_id * c_bytes

    cur = tl.load(p0_ptr + row_b_base + b_offs, mask=b_mask, other=0).to(tl.int32)
    prev_idx = tl.maximum(b_offs - 1, 0)
    prev_load = tl.load(p0_ptr + row_b_base + prev_idx, mask=b_mask & (b_offs > 0), other=0).to(tl.int32)
    start_b = tl.load(start_ptr + row_id).to(tl.int32)
    prev = tl.where(b_offs == 0, start_b, prev_load)
    pair = (prev << 8) | cur

    bit_idx = tl.arange(0, 8)
    shifts = (7 - bit_idx).to(tl.int32)
    win = (pair[:, None] >> shifts[None, :]) & 0x1FF
    z = win << (BITS - 1)
    if BITS >= 2:
        c1 = (tl.load(p1_ptr + row_b_base + b_offs, mask=b_mask, other=0).to(tl.int32)[:, None] >> shifts[None, :]) & 1
        z = z | c1
    if BITS >= 3:
        c2 = (tl.load(p2_ptr + row_b_base + b_offs, mask=b_mask, other=0).to(tl.int32)[:, None] >> shifts[None, :]) & 1
        z = z | (c2 << 1)
    if BITS >= 4:
        c3 = (tl.load(p3_ptr + row_b_base + b_offs, mask=b_mask, other=0).to(tl.int32)[:, None] >> shifts[None, :]) & 1
        z = z | (c3 << 2)
    if BITS >= 5:
        c4 = (tl.load(p4_ptr + row_b_base + b_offs, mask=b_mask, other=0).to(tl.int32)[:, None] >> shifts[None, :]) & 1
        z = z | (c4 << 3)

    col_offs = b_offs[:, None] * 8 + bit_idx[None, :].to(tl.int64)
    c_mask = b_mask[:, None] & (col_offs < columns)
    tl.store(z_ptr + row_id * columns + col_offs, z.to(tl.int16), mask=c_mask)


def unpack_planes_to_flat_index(
    start_state: torch.Tensor,
    planes: list[torch.Tensor],
    columns: int,
    *,
    state_bits: int = STATE_BITS,
    use_triton: bool | None = None,
) -> torch.Tensor:
    """Unpack packed bitplanes ``[..., rows, ceil(C/8)]`` -> int16 flat table index ``z = (w << (b - 1)) | c``."""
    bits = len(planes)
    if bits not in BIT_WIDTHS:
        raise ValueError(f"bits must be in {BIT_WIDTHS}, got {bits}")
    if use_triton is None:
        use_triton = start_state.is_cuda

    if use_triton and state_bits == 8:
        lead_shape = start_state.shape
        n_rows = start_state.numel()
        st_c = start_state.contiguous().reshape(n_rows)
        pls_c = [p.contiguous().reshape(n_rows, p.shape[-1]) for p in planes]
        p_args = [pls_c[i] if i < bits else pls_c[0] for i in range(5)]
        c_bytes = pls_c[0].shape[-1]
        z_out = torch.empty((n_rows, columns), dtype=torch.int16, device=start_state.device)
        block_b = 64
        grid = (n_rows, (c_bytes + block_b - 1) // block_b)
        _trellis_unpack_flat_z_kernel[grid](
            st_c,
            p_args[0],
            p_args[1],
            p_args[2],
            p_args[3],
            p_args[4],
            z_out,
            c_bytes,
            columns,
            BITS=bits,
            BLOCK_B=block_b,
            num_warps=4,
        )
        return z_out.reshape(*lead_shape, columns)

    if state_bits == 8:
        dev = start_state.device
        p0 = planes[0]
        prev = torch.cat([start_state.unsqueeze(-1), p0[..., :-1]], dim=-1)
        pair = (prev.to(torch.int32) << 8) | p0.to(torch.int32)
        shifts_i32 = torch.tensor(UNPACK_SHIFTS, dtype=torch.int32, device=dev)
        shifts_u8 = torch.tensor(UNPACK_SHIFTS, dtype=torch.uint8, device=dev)
        z = (((pair.unsqueeze(-1) >> shifts_i32) & 0x1FF) << (bits - 1)).to(torch.int16)
        for p_idx in range(1, bits):
            cb = ((planes[p_idx].unsqueeze(-1) >> shifts_u8) & 1).to(torch.int16) << (p_idx - 1)
            z |= cb
        return z.reshape(*p0.shape[:-1], -1)[..., :columns].contiguous()

    shifts = torch.tensor(UNPACK_SHIFTS, dtype=torch.uint8, device=start_state.device)
    path_bits = unpack_bits_device(planes[0], columns, shifts)
    windows = windows_from_path(start_state, path_bits, state_bits)
    choice = torch.zeros_like(windows)
    for p_idx in range(1, bits):
        choice |= unpack_bits_device(planes[p_idx], columns, shifts).long() << (p_idx - 1)
    return ((windows << (bits - 1)) | choice).to(torch.int16)


@triton.jit
def _trellis_viterbi_block_kernel(
    Idx,
    Weight,
    ErrorOf,
    EndState,
    TopBuf,
    Windows,
    stride_idx_r,
    stride_w_r,
    stride_top_r,
    stride_top_c,
    stride_win_r,
    block_len,
    commit_len,
    INIT_FROM_END: tl.constexpr,
    STATES: tl.constexpr,
    STATE_BITS_K: tl.constexpr,
):
    """Fused 256-state forward Viterbi + backward traceback for one row across ``[0, block_len)`` columns.

    Matches ``TrellisCodebook.step`` bit-for-bit, keeping the 256-state cost vector in registers for
    the entire block.
    """
    row = tl.program_id(0).to(tl.int64)
    states_ar = tl.arange(0, STATES)
    HALF: tl.constexpr = STATES // 2

    if INIT_FROM_END:
        start_s = tl.load(EndState + row)
        cost = tl.where(states_ar == start_s, 0.0, float("inf"))
    else:
        cost = tl.zeros((STATES,), dtype=tl.float32)

    idx_row = Idx + row * stride_idx_r
    w_row = Weight + row * stride_w_r
    top_row = TopBuf + row * stride_top_r

    for col in range(0, block_len):
        idx = tl.load(idx_row + col).to(tl.int64)
        w = tl.load(w_row + col).to(tl.float32)
        err_base = ErrorOf + idx * (2 * STATES)
        e0 = tl.load(err_base + states_ar).to(tl.float32) * w
        e1 = tl.load(err_base + STATES + states_ar).to(tl.float32) * w

        c_lo, c_hi = tl.split(tl.reshape(cost, (2, HALF)).trans())
        e0_even, e0_odd = tl.split(tl.reshape(e0, (HALF, 2)))
        e1_even, e1_odd = tl.split(tl.reshape(e1, (HALF, 2)))

        t0_even = c_lo + e0_even
        t1_even = c_hi + e1_even
        t0_odd = c_lo + e0_odd
        t1_odd = c_hi + e1_odd

        new_even = tl.minimum(t0_even, t1_even)
        top_even = (t1_even < t0_even).to(tl.uint8)
        new_odd = tl.minimum(t0_odd, t1_odd)
        top_odd = (t1_odd < t0_odd).to(tl.uint8)

        cost = tl.interleave(new_even, new_odd)
        top = tl.interleave(top_even, top_odd)
        tl.store(top_row + col * stride_top_c + states_ar, top)

    state = tl.argmin(cost, axis=0).to(tl.int32)
    win_row = Windows + row * stride_win_r
    for rev in range(0, block_len):
        col = block_len - 1 - rev
        top_bit = tl.load(top_row + col * stride_top_c + state).to(tl.int32)
        if col == commit_len - 1:
            tl.store(EndState + row, state)
        if col < commit_len:
            tl.store(win_row + col, (state | (top_bit << STATE_BITS_K)).to(tl.int64))
        state = (state >> 1) | (top_bit << (STATE_BITS_K - 1))


def trellis_viterbi_block(
    idx: torch.Tensor,
    weight: torch.Tensor,
    error_of: torch.Tensor,
    end_state: torch.Tensor,
    top_buf: torch.Tensor,
    windows_out: torch.Tensor,
    commit_len: int,
    init_from_end: bool,
    state_bits: int = STATE_BITS,
) -> None:
    """Launch fused 256-state Triton Viterbi forward + traceback for one column block across all rows."""
    rows, block_len = idx.shape
    states = 1 << state_bits
    if error_of.shape[1] != 2 * states:
        raise ValueError(f"error_of second dim must be {2 * states}, got {error_of.shape[1]}")
    _trellis_viterbi_block_kernel[(rows,)](
        idx,
        weight,
        error_of,
        end_state,
        top_buf,
        windows_out,
        idx.stride(0),
        weight.stride(0),
        top_buf.stride(0),
        top_buf.stride(1),
        windows_out.stride(0),
        block_len,
        commit_len,
        INIT_FROM_END=init_from_end,
        STATES=states,
        STATE_BITS_K=state_bits,
        num_warps=4,
    )


class TrellisCodebook:
    """8-state Trellis codebook and Viterbi encoder (PyTorch reference + Triton accelerated path)."""

    def __init__(self, table: torch.Tensor, *, error_bins: int = ERROR_BINS, error_range: float = ERROR_RANGE):
        if table.ndim != 2 or table.shape[0] < 4 or (table.shape[0] & (table.shape[0] - 1)) != 0:
            raise ValueError(f"table must have shape [2^(state_bits+1), 2^(bits-1)], got {tuple(table.shape)}")
        if table.shape[1] not in (2, 4, 8, 16):
            raise ValueError(
                f"table second dim must be 2^(bits-1) in {{2, 4, 8, 16}} for bits in {BIT_WIDTHS}, "
                f"got {tuple(table.shape)}"
            )
        self.state_bits = table.shape[0].bit_length() - 2
        self.bits = table.shape[1].bit_length()
        self.error_bins = int(error_bins)
        self.error_range = float(error_range)
        self.table: torch.Tensor = table.float().contiguous()
        self.error_of: torch.Tensor = torch.empty(0)
        self.set_table(self.table)

    def set_table(self, table: torch.Tensor) -> None:
        self.table = table.float().contiguous()
        centres = torch.linspace(-self.error_range, self.error_range, self.error_bins, device=self.table.device)
        slabs = [
            (centres[first : first + 1024, None, None] - self.table).square().amin(-1)
            for first in range(0, self.error_bins, 1024)
        ]
        self.error_of = torch.cat(slabs, dim=0).contiguous()

    def bin_index(self, values: torch.Tensor) -> torch.Tensor:
        if not bool(torch.isfinite(values).all().item()):
            raise ValueError("trellis Viterbi search requires finite values (got NaN or Inf)")
        scale_bins = (self.error_bins - 1) / (2.0 * self.error_range)
        return ((values + self.error_range) * scale_bins).round().clamp_(0, self.error_bins - 1).long()

    def step(
        self,
        cost: torch.Tensor,
        values: torch.Tensor,
        weight: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance every row's Viterbi DP by one column."""
        index = self.bin_index(values)
        error = self.error_of[index]
        if weight is not None:
            error = error * weight[:, None]
        states = 1 << self.state_bits
        through = cost.view(-1, 2, states // 2).repeat_interleave(2, dim=2) + error.view(-1, 2, states)
        return torch.minimum(through[:, 0], through[:, 1]), through[:, 1] < through[:, 0]

    @torch.no_grad()
    def search_weighted(
        self,
        rows: torch.Tensor,
        weights: torch.Tensor | None = None,
        *,
        commit_columns: int = COMMIT_COLUMNS,
        use_triton: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Find minimum weighted-MSE trellis ``(windows, choice)`` across ``rows [R, C]``."""
        if use_triton is None:
            use_triton = rows.is_cuda and self.state_bits == STATE_BITS
        count, columns = rows.shape
        device = rows.device

        if use_triton and self.state_bits == STATE_BITS:
            w_all = torch.ones_like(rows, dtype=torch.float32) if weights is None else weights.float()
            error_of_c = self.error_of.contiguous()
            windows = torch.empty((count, columns), dtype=torch.int64, device=device)
            choice = torch.empty_like(windows)
            end_state_buf = torch.zeros(count, dtype=torch.int32, device=device)
            top_buf = torch.empty((count, commit_columns, 1 << self.state_bits), dtype=torch.uint8, device=device)
            for first in range(0, columns, commit_columns):
                last = min(columns, first + commit_columns)
                block_len = last - first
                block = slice(first, last)
                idx = self.bin_index(rows[:, block]).to(torch.int32).contiguous()
                w_blk = w_all[:, block].contiguous()
                trellis_viterbi_block(
                    idx,
                    w_blk,
                    error_of_c,
                    end_state_buf,
                    top_buf[:, :block_len, :],
                    windows[:, block],
                    commit_len=block_len,
                    init_from_end=(first > 0),
                    state_bits=self.state_bits,
                )
                choice[:, block] = (rows[:, block, None] - self.table[windows[:, block]]).abs().argmin(-1)
            return windows, choice

        every_row = torch.arange(count, device=device)
        windows = torch.empty((count, columns), dtype=torch.int64, device=device)
        choice = torch.empty_like(windows)
        cost = rows.new_zeros((count, 1 << self.state_bits), dtype=torch.float32)
        for first in range(0, columns, commit_columns):
            last = min(columns, first + commit_columns)
            came_from_top: list[torch.Tensor] = []
            for col in range(first, last):
                w_col = None if weights is None else weights[:, col]
                cost, top = self.step(cost, rows[:, col], weight=w_col)
                came_from_top.append(top)
            state = cost.argmin(-1)
            end_state = state
            for col in range(last - 1, first - 1, -1):
                top = came_from_top[col - first][every_row, state].long()
                windows[:, col] = state | (top << self.state_bits)
                state = (state >> 1) | (top << (self.state_bits - 1))
            block = slice(first, last)
            choice[:, block] = (rows[:, block, None] - self.table[windows[:, block]]).abs().argmin(-1)
            cost = torch.full_like(cost, float("inf"))
            cost[every_row, end_state] = 0.0
        return windows, choice

    @torch.no_grad()
    def search(self, rows: torch.Tensor, *, commit_columns: int = COMMIT_COLUMNS) -> tuple[torch.Tensor, torch.Tensor]:
        return self.search_weighted(rows, None, commit_columns=commit_columns)

    def values(self, windows: torch.Tensor, choice: torch.Tensor) -> torch.Tensor:
        return self.table[windows, choice]

    @torch.no_grad()
    def code(self, rows: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(rows, dtype=torch.float32)
        for first in range(0, rows.shape[0], ROWS_AT_A_TIME):
            piece = slice(first, first + ROWS_AT_A_TIME)
            out[piece] = self.values(*self.search(rows[piece].float()))
        return out.to(rows.dtype)

    @torch.no_grad()
    def fit(self, rows: torch.Tensor, passes: int = FIT_PASSES) -> list[float]:
        """Refine the codebook table by alternating Viterbi search and exact centroid updates."""
        rows_f = rows.float()
        errors: list[float] = []
        for _ in range(passes):
            windows, choice = self.search(rows_f)
            errors.append(float((rows_f - self.values(windows, choice)).square().mean().item()))
            flat = (windows * self.table.shape[1] + choice).reshape(-1)
            sums = torch.zeros(self.table.numel(), device=rows_f.device, dtype=torch.float32)
            sums.index_add_(0, flat, rows_f.reshape(-1))
            counts = torch.zeros_like(sums)
            counts.index_add_(0, flat, torch.ones_like(rows_f.reshape(-1)))
            fitted = torch.where(counts > 0, sums / counts.clamp(min=1.0), self.table.reshape(-1))
            self.set_table(fitted.view_as(self.table))
        return errors

# SPDX-License-Identifier: FSL-1.1-ALv2
"""NVFP4 (E2M1 + E4M3 block-16 scales) and MXFP8 (E4M3 + UE8M0 block-32 scales) codec utilities."""

from __future__ import annotations

import torch

E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
E2M1_LARGEST = 6.0
NVFP4_BLOCK = 16
MXFP8_BLOCK = 32
MXFP8_EXPONENT_BIAS = 127
E4M3_LARGEST = 448.0
FOUROVERSIX_ROW_TARGET = 1536.0
FOUROVERSIX_CANDIDATE_MAXIMA = (6.0, 4.0)
FP32_LARGEST = torch.finfo(torch.float32).max


def nvfp4_byte_table(device: torch.device | str) -> torch.Tensor:
    lut = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=device)
    idx = torch.arange(256, device=device)
    return torch.stack((lut[idx & 0x0F], lut[idx >> 4]), dim=-1)


def unpack_nvfp4(
    codes: torch.Tensor,
    block_scales: torch.Tensor,
    expert_factor: torch.Tensor,
    byte_table: torch.Tensor,
) -> torch.Tensor:
    nrows = codes.shape[0]
    vals = byte_table[codes.to(torch.int64)].view(nrows, -1, NVFP4_BLOCK)
    vals = vals * block_scales.float().unsqueeze(-1)
    vals = vals * expert_factor
    return vals.reshape(nrows, -1)


def unpack_mxfp8(values: torch.Tensor, scale_exponents: torch.Tensor) -> torch.Tensor:
    nrows = values.shape[0]
    scale = torch.exp2(scale_exponents.float() - float(MXFP8_EXPONENT_BIAS))
    out = values.float().view(*scale_exponents.shape, MXFP8_BLOCK) * scale.unsqueeze(-1)
    return out.reshape(nrows, -1)


def split_gate_and_up(gate_up_interleaved: torch.Tensor) -> torch.Tensor:
    nrows, ncols = gate_up_interleaved.shape
    return gate_up_interleaved.view(nrows // 2, 2, ncols).transpose(0, 1).reshape(nrows, ncols)


def round_to_e2m1(scaled: torch.Tensor) -> torch.Tensor:
    mag = scaled.abs()
    out = torch.full_like(mag, 6.0)
    out = torch.where(mag <= 5.0, 4.0, out)
    out = torch.where(mag < 3.5, 3.0, out)
    out = torch.where(mag <= 2.5, 2.0, out)
    out = torch.where(mag < 1.75, 1.5, out)
    out = torch.where(mag <= 1.25, 1.0, out)
    out = torch.where(mag < 0.75, 0.5, out)
    out = torch.where(mag <= 0.25, 0.0, out)
    return torch.where(scaled < 0, -out, out)


def pairwise_block_sum(error: torch.Tensor) -> torch.Tensor:
    cur = error
    while cur.shape[-1] > 1:
        cur = cur.unflatten(-1, (-1, 2)).sum(dim=-1)
    return cur.squeeze(-1)


def round_rows_to_nvfp4_fouroversix(rows: torch.Tensor) -> torch.Tensor:
    one = torch.ones((), dtype=torch.float32, device=rows.device)
    row_max = rows.abs().amax(dim=-1, keepdim=True)
    enc = torch.clamp(torch.full_like(row_max, FOUROVERSIX_ROW_TARGET) / row_max, max=FP32_LARGEST)
    dec = one / enc
    outer = row_max * (1.0 / FOUROVERSIX_ROW_TARGET)

    blks = rows.unflatten(-1, (-1, NVFP4_BLOCK))
    blk_max = blks.abs().amax(dim=-1)

    best_rec = None
    best_err = None
    for target in FOUROVERSIX_CANDIDATE_MAXIMA:
        bscale = torch.clamp(blk_max * (enc * (1.0 / target)), max=E4M3_LARGEST)
        bscale = bscale.to(torch.float8_e4m3fn).float()
        inv = torch.clamp(one / (bscale * dec), max=FP32_LARGEST)
        rec = round_to_e2m1(blks * inv.unsqueeze(-1)) * bscale.unsqueeze(-1)
        err = pairwise_block_sum((rec * outer.unsqueeze(-1) - blks).abs())
        if best_rec is None:
            best_rec, best_err = rec, err
        else:
            pick = (err < best_err).unsqueeze(-1)
            best_rec = torch.where(pick, rec, best_rec)
            best_err = torch.minimum(err, best_err)
    return (best_rec * outer.unsqueeze(-1)).reshape(rows.shape)


def mxfp8_scale_exponents(blocks: torch.Tensor) -> torch.Tensor:
    raw_sc = blocks.abs().amax(dim=-1) * (1.0 / E4M3_LARGEST)
    exp = ((raw_sc.view(torch.int32) + 0x007FFFFF) & 0x7F800000) >> 23
    return torch.where(raw_sc <= 2.0**-127, 0, torch.clamp(exp, max=254))


def exponent_to_scale(exponent: torch.Tensor) -> torch.Tensor:
    f = (exponent.to(torch.int32) << 23).view(torch.float32)
    return torch.where(exponent == 0, torch.full_like(f, 2.0**-127), f)


def round_rows_to_mxfp8(rows: torch.Tensor) -> torch.Tensor:
    blks = rows.unflatten(-1, (-1, MXFP8_BLOCK))
    exp = mxfp8_scale_exponents(blks)
    sc = exponent_to_scale(exp)
    inv = torch.where(exp == 0, torch.full_like(sc, 2.0**127), torch.ones_like(sc) / sc)
    q = torch.clamp(blks * inv.unsqueeze(-1), -E4M3_LARGEST, E4M3_LARGEST).to(torch.float8_e4m3fn)
    return (q.float() * sc.unsqueeze(-1)).reshape(rows.shape)


def encode_e2m1_codes(scaled: torch.Tensor) -> torch.Tensor:
    r = round_to_e2m1(scaled)
    mag_lut = torch.tensor(E2M1_VALUES[:8], dtype=torch.float32, device=scaled.device)
    mag_idx = torch.searchsorted(mag_lut, r.abs())
    return mag_idx | (torch.signbit(scaled).to(torch.int64) << 3)


def encode_nvfp4(
    matrix: torch.Tensor,
    outer_scale_denominator: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    one = torch.ones((), dtype=torch.float32, device=matrix.device)
    amax = matrix.abs().amax().reshape(1)
    efac = amax / outer_scale_denominator
    blks = matrix.view(matrix.shape[0], -1, NVFP4_BLOCK)
    bmax = blks.abs().amax(dim=-1)
    bscale = (bmax / (torch.full_like(bmax, E2M1_LARGEST) * efac)).to(torch.float8_e4m3fn)
    denom = bscale.float() * efac
    inv = torch.where(denom > 0, one / denom, torch.zeros_like(denom))
    codes = encode_e2m1_codes(blks * inv.unsqueeze(-1)).reshape(matrix.shape[0], -1)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8)
    return packed, bscale, amax

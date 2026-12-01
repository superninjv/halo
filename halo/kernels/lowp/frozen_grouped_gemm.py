"""Fused tile-decode Triton grouped GEMM and bounded-chunked fallback for frozen NVFP4/MXFP8 expert banks.

Decodes each ``[BLOCK_N, BLOCK_K]`` weight tile from packed NVFP4 nibbles or MXFP8 bytes directly into bf16 inside
registers/SRAM and feeds it straight into ``tl.dot`` for both forward (``Y = X @ W^T``) and input backward
(``dX = dY @ W``), eliminating the multi-GiB full-bank bf16 HBM materialization while preserving ``dequant_triton``'s
exact decoding boundary and zero host-sync scheduling.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag, env_non_negative_int
from halo.kernels.lowp.dequant_triton import _e2m1
from halo.kernels.lowp.fake_quant_triton import mul_rn, pow2
from halo.kernels.lowp.quantization import E8M0_BIAS, E8M0_NAN

_E8M0_BIAS = tl.constexpr(E8M0_BIAS)
_E8M0_NAN = tl.constexpr(E8M0_NAN)

# Tile dimensions: BLOCK_K=64 divides both NVFP4's 16-element and MXFP8's 32-element scale blocks and all Inkling 2
# hidden/intermediate widths (2304, 4608).
FROZEN_GEMM_BLOCK_M = 64
FROZEN_GEMM_BLOCK_N = 64
FROZEN_GEMM_BLOCK_K = 64

_SUPPORTED_ACTIVATION_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_SUPPORTED_OFFS_DTYPES = (torch.int32, torch.int64)

# Opt-in until Hopper (sm_90) / Blackwell (sm_103) hardware forward+backward parity is qualified against the
# dequantize-plus-grouped-MM reference.
_FUSED_GEMM_ENABLED = env_flag("HALO_FROZEN_BANK_FUSED_GEMM", False)
_CHUNK_EXPERTS = env_non_negative_int("HALO_FROZEN_BANK_CHUNK_EXPERTS", 0)


def frozen_bank_fused_gemm_enabled() -> bool:
    return _FUSED_GEMM_ENABLED


def frozen_bank_chunk_experts() -> int:
    return _CHUNK_EXPERTS


def supports_fused_frozen_gemm(data: torch.Tensor, in_features: int) -> bool:
    """Whether the fused tile-decode grouped GEMM admits this bank: CUDA, non-negative K a multiple of
    ``FROZEN_GEMM_BLOCK_K``."""
    return data.is_cuda and in_features >= 0 and in_features % FROZEN_GEMM_BLOCK_K == 0


def _validate_bank_tensors(
    data: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    quant_format: str,
) -> tuple[int, int, int]:
    """Validate bank tensor ranks, dtypes, devices, scale layout, and tile-aligned K; return ``(E, N, K)``."""
    if quant_format not in ("nvfp4", "mxfp8"):
        raise ValueError(f"frozen grouped GEMM supports 'nvfp4' or 'mxfp8', got {quant_format!r}")
    if data.ndim != 3:
        raise ValueError(f"bank data must be 3-D [E, N, packed_K], got shape {tuple(data.shape)}")
    num_experts, out_features, packed_k = data.shape
    is_nvfp4 = quant_format == "nvfp4"
    in_features = packed_k * (2 if is_nvfp4 else 1)
    if in_features < 0 or in_features % FROZEN_GEMM_BLOCK_K != 0:
        raise ValueError(
            f"fused frozen grouped GEMM requires non-negative K divisible by {FROZEN_GEMM_BLOCK_K}, got K={in_features}"
        )
    if scales.device != data.device:
        raise ValueError(f"bank scales device {scales.device} does not match data device {data.device}")
    block_size = 16 if is_nvfp4 else 32
    expected_scales = (num_experts, out_features, in_features // block_size)
    if tuple(scales.shape) != expected_scales:
        raise ValueError(
            f"{quant_format} bank of data {tuple(data.shape)} requires scales shape {expected_scales}, "
            f"got {tuple(scales.shape)}"
        )
    if is_nvfp4:
        if data.dtype != torch.uint8:
            raise ValueError(f"nvfp4 bank data must be uint8, got {data.dtype}")
        if scales.dtype != torch.float8_e4m3fn:
            raise ValueError(f"nvfp4 bank scales must be float8_e4m3fn, got {scales.dtype}")
        if global_scale is None or global_scale.ndim != 1 or global_scale.shape != (num_experts,):
            actual = None if global_scale is None else tuple(global_scale.shape)
            raise ValueError(f"nvfp4 bank requires 1-D global_scale of shape ({num_experts},), got {actual}")
        if global_scale.device != data.device:
            raise ValueError(f"bank global_scale device {global_scale.device} does not match data device {data.device}")
    else:
        if data.dtype != torch.float8_e4m3fn:
            raise ValueError(f"mxfp8 bank data must be float8_e4m3fn, got {data.dtype}")
        if scales.dtype != torch.uint8:
            raise ValueError(f"mxfp8 bank scales must be uint8, got {scales.dtype}")
        if global_scale is not None:
            raise ValueError(f"mxfp8 bank must not carry global_scale, got shape {tuple(global_scale.shape)}")
    return num_experts, out_features, in_features


def _validate_tiles(
    tiles: tuple[torch.Tensor, torch.Tensor, torch.Tensor], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if len(tiles) != 3:
        raise ValueError(f"tiles must be a 3-tuple (tile_expert, tile_start, tile_end), got length {len(tiles)}")
    tile_expert, tile_start, tile_end = tiles
    for name, tensor in (("tile_expert", tile_expert), ("tile_start", tile_start), ("tile_end", tile_end)):
        if tensor.ndim != 1:
            raise ValueError(f"{name} must be 1-D, got shape {tuple(tensor.shape)}")
        if tensor.device != device:
            raise ValueError(f"{name} device {tensor.device} does not match activation device {device}")
        if tensor.dtype not in _SUPPORTED_OFFS_DTYPES:
            raise ValueError(f"{name} must be int32 or int64, got {tensor.dtype}")
    if not (tile_expert.shape == tile_start.shape == tile_end.shape):
        raise ValueError(
            f"tile descriptor lengths must match, got {tile_expert.shape}, {tile_start.shape}, {tile_end.shape}"
        )
    return tile_expert.contiguous(), tile_start.contiguous(), tile_end.contiguous()


@triton.jit(do_not_specialize=["num_experts", "total_rows", "max_tiles"])
def _build_grouped_tiles_kernel(
    offs_ptr,
    tile_expert_ptr,
    tile_start_ptr,
    tile_end_ptr,
    num_experts,
    total_rows,
    max_tiles,
    BLOCK_M: tl.constexpr,
):
    """Build flat ``(expert_id, row_start, row_end)`` descriptors on device with zero host sync.

    All row arithmetic runs in int64 and clamps each expert's end into ``[prev_end, total_rows]``, so malformed
    (negative, decreasing, or oversized) offsets cannot emit out-of-bounds tile bounds. Empty experts emit zero tiles;
    unused trailing slots stay ``-1``."""
    zero_i64 = tl.full((), 0, tl.int64)
    total_rows_i64 = zero_i64 + total_rows
    max_tiles_i64 = zero_i64 + max_tiles
    block_m_i64 = tl.full((), BLOCK_M, tl.int64)
    cursor = zero_i64
    prev_end = zero_i64
    for e in range(num_experts):
        raw_end = tl.load(offs_ptr + (zero_i64 + e)).to(tl.int64)
        end = tl.minimum(tl.maximum(raw_end, prev_end), total_rows_i64)
        count = end - prev_end
        if count > 0:
            n_tiles = (count + block_m_i64 - 1) // block_m_i64
            for t in range(n_tiles):
                row_start = prev_end + (zero_i64 + t) * block_m_i64
                row_end = tl.minimum(row_start + block_m_i64, end)
                if cursor < max_tiles_i64:
                    tl.store(tile_expert_ptr + cursor, tl.full((), 0, tl.int32) + e)
                    tl.store(tile_start_ptr + cursor, row_start)
                    tl.store(tile_end_ptr + cursor, row_end)
                cursor += 1
        prev_end = end


@triton.jit
def _decode_weight_tile_bf16(
    data_ptr,
    scales_ptr,
    global_ptr,
    e,
    n_offs,
    n_valid,
    k0,
    N,
    K: tl.constexpr,
    IS_NVFP4: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Decode ``W[e, n_offs, k0:k0+BLOCK_K]`` into ``[BLOCK_N, BLOCK_K]`` bf16, matching ``dequant_triton``.

    Invalid ``n`` lanes are explicitly zeroed *after* multiplying by the expert/block scales so padded lanes never
    evaluate ``0 * Inf -> NaN`` when a real expert holds an infinite scale, while real NaNs in valid lanes are
    preserved verbatim."""
    zero_i64 = tl.full((), 0, tl.int64)
    e_i64 = e.to(tl.int64)
    k0_i64 = zero_i64 + k0
    row_idx = e_i64 * N + tl.where(n_valid, n_offs, zero_i64).to(tl.int64)
    if IS_NVFP4:
        half_k = tl.arange(0, BLOCK_K // 2).to(tl.int64)
        packed = tl.load(
            data_ptr + row_idx[:, None] * (K // 2) + (k0_i64 // 2 + half_k)[None, :],
            mask=n_valid[:, None],
            other=0,
        ).to(tl.int32)
        elems = tl.reshape(tl.join(_e2m1(packed & 0x0F), _e2m1(packed >> 4)), [BLOCK_N, BLOCK_K // 16, 16])
        s_offs = tl.arange(0, BLOCK_K // 16).to(tl.int64)
        scales = tl.load(
            scales_ptr + row_idx[:, None] * (K // 16) + (k0_i64 // 16 + s_offs)[None, :],
            mask=n_valid[:, None],
            other=0.0,
        ).to(tl.float32)
        g_scale = tl.load(global_ptr + e_i64)
        scales = mul_rn(scales, g_scale)
        w_fp32 = tl.reshape(mul_rn(elems, scales[:, :, None]), [BLOCK_N, BLOCK_K])
    else:
        k_offs = tl.arange(0, BLOCK_K).to(tl.int64)
        raw = tl.load(
            data_ptr + row_idx[:, None] * K + (k0_i64 + k_offs)[None, :],
            mask=n_valid[:, None],
            other=0.0,
        ).to(tl.float32)
        elems = tl.reshape(raw, [BLOCK_N, BLOCK_K // 32, 32])
        s_offs = tl.arange(0, BLOCK_K // 32).to(tl.int64)
        codes = tl.load(
            scales_ptr + row_idx[:, None] * (K // 32) + (k0_i64 // 32 + s_offs)[None, :],
            mask=n_valid[:, None],
            other=0,
        ).to(tl.int32)
        scales = tl.where(codes == _E8M0_NAN, float("nan"), pow2(codes - _E8M0_BIAS))
        w_fp32 = tl.reshape(mul_rn(elems, scales[:, :, None]), [BLOCK_N, BLOCK_K])
    w_fp32 = tl.where(n_valid[:, None], w_fp32, 0.0)
    return w_fp32.to(tl.bfloat16)


@triton.jit(do_not_specialize=["stride_x_m", "stride_y_m", "N", "num_experts", "total_rows"])
def _frozen_grouped_fwd_kernel(
    x_ptr,
    data_ptr,
    scales_ptr,
    global_ptr,
    y_ptr,
    tile_expert_ptr,
    tile_start_ptr,
    tile_end_ptr,
    N,
    num_experts,
    total_rows,
    stride_x_m,
    stride_y_m,
    K: tl.constexpr,
    IS_NVFP4: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Forward ``Y_e = X_e @ W_e^T`` with tile-local weight decode to bf16 -> ``X.dtype``."""
    zero_i64 = tl.full((), 0, tl.int64)
    tile_id = tl.program_id(0).to(tl.int64)
    e = tl.load(tile_expert_ptr + tile_id).to(tl.int64)
    if e < 0:
        return
    if e >= num_experts:
        return
    total_rows_i64 = zero_i64 + total_rows
    row_start = tl.minimum(tl.maximum(tl.load(tile_start_ptr + tile_id).to(tl.int64), zero_i64), total_rows_i64)
    row_end = tl.minimum(tl.maximum(tl.load(tile_end_ptr + tile_id).to(tl.int64), row_start), total_rows_i64)
    if row_start >= row_end:
        return
    n_pid = tl.program_id(1).to(tl.int64)

    m_offs = row_start + tl.arange(0, BLOCK_M).to(tl.int64)
    n_offs = n_pid * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    m_valid = m_offs < row_end
    n_valid = n_offs < N
    m_safe = tl.where(m_valid, m_offs, zero_i64)
    n_safe = tl.where(n_valid, n_offs, zero_i64)
    stride_x_m_i64 = zero_i64 + stride_x_m
    stride_y_m_i64 = zero_i64 + stride_y_m

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    k_arange = tl.arange(0, BLOCK_K).to(tl.int64)
    for k0 in range(0, K, BLOCK_K):
        x = tl.load(
            x_ptr + m_safe[:, None] * stride_x_m_i64 + (zero_i64 + k0 + k_arange)[None, :],
            mask=m_valid[:, None],
            other=0.0,
        )
        w_bf16 = _decode_weight_tile_bf16(
            data_ptr, scales_ptr, global_ptr, e, n_offs, n_valid, k0, N, K, IS_NVFP4, BLOCK_N, BLOCK_K
        )
        w = w_bf16.to(x.dtype)
        acc += tl.dot(x, tl.trans(w), input_precision=INPUT_PRECISION)

    out_mask = m_valid[:, None] & n_valid[None, :]
    tl.store(
        y_ptr + m_safe[:, None] * stride_y_m_i64 + n_safe[None, :], acc.to(y_ptr.dtype.element_ty), mask=out_mask
    )


@triton.jit(do_not_specialize=["stride_dy_m", "stride_dx_m", "N", "num_experts", "total_rows"])
def _frozen_grouped_bwd_dx_kernel(
    dy_ptr,
    data_ptr,
    scales_ptr,
    global_ptr,
    dx_ptr,
    tile_expert_ptr,
    tile_start_ptr,
    tile_end_ptr,
    N,
    num_experts,
    total_rows,
    stride_dy_m,
    stride_dx_m,
    K: tl.constexpr,
    IS_NVFP4: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Input backward ``dX_e = dY_e @ W_e`` with tile-local weight decode aligned along output ``K``."""
    zero_i64 = tl.full((), 0, tl.int64)
    tile_id = tl.program_id(0).to(tl.int64)
    e = tl.load(tile_expert_ptr + tile_id).to(tl.int64)
    if e < 0:
        return
    if e >= num_experts:
        return
    total_rows_i64 = zero_i64 + total_rows
    row_start = tl.minimum(tl.maximum(tl.load(tile_start_ptr + tile_id).to(tl.int64), zero_i64), total_rows_i64)
    row_end = tl.minimum(tl.maximum(tl.load(tile_end_ptr + tile_id).to(tl.int64), row_start), total_rows_i64)
    if row_start >= row_end:
        return
    k_pid = tl.program_id(1).to(tl.int64)
    k0 = k_pid * BLOCK_K

    m_offs = row_start + tl.arange(0, BLOCK_M).to(tl.int64)
    m_valid = m_offs < row_end
    m_safe = tl.where(m_valid, m_offs, zero_i64)
    k_offs = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
    stride_dy_m_i64 = zero_i64 + stride_dy_m
    stride_dx_m_i64 = zero_i64 + stride_dx_m

    acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
    n_arange = tl.arange(0, BLOCK_N).to(tl.int64)
    for n0 in range(0, N, BLOCK_N):
        n_offs = (zero_i64 + n0) + n_arange
        n_valid = n_offs < N
        n_safe = tl.where(n_valid, n_offs, zero_i64)
        dy = tl.load(
            dy_ptr + m_safe[:, None] * stride_dy_m_i64 + n_safe[None, :],
            mask=m_valid[:, None] & n_valid[None, :],
            other=0.0,
        )
        w_bf16 = _decode_weight_tile_bf16(
            data_ptr, scales_ptr, global_ptr, e, n_offs, n_valid, k0, N, K, IS_NVFP4, BLOCK_N, BLOCK_K
        )
        w = w_bf16.to(dy.dtype)
        acc += tl.dot(dy, w, input_precision=INPUT_PRECISION)

    tl.store(
        dx_ptr + m_safe[:, None] * stride_dx_m_i64 + k_offs[None, :],
        acc.to(dx_ptr.dtype.element_ty),
        mask=m_valid[:, None],
    )


def build_grouped_tiles(
    offs: torch.Tensor,
    total_tokens: int,
    block_m: int = FROZEN_GEMM_BLOCK_M,
    *,
    num_experts: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build device-side tile descriptors ``(tile_expert, tile_start, tile_end)`` with zero host sync."""
    if offs.ndim != 1:
        raise ValueError(f"offs must be 1-D, got shape {tuple(offs.shape)}")
    if offs.dtype not in _SUPPORTED_OFFS_DTYPES:
        raise ValueError(f"offs must be int32 or int64, got {offs.dtype}")
    if total_tokens < 0:
        raise ValueError(f"total_tokens must be non-negative, got {total_tokens}")
    if block_m <= 0:
        raise ValueError(f"block_m must be positive, got {block_m}")
    actual_experts = offs.numel()
    if num_experts is not None and actual_experts != num_experts:
        raise ValueError(f"offs length ({actual_experts}) does not match num_experts ({num_experts})")
    max_tiles = triton.cdiv(total_tokens, block_m) + actual_experts
    tile_expert = torch.full((max_tiles,), -1, dtype=torch.int32, device=offs.device)
    tile_start = torch.zeros((max_tiles,), dtype=torch.int64, device=offs.device)
    tile_end = torch.zeros((max_tiles,), dtype=torch.int64, device=offs.device)
    if total_tokens > 0 and actual_experts > 0:
        _build_grouped_tiles_kernel[(1,)](
            offs.contiguous(),
            tile_expert,
            tile_start,
            tile_end,
            actual_experts,
            total_tokens,
            max_tiles,
            BLOCK_M=block_m,
        )
    return tile_expert, tile_start, tile_end


def frozen_grouped_gemm_fwd(
    mat_a: torch.Tensor,
    data: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    quant_format: str,
    offs: torch.Tensor,
    tiles: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Fused tile-decode grouped forward ``Y_e = X_e @ W_e^T`` -> ``[total_tokens, N]``."""
    num_experts, out_features, in_features = _validate_bank_tensors(data, scales, global_scale, quant_format)
    if mat_a.ndim != 2:
        raise ValueError(f"mat_a must be 2-D [total_tokens, K], got shape {tuple(mat_a.shape)}")
    if mat_a.device != data.device:
        raise ValueError(f"mat_a device {mat_a.device} does not match bank device {data.device}")
    if mat_a.dtype not in _SUPPORTED_ACTIVATION_DTYPES:
        raise ValueError(f"unsupported activation dtype {mat_a.dtype} for frozen grouped GEMM")
    total_tokens, act_in_features = mat_a.shape
    if act_in_features != in_features:
        raise ValueError(f"mat_a.shape[1] ({act_in_features}) does not match bank in_features ({in_features})")
    if offs.ndim != 1:
        raise ValueError(f"offs must be 1-D, got shape {tuple(offs.shape)}")
    if offs.numel() != num_experts:
        raise ValueError(f"offs length ({offs.numel()}) does not match bank num_experts ({num_experts})")
    if offs.device != mat_a.device:
        raise ValueError(f"offs device {offs.device} does not match mat_a device {mat_a.device}")
    if offs.dtype not in _SUPPORTED_OFFS_DTYPES:
        raise ValueError(f"offs must be int32 or int64, got {offs.dtype}")

    if tiles is None:
        tiles = build_grouped_tiles(offs, total_tokens, FROZEN_GEMM_BLOCK_M, num_experts=num_experts)
    tile_expert, tile_start, tile_end = _validate_tiles(tiles, mat_a.device)
    out = torch.zeros((total_tokens, out_features), device=mat_a.device, dtype=mat_a.dtype)
    if total_tokens == 0 or out_features == 0 or in_features == 0 or num_experts == 0:
        return out, (tile_expert, tile_start, tile_end)
    if mat_a.stride(-1) != 1:
        mat_a = mat_a.contiguous()
    is_nvfp4 = quant_format == "nvfp4"
    g_ptr = global_scale.float().contiguous() if is_nvfp4 else data
    input_precision = "ieee" if mat_a.dtype == torch.float32 else "tf32"
    grid = (tile_expert.shape[0], triton.cdiv(out_features, FROZEN_GEMM_BLOCK_N))
    _frozen_grouped_fwd_kernel[grid](
        mat_a,
        data.contiguous(),
        scales.contiguous(),
        g_ptr,
        out,
        tile_expert,
        tile_start,
        tile_end,
        out_features,
        num_experts,
        total_tokens,
        mat_a.stride(0),
        out.stride(0),
        K=in_features,
        IS_NVFP4=is_nvfp4,
        INPUT_PRECISION=input_precision,
        BLOCK_M=FROZEN_GEMM_BLOCK_M,
        BLOCK_N=FROZEN_GEMM_BLOCK_N,
        BLOCK_K=FROZEN_GEMM_BLOCK_K,
    )
    return out, (tile_expert, tile_start, tile_end)


def frozen_grouped_gemm_bwd_dx(
    grad_out: torch.Tensor,
    data: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    quant_format: str,
    in_features: int,
    tiles: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Fused tile-decode grouped input backward ``dX_e = dY_e @ W_e`` -> ``[total_tokens, K]``."""
    num_experts, out_features, bank_in_features = _validate_bank_tensors(data, scales, global_scale, quant_format)
    if in_features != bank_in_features:
        raise ValueError(f"in_features ({in_features}) does not match bank in_features ({bank_in_features})")
    if grad_out.ndim != 2:
        raise ValueError(f"grad_out must be 2-D [total_tokens, N], got shape {tuple(grad_out.shape)}")
    if grad_out.device != data.device:
        raise ValueError(f"grad_out device {grad_out.device} does not match bank device {data.device}")
    if grad_out.dtype not in _SUPPORTED_ACTIVATION_DTYPES:
        raise ValueError(f"unsupported grad_out dtype {grad_out.dtype} for frozen grouped GEMM")
    total_tokens, grad_out_features = grad_out.shape
    if grad_out_features != out_features:
        raise ValueError(f"grad_out.shape[1] ({grad_out_features}) does not match bank out_features ({out_features})")

    tile_expert, tile_start, tile_end = _validate_tiles(tiles, grad_out.device)
    dx = torch.zeros((total_tokens, in_features), device=grad_out.device, dtype=grad_out.dtype)
    if total_tokens == 0 or in_features == 0 or out_features == 0 or num_experts == 0:
        return dx
    if grad_out.stride(-1) != 1:
        grad_out = grad_out.contiguous()
    is_nvfp4 = quant_format == "nvfp4"
    g_ptr = global_scale.float().contiguous() if is_nvfp4 else data
    input_precision = "ieee" if grad_out.dtype == torch.float32 else "tf32"
    grid = (tile_expert.shape[0], triton.cdiv(in_features, FROZEN_GEMM_BLOCK_K))
    _frozen_grouped_bwd_dx_kernel[grid](
        grad_out,
        data.contiguous(),
        scales.contiguous(),
        g_ptr,
        dx,
        tile_expert,
        tile_start,
        tile_end,
        out_features,
        num_experts,
        total_tokens,
        grad_out.stride(0),
        dx.stride(0),
        K=in_features,
        IS_NVFP4=is_nvfp4,
        INPUT_PRECISION=input_precision,
        BLOCK_M=FROZEN_GEMM_BLOCK_M,
        BLOCK_N=FROZEN_GEMM_BLOCK_N,
        BLOCK_K=FROZEN_GEMM_BLOCK_K,
    )
    return dx

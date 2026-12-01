# SPDX-License-Identifier: FSL-1.1-ALv2
"""TurboQuant KV-cache fake-quantization (STE) and exact codec oracle for Inkling-2-Mini.

Implements normalized 128-wide Randomized Hadamard Transform (RHT: persisted per-layer
Rademacher +/-1 sign diagonal + 7-stage Walsh-Hadamard transform) + exact N(0, 1)
Lloyd-Max scalar centroids in stored-FP16 per-row RMS units:
  - Supports integer bitwidths (2, 3, 4), half-bitwidths (2.5, 3.5 matching commit 0eccc5b:
    first 64 rotated coords get ceil(b) bits, second 64 get floor(b) bits), and 0 (BF16 bypass).
  - Supports asymmetric (k_bits, v_bits) (e.g., K4/V3 = 7.25 KiB/tok, K4/V2 & K3/V3 = 6.25 KiB/tok
    across Inkling-2-Mini's 8 global visits with 1 FP16 scale per K/V head).
  - Supports optional document-position prefix keep (`conv_positions_i32 < prefix_keep`).
  - Supports optional exact linear-in-q 1-bit QJL inner-product residual oracle on K:
        k_eff = k0 + sqrt(pi / 2) / m * fp16(||k - k0||_2) * (sign((k - k0) S^T) S)
    which reproduces q^T k0 + sqrt(pi/2)/m * ||r||_2 * (Sq)^T sign(Sr) with zero FA2 kernel edits.
  - Uses a custom identity-backward autograd op (`_TurboQuantIdentityBwdFn`) so forward returns
    the exact decoded BF16/FP32 tensor (avoiding `x + (q - x).detach()` 1-ULP BF16 rounding drift)
    while backward passes gradients straight through (`dx = dy`) to upstream conv / clip / norm.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

HEAD_DIM = 128
VALID_KV_BITS = (0.0, 2.0, 2.5, 3.0, 3.5, 4.0)


def solve_gaussian_lloyd_max(bits: int, *, max_iters: int = 400, tol: float = 1e-13) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Exact 1D Lloyd-Max quantizer for Z ~ N(0, 1) using analytical truncated-normal moments."""
    b = int(bits)
    if b < 1 or b > 5:
        raise ValueError(f"bits must be in 1..5, got {bits}")
    k = 1 << b
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)

    def _phi(x: float) -> float:
        return inv_sqrt2pi * math.exp(-0.5 * x * x)

    def _cdf(x: float) -> float:
        return 0.5 * (1.0 + math.erf(x * inv_sqrt2))

    # Symmetric initial centroids spanning [-2.5, +2.5].
    centers = [-2.5 + 5.0 * (i + 0.5) / k for i in range(k)]
    for _ in range(max_iters):
        bounds = [0.5 * (centers[i] + centers[i + 1]) for i in range(k - 1)]
        new_centers: list[float] = []
        for i in range(k):
            lo = -math.inf if i == 0 else bounds[i - 1]
            hi = math.inf if i == k - 1 else bounds[i]
            p_lo = 0.0 if math.isinf(lo) else _cdf(lo)
            p_hi = 1.0 if math.isinf(hi) else _cdf(hi)
            f_lo = 0.0 if math.isinf(lo) else _phi(lo)
            f_hi = 0.0 if math.isinf(hi) else _phi(hi)
            mass = max(p_hi - p_lo, 1e-30)
            new_centers.append((f_lo - f_hi) / mass)
        # Enforce exact odd symmetry.
        for i in range(k // 2):
            v = 0.5 * (new_centers[k - 1 - i] - new_centers[i])
            new_centers[i] = -v
            new_centers[k - 1 - i] = v
        delta = max(abs(a - b_) for a, b_ in zip(centers, new_centers))
        centers = new_centers
        if delta < tol:
            break
    bounds = [0.5 * (centers[i] + centers[i + 1]) for i in range(k - 1)]
    return tuple(centers), tuple(bounds)


_LLOYD_MAX_CACHE: dict[int, tuple[tuple[float, ...], tuple[float, ...]]] = {
    b: solve_gaussian_lloyd_max(b) for b in (1, 2, 3, 4)
}


def get_lloyd_max(bits: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    b = int(bits)
    if b not in _LLOYD_MAX_CACHE:
        _LLOYD_MAX_CACHE[b] = solve_gaussian_lloyd_max(b)
    return _LLOYD_MAX_CACHE[b]


def make_rht_signs(
    num_layers: int,
    head_dim: int = HEAD_DIM,
    *,
    seed: int = 20261201,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Deterministic persisted Rademacher +/-1 sign vectors [num_layers, head_dim] float32."""
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    bits = torch.randint(0, 2, (int(num_layers), int(head_dim)), generator=g, dtype=torch.int64)
    signs = torch.where(bits == 0, 1.0, -1.0).to(dtype=torch.float32)
    return signs.to(device=device).contiguous()


def make_qjl_matrix(
    m: int = HEAD_DIM,
    head_dim: int = HEAD_DIM,
    *,
    seed: int = 20261202,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Deterministic persisted unit-variance Gaussian sketch S [m, head_dim] float32."""
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    s = torch.randn((int(m), int(head_dim)), generator=g, dtype=torch.float32)
    return s.to(device=device).contiguous()


@dataclass(frozen=True)
class TurboQuantKVConfig:
    """Configuration for student-only TurboQuant KV fake-quantization during eval/QAH."""

    k_bits: float = 4.0
    v_bits: float = 3.0
    all_visits: bool = False  # False = 8 global visits only (recommended); True = all 48 visits (0eccc5b repro)
    prefix_keep: int = 0  # Keep first `prefix_keep` valid document positions (conv_positions_i32 < prefix_keep) in BF16
    k_qjl_m: int = 0  # 0 = pure TurboQuant-MSE; >0 (e.g. 128) = exact linear-in-q 1-bit QJL residual oracle on K
    sign_seed: int = 20261201
    qjl_seed: int = 20261202

    def __post_init__(self) -> None:
        kb = float(self.k_bits)
        vb = float(self.v_bits)
        if kb not in VALID_KV_BITS:
            raise ValueError(f"k_bits must be one of {VALID_KV_BITS}, got {kb}")
        if vb not in VALID_KV_BITS:
            raise ValueError(f"v_bits must be one of {VALID_KV_BITS}, got {vb}")
        if int(self.prefix_keep) < 0:
            raise ValueError(f"prefix_keep must be >= 0, got {self.prefix_keep}")
        if int(self.k_qjl_m) < 0:
            raise ValueError(f"k_qjl_m must be >= 0, got {self.k_qjl_m}")

    @property
    def enabled(self) -> bool:
        return (self.k_bits > 0.0) or (self.v_bits > 0.0)

    def tag(self) -> str:
        scope = "all48" if self.all_visits else "glob8"
        qjl = f"_qjl{self.k_qjl_m}" if self.k_qjl_m > 0 else ""
        pk = f"_pk{self.prefix_keep}" if self.prefix_keep > 0 else ""
        return f"{scope}_K{self.k_bits:g}_V{self.v_bits:g}{qjl}{pk}"


def _fwht_128_torch(x: torch.Tensor) -> torch.Tensor:
    """Normalized 7-stage Walsh-Hadamard transform over the last dim (width=128) in FP32."""
    orig_shape = x.shape
    y = x.float().reshape(-1, HEAD_DIM)
    stride = 1
    for _ in range(7):
        y = y.reshape(-1, HEAD_DIM // (2 * stride), 2, stride)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2).reshape(-1, HEAD_DIM)
        stride <<= 1
    return (y * (HEAD_DIM ** -0.5)).reshape(orig_shape)


def _quant_dequant_1d_torch(unit: torch.Tensor, bits: int) -> torch.Tensor:
    centers, bounds = get_lloyd_max(bits)
    b_t = torch.tensor(bounds, dtype=torch.float32, device=unit.device)
    c_t = torch.tensor(centers, dtype=torch.float32, device=unit.device)
    # Use right=True (strict `<` on bounds) to match Triton's `u < 0.0` / `au < bound` bit-for-bit on ties (incl. 0.0).
    idx = torch.bucketize(unit.contiguous(), b_t, right=True)
    return c_t[idx]


def turboquant_mse_ref(
    x: torch.Tensor,
    signs: torch.Tensor,
    bits: float,
    *,
    conv_positions_i32: torch.Tensor | None = None,
    prefix_keep: int = 0,
    qjl_s: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact pure-PyTorch reference oracle for TurboQuant-MSE (+ optional linear-in-q QJL).

    Args:
        x: `[T, nkv, 128]` tensor (BF16 or FP32).
        signs: `[128]` float32 (+/-1) fixed per-layer Rademacher diagonal.
        bits: `0`, `2`, `2.5`, `3`, `3.5`, or `4`.
        conv_positions_i32: Optional `[T]` int32 document-local positions for `prefix_keep`.
        prefix_keep: Number of valid leading document tokens kept unquantized.
        qjl_s: Optional `[m, 128]` float32 Gaussian sketch for exact QJL inner-product residual.
    """
    b = float(bits)
    if b == 0.0:
        return x
    assert x.ndim == 3 and x.shape[-1] == HEAD_DIM, f"Expected [T, nkv, 128], got {tuple(x.shape)}"
    xf = x.float()
    # Per-row RMS stored in FP16 (matches exact packed KV cache format).
    rms = torch.sqrt((xf * xf).mean(dim=-1, keepdim=True))
    scale = rms.to(torch.float16).float()
    inv_scale = torch.where(scale > 0.0, 1.0 / scale, torch.zeros_like(scale))

    sgn = signs.to(device=xf.device, dtype=torch.float32).view(1, 1, HEAD_DIM)
    rot = _fwht_128_torch(xf * sgn)
    unit = rot * inv_scale

    if b in (2.0, 3.0, 4.0):
        q_unit = _quant_dequant_1d_torch(unit, int(b))
    elif b in (2.5, 3.5):
        lo_b = int(math.floor(b))
        hi_b = lo_b + 1
        q_hi = _quant_dequant_1d_torch(unit[..., : HEAD_DIM // 2], hi_b)
        q_lo = _quant_dequant_1d_torch(unit[..., HEAD_DIM // 2 :], lo_b)
        q_unit = torch.cat((q_hi, q_lo), dim=-1)
    else:
        raise ValueError(f"Unsupported bits={bits}")

    # Inverse RHT back to original coordinates: x0 = diag(signs) @ WHT(q_unit * scale).
    x0 = _fwht_128_torch(q_unit * scale) * sgn

    if qjl_s is not None:
        s_mat = qjl_s.to(device=xf.device, dtype=torch.float32)  # [m, 128]
        m = int(s_mat.shape[0])
        r = xf - x0  # [T, nkv, 128]
        r_norm = torch.linalg.vector_norm(r, dim=-1, keepdim=True).to(torch.float16).float()
        proj = torch.matmul(r, s_mat.T)  # [T, nkv, m]
        b_sign = torch.where(proj >= 0.0, 1.0, -1.0)
        corr = (math.sqrt(math.pi / 2.0) / float(m)) * r_norm * torch.matmul(b_sign, s_mat)
        x0 = x0 + corr

    out = x0.to(x.dtype)
    if prefix_keep > 0 and conv_positions_i32 is not None:
        keep = (conv_positions_i32.to(device=x.device) < int(prefix_keep)).view(-1, 1, 1)
        out = torch.where(keep, x, out)
    return out


if _HAS_TRITON:

    @triton.jit
    def _wht_128_triton(x, ROWS: tl.constexpr):
        """Exact normalized 7-stage Walsh-Hadamard transform over axis 1 (width=128) in FP32.

        Pure reshape/permute/split/join butterflies (zero tl.gather, works on SM80/90/120 & INTERPRET).
        """
        # Stage 0: stride = 1 -> [ROWS, 64, 2]
        y = tl.reshape(x, (ROWS, 64, 2))
        a, b = tl.split(y)
        y = tl.reshape(tl.join(a + b, a - b), (ROWS, 128))
        # Stage 1: stride = 2 -> [ROWS, 32, 2, 2] -> permute(0, 1, 3, 2)
        y = tl.reshape(y, (ROWS, 32, 2, 2))
        a, b = tl.split(tl.permute(y, (0, 1, 3, 2)))
        y = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 1, 3, 2)), (ROWS, 128))
        # Stage 2: stride = 4 -> [ROWS, 16, 2, 4]
        y = tl.reshape(y, (ROWS, 16, 2, 4))
        a, b = tl.split(tl.permute(y, (0, 1, 3, 2)))
        y = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 1, 3, 2)), (ROWS, 128))
        # Stage 3: stride = 8 -> [ROWS, 8, 2, 8]
        y = tl.reshape(y, (ROWS, 8, 2, 8))
        a, b = tl.split(tl.permute(y, (0, 1, 3, 2)))
        y = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 1, 3, 2)), (ROWS, 128))
        # Stage 4: stride = 16 -> [ROWS, 4, 2, 16]
        y = tl.reshape(y, (ROWS, 4, 2, 16))
        a, b = tl.split(tl.permute(y, (0, 1, 3, 2)))
        y = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 1, 3, 2)), (ROWS, 128))
        # Stage 5: stride = 32 -> [ROWS, 2, 2, 32]
        y = tl.reshape(y, (ROWS, 2, 2, 32))
        a, b = tl.split(tl.permute(y, (0, 1, 3, 2)))
        y = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 1, 3, 2)), (ROWS, 128))
        # Stage 6: stride = 64 -> [ROWS, 2, 64] -> permute(0, 2, 1)
        y = tl.reshape(y, (ROWS, 2, 64))
        a, b = tl.split(tl.permute(y, (0, 2, 1)))
        y = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (ROWS, 128))
        return y * 0.08838834764831845  # 1 / sqrt(128)

    @triton.jit
    def _quant_dequant_lloyd_2(u):
        # Exact N(0, 1) 2-bit Lloyd-Max from solve_gaussian_lloyd_max(2).
        au = tl.abs(u)
        q = tl.where(au < 0.9815988216, 0.4527800346, 1.5104176085)
        return tl.where(u < 0.0, -q, q)

    @triton.jit
    def _quant_dequant_lloyd_3(u):
        # Exact N(0, 1) 3-bit Lloyd-Max from solve_gaussian_lloyd_max(3).
        au = tl.abs(u)
        q = tl.where(
            au < 1.0499572799,
            tl.where(au < 0.5005497301, 0.2450941789, 0.7560052812),
            tl.where(au < 1.7479274915, 1.3439092785, 2.1519457045),
        )
        return tl.where(u < 0.0, -q, q)

    @triton.jit
    def _quant_dequant_lloyd_4(u):
        # Exact N(0, 1) 4-bit Lloyd-Max from solve_gaussian_lloyd_max(4).
        au = tl.abs(u)
        q_lo = tl.where(
            au < 0.5224037579,
            tl.where(au < 0.2582216901, 0.1283950428, 0.3880483373),
            tl.where(au < 0.7995498564, 0.6567591785, 0.9423405343),
        )
        q_hi = tl.where(
            au < 1.8435319007,
            tl.where(au < 1.4371388844, 1.2562312873, 1.6180464814),
            tl.where(au < 2.4008034869, 2.0690173201, 2.7325896538),
        )
        q = tl.where(au < 1.0992859108, q_lo, q_hi)
        return tl.where(u < 0.0, -q, q)

    @triton.jit
    def _turboquant_kv_mse_kernel(
        X_ptr,
        Signs_ptr,
        Pos_ptr,
        Out_ptr,
        N_rows,
        NKV: tl.constexpr,
        BITS_X2: tl.constexpr,  # 4=2b, 5=2.5b, 6=3b, 7=3.5b, 8=4b
        PREFIX_KEEP: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
    ):
        """Fused per-row RHT-128 + FP16-RMS + Lloyd-Max + Inv-RHT-128 fake-quant kernel."""
        pid = tl.program_id(0)
        r_offs = pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        r_valid = r_offs < N_rows
        c_offs = tl.arange(0, 128)
        ptrs = r_offs[:, None].to(tl.int64) * 128 + c_offs[None, :]
        x_raw = tl.load(X_ptr + ptrs, mask=r_valid[:, None], other=0.0)
        xf = x_raw.to(tl.float32)

        signs = tl.load(Signs_ptr + c_offs).to(tl.float32)[None, :]
        rms = tl.sqrt(tl.sum(xf * xf, axis=1) * (1.0 / 128.0))
        scale = rms.to(tl.float16).to(tl.float32)
        safe_scale = tl.where(scale > 0.0, scale, 1.0)
        inv_scale = tl.where(scale > 0.0, 1.0 / safe_scale, 0.0)

        rot = _wht_128_triton(xf * signs, BLOCK_ROWS)
        u = rot * inv_scale[:, None]

        if BITS_X2 == 4:
            q_u = _quant_dequant_lloyd_2(u)
        elif BITS_X2 == 6:
            q_u = _quant_dequant_lloyd_3(u)
        elif BITS_X2 == 8:
            q_u = _quant_dequant_lloyd_4(u)
        elif BITS_X2 == 5:
            q_hi = _quant_dequant_lloyd_3(u)
            q_lo = _quant_dequant_lloyd_2(u)
            q_u = tl.where(c_offs[None, :] < 64, q_hi, q_lo)
        elif BITS_X2 == 7:
            q_hi = _quant_dequant_lloyd_4(u)
            q_lo = _quant_dequant_lloyd_3(u)
            q_u = tl.where(c_offs[None, :] < 64, q_hi, q_lo)
        else:
            q_u = u

        x0 = _wht_128_triton(q_u * scale[:, None], BLOCK_ROWS) * signs
        out = x0.to(Out_ptr.dtype.element_ty)

        if PREFIX_KEEP > 0:
            tok_idx = r_offs // NKV
            pos = tl.load(Pos_ptr + tok_idx, mask=r_valid, other=PREFIX_KEEP)
            keep = pos < PREFIX_KEEP
            out = tl.where(keep[:, None], x_raw, out)

        tl.store(Out_ptr + ptrs, out, mask=r_valid[:, None])


def turboquant_mse_forward(
    x: torch.Tensor,
    signs: torch.Tensor,
    bits: float,
    *,
    conv_positions_i32: torch.Tensor | None = None,
    prefix_keep: int = 0,
    qjl_s: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fast fused Triton forward for TurboQuant-MSE (+ optional exact QJL residual)."""
    b = float(bits)
    if b == 0.0:
        return x
    assert x.ndim == 3 and x.shape[-1] == HEAD_DIM, f"Expected [T, nkv, 128], got {tuple(x.shape)}"
    t, nkv, _ = x.shape
    if t == 0:
        return x

    use_triton = (
        _HAS_TRITON
        and x.is_cuda
        and qjl_s is None
    )
    if not use_triton:
        return turboquant_mse_ref(
            x,
            signs,
            b,
            conv_positions_i32=conv_positions_i32,
            prefix_keep=prefix_keep,
            qjl_s=qjl_s,
        )

    xc = x.contiguous()
    sgn = signs.to(device=xc.device, dtype=torch.float32).contiguous()
    out = torch.empty_like(xc)
    n_rows = t * nkv
    block_rows = 8
    bits_x2 = int(round(b * 2.0))
    pos_arg = conv_positions_i32.contiguous() if (prefix_keep > 0 and conv_positions_i32 is not None) else sgn
    _turboquant_kv_mse_kernel[(triton.cdiv(n_rows, block_rows),)](
        xc,
        sgn,
        pos_arg,
        out,
        n_rows,
        NKV=nkv,
        BITS_X2=bits_x2,
        PREFIX_KEEP=int(prefix_keep) if conv_positions_i32 is not None else 0,
        BLOCK_ROWS=block_rows,
        num_warps=4,
    )
    return out


class _TurboQuantIdentityBwdFn(torch.autograd.Function):
    """Exact original-coordinate STE: forward returns decoded tensor, backward is exact identity."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        signs: torch.Tensor,
        bits: float,
        conv_positions_i32: torch.Tensor | None,
        prefix_keep: int,
        qjl_s: torch.Tensor | None,
    ) -> torch.Tensor:
        with torch.no_grad():
            return turboquant_mse_forward(
                x,
                signs,
                bits,
                conv_positions_i32=conv_positions_i32,
                prefix_keep=prefix_keep,
                qjl_s=qjl_s,
            )

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        return dout, None, None, None, None, None


def turboquant_kv_ste(
    x: torch.Tensor,
    signs: torch.Tensor,
    bits: float,
    *,
    conv_positions_i32: torch.Tensor | None = None,
    prefix_keep: int = 0,
    qjl_s: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply TurboQuant KV fake-quant with exact identity-backward STE."""
    if float(bits) == 0.0:
        return x
    if not x.requires_grad:
        with torch.no_grad():
            return turboquant_mse_forward(
                x,
                signs,
                bits,
                conv_positions_i32=conv_positions_i32,
                prefix_keep=prefix_keep,
                qjl_s=qjl_s,
            )
    return _TurboQuantIdentityBwdFn.apply(
        x,
        signs,
        float(bits),
        conv_positions_i32,
        int(prefix_keep),
        qjl_s,
    )

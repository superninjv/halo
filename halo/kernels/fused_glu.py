"""Fused GLU combines for MoE expert compute: one row-strided Triton kernel pair serves SiLU, tanh-GELU and the clamped
SwiGLU family. :meth:`GluCombine.packed` reads a fused ``[gate | up]`` projection in place and returns its gradient as
one buffer, so the expert path copies on neither side of the activation."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh

from halo.env import env_flag

logger = logging.getLogger(__name__)

# ``HALO_FUSED_GLU=0`` runs every combine eagerly on CUDA too, for a GPU where a GLU kernel fails to build.
_FUSED_GLU_ENABLED = env_flag("HALO_FUSED_GLU", True)
_FP32_FINFO = torch.finfo(torch.float32)
_SOFTCAPPED_FUSED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

_SILU = 0
_GELU_TANH = 1
_CLAMPED_SILU = 2  # alpha-scaled SiLU with the clamps of the GptOss/DeepSeek-V4/Step-3.7 family
_SOFTCAPPED_SILU = 3  # Inkling 2: tanh-softcapped gate (raw sigmoid) and tanh-softcapped up in fp32

# torch's tanh-GELU, 0.5*x*(1 + tanh(sqrt(2/pi)*(x + k*x^3))); ``tl.constexpr`` because a ``@triton.jit``
# body reads only constexpr module globals.
_GELU_SQRT_2_OVER_PI = tl.constexpr(0.7978845608028654)
_GELU_TANH_COEFF = tl.constexpr(0.044715)

# Both saturating tails, both signs, zero and near-zero; it separates every registered ``ACT2FN`` activation.
_ACTIVATION_PROBE_INPUT = (-64.0, -8.0, -1.0, -0.5, -1e-3, 0.0, 1e-3, 0.5, 1.0, 8.0, 64.0)


def _computes_exactly(act_fn: object, reference_fn: Callable[[torch.Tensor], torch.Tensor], name: str) -> bool:
    """Bit for bit over the probe vector; behavioural, as ``ACT2FN["silu"]`` is neither ``nn.SiLU`` nor ``F.silu``.
    Callers latch the result at construction, so an activation whose parameters train away keeps the kernel."""
    if not callable(act_fn):
        return False
    try:
        probe = torch.tensor(_ACTIVATION_PROBE_INPUT, dtype=torch.float32, device="cpu")
        expected = reference_fn(probe)
        with torch.no_grad():
            out = act_fn(probe)
        return (
            isinstance(out, torch.Tensor)
            and out.shape == expected.shape
            and out.dtype == expected.dtype
            and torch.equal(out, expected)
        )
    except Exception:
        logger.warning(f"Activation {act_fn!r} could not be probed against {name}; treating it as non-{name}.")
        return False


def is_silu_activation(act_fn: object) -> bool:
    return _computes_exactly(act_fn, torch.nn.functional.silu, "F.silu")


def is_gelu_tanh_activation(act_fn: object) -> bool:
    """Exact (erf) GELU is a different function from the tanh-GELU the kernel hardcodes."""
    return _computes_exactly(act_fn, lambda x: torch.nn.functional.gelu(x, approximate="tanh"), "tanh-GELU")


def silu_mul_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.silu(gate) * up


def gelu_tanh_mul_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.gelu(gate, approximate="tanh") * up


def gptoss_glu_eager(gate: torch.Tensor, up: torch.Tensor, alpha: float, limit: float) -> torch.Tensor:
    gate = gate.clamp(max=limit)
    up = up.clamp(min=-limit, max=limit)
    return (up + 1) * (gate * torch.sigmoid(gate * alpha))


def clamped_silu_mul_eager(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    """DeepSeek-V4 and GLM-5 Next."""
    return torch.nn.functional.silu(gate.clamp(max=limit)) * up.clamp(min=-limit, max=limit)


def silu_then_clamp_mul_eager(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    """Step-3.7. Saturates at ``limit`` rather than ``silu(limit)``, and its gate gradient vanishes elsewhere."""
    return torch.nn.functional.silu(gate).clamp(max=limit) * up.clamp(min=-limit, max=limit)


def _validate_softcap(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"softcapped_silu requires finite positive softcaps, got {name}={value!r}")
    cap = float(value)
    if not math.isfinite(cap) or cap <= 0.0:
        raise ValueError(f"softcapped_silu requires finite positive softcaps, got {name}={value}")
    if cap > _FP32_FINFO.max or cap < _FP32_FINFO.tiny:
        raise ValueError(
            f"softcapped_silu requires finite positive softcaps representable in float32, got {name}={value}"
        )
    return cap


def softcapped_silu_mul_eager(
    gate: torch.Tensor, up: torch.Tensor, gate_softcap: float, up_softcap: float
) -> torch.Tensor:
    """Inkling 2: sigmoid reads raw gate; linear gate and up factors are tanh-softcapped in fp32 (matching upstream)."""
    input_dtype = gate.dtype
    g = gate.float()
    u = up.float()
    gate_cap = torch.tanh(g / gate_softcap) * gate_softcap
    up_cap = torch.tanh(u / up_softcap) * up_softcap
    return (gate_cap * torch.sigmoid(g) * up_cap).to(input_dtype)


def _glu_launch(n_rows: int, width: int) -> tuple[tuple[int, int], dict]:
    """Keyed on the width alone, so the EP layer's small-token warmup compiles the binary a full dispatch runs. Tuned
    on the Gemma 4 and Qwen/GLM expert widths."""
    block_m, rows = (1024, 4) if width <= 1024 else (512, 8)
    return (triton.cdiv(n_rows, rows), triton.cdiv(width, block_m)), {"BLOCK_M": block_m, "ROWS": rows}


@triton.jit
def _gelu_tanh_terms(gate):
    """tanh-GELU of ``gate``, and the tanh its derivative reuses."""
    tanh_inner = tanh(_GELU_SQRT_2_OVER_PI * (gate + _GELU_TANH_COEFF * gate * gate * gate))
    return 0.5 * gate * (1.0 + tanh_inner), tanh_inner


@triton.jit
def _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED: tl.constexpr, UP_PLUS_ONE: tl.constexpr):
    up_g = tl.minimum(tl.maximum(up, -limit), limit)
    if UP_PLUS_ONE:
        up_g = up_g + 1.0
    gate_a = gate if CLAMP_ACTIVATED else tl.minimum(gate, limit)
    s = tl.sigmoid(gate_a * alpha)
    glu = gate_a * s
    activated = tl.minimum(glu, limit) if CLAMP_ACTIVATED else glu
    return activated, up_g, gate_a, s, glu


@triton.jit
def _softcapped_glu_terms(gate, up, gate_softcap, up_softcap):
    t_gate = tanh(gate / gate_softcap)
    t_up = tanh(up / up_softcap)
    s = tl.sigmoid(gate)
    gate_cap = t_gate * gate_softcap
    up_cap = t_up * up_softcap
    return t_gate, t_up, s, gate_cap, up_cap


# ``n_rows`` changes every step; specialized, each class of it (1, a multiple of 16, neither) would compile
# its own binary, an unseen one between an EP dispatch and its combine.
@triton.jit(do_not_specialize=["n_rows"])
def _glu_fwd_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    alpha,
    limit,
    gate_softcap,
    up_softcap,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    # int64, as rows * stride can exceed 2**31.
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = tl.where(row < n_rows, col_mask, False)
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0.0).to(tl.float32)
        if ACTIVATION == 0:
            out = gate * tl.sigmoid(gate) * up
        elif ACTIVATION == 1:
            activated, _ = _gelu_tanh_terms(gate)
            out = activated * up
        elif ACTIVATION == 2:
            activated, up_g, _, _, _ = _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE)
            out = activated * up_g
        else:
            _, _, s, gate_cap, up_cap = _softcapped_glu_terms(gate, up, gate_softcap, up_softcap)
            out = (gate_cap * s) * up_cap
        tl.store(out_ptr + row * width + cols, out, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _glu_bwd_kernel(
    gate_ptr,
    up_ptr,
    dout_ptr,
    dgate_ptr,
    dup_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    stride_dgate,
    stride_dup,
    alpha,
    limit,
    gate_softcap,
    up_softcap,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = tl.where(row < n_rows, col_mask, False)
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0.0).to(tl.float32)
        dout = tl.load(dout_ptr + row * width + cols, mask=mask).to(tl.float32)
        if ACTIVATION == 0:
            sigmoid = tl.sigmoid(gate)
            activated = gate * sigmoid
            dgate = dout * up * (sigmoid * (1.0 + gate * (1.0 - sigmoid)))
            dup = dout * activated
        elif ACTIVATION == 1:
            activated, tanh_inner = _gelu_tanh_terms(gate)
            inner_grad = _GELU_SQRT_2_OVER_PI * (1.0 + 3.0 * _GELU_TANH_COEFF * (gate * gate))
            activation_grad = 0.5 * (1.0 + tanh_inner) + 0.5 * gate * (1.0 - tanh_inner * tanh_inner) * inner_grad
            dgate = dout * up * activation_grad
            dup = dout * activated
        elif ACTIVATION == 2:
            activated, up_g, gate_a, s, glu = _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE)
            dglu = s + gate_a * alpha * s * (1.0 - s)
            # As in torch, the bound itself is inside the clamp's pass-through interval.
            up_in = tl.where((up >= -limit) & (up <= limit), 1.0, 0.0)
            gate_in = tl.where(glu <= limit, 1.0, 0.0) if CLAMP_ACTIVATED else tl.where(gate <= limit, 1.0, 0.0)
            dgate = dout * up_g * dglu * gate_in
            dup = dout * activated * up_in
        else:
            t_gate, t_up, s, gate_cap, up_cap = _softcapped_glu_terms(gate, up, gate_softcap, up_softcap)
            dgate = dout * up_cap * ((1.0 - t_gate * t_gate) * s + gate_cap * s * (1.0 - s))
            dup = dout * (gate_cap * s) * (1.0 - t_up * t_up)
        tl.store(dgate_ptr + row * stride_dgate + cols, dgate, mask=mask)
        tl.store(dup_ptr + row * stride_dup + cols, dup, mask=mask)


def _as_rows(t: torch.Tensor) -> torch.Tensor:
    if t.ndim < 1:
        raise ValueError(f"GLU input must have at least 1 dimension, got shape {tuple(t.shape)}")
    width = t.shape[-1]
    n_rows = math.prod(t.shape[:-1])
    if t.numel() > 0 and t.stride(-1) != 1:
        t = t.contiguous()
    return t.reshape(n_rows, width)


def _validate_packed_gate_up(gate_up: torch.Tensor) -> int:
    if gate_up.ndim < 1:
        raise ValueError(f"Packed GLU input must have at least 1 dimension, got shape {tuple(gate_up.shape)}")
    if gate_up.shape[-1] % 2 != 0:
        raise ValueError(f"Packed GLU input must have an even last dimension, got shape {tuple(gate_up.shape)}")
    return gate_up.shape[-1] // 2


def _kernel_args(combine: GluCombine) -> dict:
    return {
        "alpha": combine.alpha,
        "limit": combine.limit,
        "gate_softcap": combine.gate_softcap,
        "up_softcap": combine.up_softcap,
        "ACTIVATION": combine.activation,
        "CLAMP_ACTIVATED": combine.clamp_activated,
        "UP_PLUS_ONE": combine.up_plus_one,
    }


def _glu_forward(gate: torch.Tensor, up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
    n_rows, width = gate.shape
    out = torch.empty((n_rows, width), device=gate.device, dtype=gate.dtype)
    if n_rows == 0 or width == 0:
        return out
    grid, tile = _glu_launch(n_rows, width)
    _glu_fwd_kernel[grid](gate, up, out, n_rows, width, gate.stride(0), up.stride(0), **_kernel_args(combine), **tile)
    return out


def _glu_backward(
    gate: torch.Tensor,
    up: torch.Tensor,
    grad_out: torch.Tensor,
    dgate: torch.Tensor,
    dup: torch.Tensor,
    combine: GluCombine,
) -> None:
    n_rows, width = gate.shape
    if n_rows == 0 or width == 0:
        return
    grid, tile = _glu_launch(n_rows, width)
    _glu_bwd_kernel[grid](
        gate,
        up,
        grad_out.contiguous().view(n_rows, width),
        dgate,
        dup,
        n_rows,
        width,
        gate.stride(0),
        up.stride(0),
        dgate.stride(0),
        dup.stride(0),
        **_kernel_args(combine),
        **tile,
    )


class _FusedGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
        if gate.ndim < 1 or up.ndim < 1:
            raise ValueError(
                f"GLU inputs must have at least 1 dimension, got gate={tuple(gate.shape)}, up={tuple(up.shape)}"
            )
        if gate.shape != up.shape:
            raise ValueError(f"_FusedGLU requires equal shapes, got gate={tuple(gate.shape)}, up={tuple(up.shape)}")
        if gate.device != up.device:
            raise ValueError(f"GLU inputs must share one device, got gate={gate.device}, up={up.device}")
        if gate.dtype != up.dtype:
            raise ValueError(f"_FusedGLU requires equal dtypes, got gate={gate.dtype}, up={up.dtype}")
        ctx.set_materialize_grads(False)
        shape = gate.shape
        gate2d, up2d = _as_rows(gate), _as_rows(up)
        ctx.save_for_backward(gate2d, up2d)
        ctx.combine, ctx.shape = combine, shape
        return _glu_forward(gate2d, up2d, combine).view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor | None):
        if grad_out is None:
            return None, None, None
        gate, up = ctx.saved_tensors
        dgate, dup = (
            torch.empty_like(gate, memory_format=torch.contiguous_format),
            torch.empty_like(up, memory_format=torch.contiguous_format),
        )
        _glu_backward(gate, up, grad_out, dgate, dup, ctx.combine)
        return dgate.view(ctx.shape), dup.view(ctx.shape), None


class _FusedPackedGLU(torch.autograd.Function):
    """Over a ``[..., 2M]`` ``[gate | up]`` output, read in place with the gradient written as one buffer, so no
    ``.contiguous()`` copies of the halves and no ``cat`` behind ``chunk``."""

    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
        width = _validate_packed_gate_up(gate_up)
        ctx.set_materialize_grads(False)
        shape = gate_up.shape
        rows2d = _as_rows(gate_up)
        ctx.save_for_backward(rows2d)
        ctx.combine, ctx.shape = combine, shape
        out = _glu_forward(rows2d[:, :width], rows2d[:, width:], combine)
        return out.view(*shape[:-1], width)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor | None):
        if grad_out is None:
            return None, None
        (rows2d,) = ctx.saved_tensors
        width = rows2d.shape[-1] // 2
        grad = torch.empty(rows2d.shape, device=rows2d.device, dtype=rows2d.dtype)
        _glu_backward(rows2d[:, :width], rows2d[:, width:], grad_out, grad[:, :width], grad[:, width:], ctx.combine)
        return grad.view(ctx.shape), None


def fused_glu_enabled() -> bool:
    return _FUSED_GLU_ENABLED


@dataclass(frozen=True)
class GluCombine:
    """``alpha``, ``limit``, ``gate_softcap`` and ``up_softcap`` are runtime kernel arguments and the rest
    ``tl.constexpr``, so every layer with one combine shares one compilation."""

    activation: int
    alpha: float = 1.0
    limit: float = 0.0
    clamp_activated: bool = False
    up_plus_one: bool = False
    gate_softcap: float = 0.0
    up_softcap: float = 0.0

    @classmethod
    def silu(cls) -> GluCombine:
        return cls(_SILU)

    @classmethod
    def gelu_tanh(cls) -> GluCombine:
        return cls(_GELU_TANH)

    @classmethod
    def clamped_silu(cls, limit: float, *, clamp_activated: bool = False) -> GluCombine:
        """The gate clamped before SiLU (DeepSeek-V4, GLM-5 Next) or, with ``clamp_activated``, after (Step-3.7)."""
        return cls(_CLAMPED_SILU, limit=float(limit), clamp_activated=clamp_activated)

    @classmethod
    def gptoss(cls, alpha: float, limit: float) -> GluCombine:
        return cls(_CLAMPED_SILU, alpha=float(alpha), limit=float(limit), up_plus_one=True)

    @classmethod
    def softcapped_silu(cls, gate_softcap: float, up_softcap: float) -> GluCombine:
        """Inkling 2: ``tanh(g/a)*a * sigmoid(g) * tanh(u/b)*b`` computed in fp32."""
        return cls(
            _SOFTCAPPED_SILU,
            gate_softcap=_validate_softcap(gate_softcap, "gate_softcap"),
            up_softcap=_validate_softcap(up_softcap, "up_softcap"),
        )

    @property
    def name(self) -> str:
        if self.activation == _SILU:
            return "silu"
        if self.activation == _GELU_TANH:
            return "gelu_tanh"
        if self.activation == _SOFTCAPPED_SILU:
            return "softcapped_silu"
        if self.up_plus_one:
            return "gptoss"
        return "silu_then_clamp" if self.clamp_activated else "clamped_silu"

    def _supports_fused_dtype(self, dtype: torch.dtype) -> bool:
        return self.activation != _SOFTCAPPED_SILU or dtype in _SOFTCAPPED_FUSED_DTYPES

    def __call__(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if gate.device != up.device:
            raise ValueError(f"GLU inputs must share one device, got gate={gate.device}, up={up.device}")
        if (
            gate.is_cuda
            and up.is_cuda
            and fused_glu_enabled()
            and gate.ndim >= 1
            and gate.shape == up.shape
            and gate.dtype == up.dtype
            and self._supports_fused_dtype(gate.dtype)
        ):
            return _FusedGLU.apply(gate, up, self)
        return self._eager(gate, up)

    def packed(self, gate_up: torch.Tensor) -> torch.Tensor:
        width = _validate_packed_gate_up(gate_up)
        if gate_up.is_cuda and fused_glu_enabled() and self._supports_fused_dtype(gate_up.dtype):
            return _FusedPackedGLU.apply(gate_up, self)
        return self._eager(gate_up[..., :width], gate_up[..., width:])

    def _eager(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if self.activation == _SILU:
            return silu_mul_eager(gate, up)
        if self.activation == _GELU_TANH:
            return gelu_tanh_mul_eager(gate, up)
        if self.activation == _SOFTCAPPED_SILU:
            return softcapped_silu_mul_eager(gate, up, self.gate_softcap, self.up_softcap)
        if self.up_plus_one:
            return gptoss_glu_eager(gate, up, self.alpha, self.limit)
        if self.clamp_activated:
            return silu_then_clamp_mul_eager(gate, up, self.limit)
        return clamped_silu_mul_eager(gate, up, self.limit)


def _has_module_hooks(module: torch.nn.Module) -> bool:
    return any(
        getattr(module, attr, None)
        for attr in ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks")
    )


def _is_unpatched_upstream_forward(cls: type) -> bool:
    """Verify ``cls.forward`` is the unmodified method defined in ``cls``'s own source module (rejecting class-level
    monkeypatches, wrappers, closures, and foreign functions)."""
    fn = cls.__dict__.get("forward")
    if fn is None or not hasattr(fn, "__code__"):
        return False
    if hasattr(fn, "__wrapped__") or fn.__closure__ is not None:
        return False
    if fn.__module__ != cls.__module__ or fn.__qualname__ != f"{cls.__name__}.forward":
        return False
    import inspect  # noqa: PLC0415
    import os  # noqa: PLC0415

    src_file = inspect.getsourcefile(cls)
    if src_file is None:
        return False
    return os.path.realpath(fn.__code__.co_filename) == os.path.realpath(src_file)


def _computes_binary_exactly(
    act_fn: object,
    reference_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    name: str,
    dtypes: tuple[torch.dtype, ...] = (torch.float32,),
) -> bool:
    if not callable(act_fn):
        return False
    try:
        base = torch.tensor(_ACTIVATION_PROBE_INPUT, dtype=torch.float32, device="cpu")
        base_gate = base.repeat_interleave(base.numel())
        base_up = base.repeat(base.numel())
        for dtype in dtypes:
            gate = base_gate.to(dtype)
            up = base_up.to(dtype)
            expected = reference_fn(gate, up)
            with torch.no_grad():
                out = act_fn(gate, up)
            if not (
                isinstance(out, torch.Tensor)
                and out.shape == expected.shape
                and out.dtype == expected.dtype
                and torch.equal(out, expected)
            ):
                return False
        return True
    except Exception:
        logger.warning(f"Activation {act_fn!r} could not be probed against {name}; treating it as non-{name}.")
        return False


def resolve_softcapped_glu_mul(act_fn: object) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Return :meth:`GluCombine.softcapped_silu` when ``act_fn`` is the verified upstream ``Inkling2SoftcappedSwiGLU``
    or ``Inkling2LoopSoftcappedSwiGLU`` (exact class, unpatched class/instance forward, no hooks, finite positive
    float32-representable caps, and bit-identical fp32/bf16/fp16 probes), else fall back to ``act_fn.forward``."""
    fallback = getattr(act_fn, "forward", act_fn)
    valid_pairs: list[tuple[type, type]] = []
    try:
        from transformers.models.inkling2.modeling_inkling2 import (  # noqa: PLC0415
            Inkling2Softcap,
            Inkling2SoftcappedSwiGLU,
        )

        valid_pairs.append((Inkling2SoftcappedSwiGLU, Inkling2Softcap))
    except ImportError:
        pass
    try:
        from transformers.models.inkling2_loop.modeling_inkling2_loop import (  # noqa: PLC0415
            Inkling2LoopSoftcap,
            Inkling2LoopSoftcappedSwiGLU,
        )

        valid_pairs.append((Inkling2LoopSoftcappedSwiGLU, Inkling2LoopSoftcap))
    except ImportError:
        pass
    matched = next(((glu_cls, cap_cls) for glu_cls, cap_cls in valid_pairs if type(act_fn) is glu_cls), None)
    if matched is None:
        return fallback
    glu_cls, cap_cls = matched
    if (
        "forward" in act_fn.__dict__
        or not _is_unpatched_upstream_forward(glu_cls)
        or _has_module_hooks(act_fn)
    ):
        return fallback
    gate_mod = getattr(act_fn, "gate_softcap", None)
    up_mod = getattr(act_fn, "up_softcap", None)
    if (
        type(gate_mod) is not cap_cls
        or type(up_mod) is not cap_cls
        or "forward" in gate_mod.__dict__
        or "forward" in up_mod.__dict__
        or not _is_unpatched_upstream_forward(cap_cls)
        or _has_module_hooks(gate_mod)
        or _has_module_hooks(up_mod)
    ):
        return fallback
    try:
        combine = GluCombine.softcapped_silu(getattr(gate_mod, "softcap", None), getattr(up_mod, "softcap", None))
    except ValueError:
        return fallback
    if _computes_binary_exactly(
        act_fn,
        lambda g, u: softcapped_silu_mul_eager(g, u, combine.gate_softcap, combine.up_softcap),
        "softcapped_silu",
        dtypes=(torch.float32, torch.bfloat16, torch.float16),
    ):
        return combine
    return fallback


def resolve_fused_glu_mul(act_fn: object) -> GluCombine | None:
    """The fused combine computing ``act_fn(gate) * up``, or None for the eager ``act_fn`` combine."""
    if is_silu_activation(act_fn):
        return GluCombine.silu()
    if is_gelu_tanh_activation(act_fn):
        return GluCombine.gelu_tanh()
    return None


def resolve_clamped_glu_mul(
    act_fn: object, limit: float, *, clamp_activated: bool
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Fused for a SiLU gate; any other activation runs the same clamps eagerly."""
    if is_silu_activation(act_fn):
        return GluCombine.clamped_silu(limit, clamp_activated=clamp_activated)

    def clamped_glu_mul_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        activated = act_fn(gate).clamp(max=limit) if clamp_activated else act_fn(gate.clamp(max=limit))
        return activated * up.clamp(min=-limit, max=limit)

    return clamped_glu_mul_eager

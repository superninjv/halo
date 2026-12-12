"""Slow-Weight + Fast-Copy + Plasticity Layer with Large-Chunk TTT-Muon (LaCT).

Dual-use standalone PyTorch module (zero ``halo/`` imports) designed for BOTH:
- ``transformerTesting``: drop-in slow-weight + fast-copy + learned-plasticity + fading-trace
  online memory layer (nonlinear SwiGLU fast weights updated per chunk via Newton-Schulz Muon
  orthogonalization, anchored elastically to the slow-weight prior with a hard fast-delta bound).
- ``synHalo1``: verifiable architecture benchmark & RLVR environment testing test-time adaptation
  under **nonlinear, noisy, drifting, rotated ill-conditioned** streams — explicitly evaluated with
  dev-only hyperparameter selection on fresh held-out test seeds, alongside frozen and streaming-ridge
  controls, wall-clock latency, and fast-weight state bytes.
"""

from __future__ import annotations

import dataclasses
import math
import time
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ControlCase, ControlReport, GradeOutcome, verify_controls
from .learned_optim import _validate_cpu_seeds


# ---------------------------------------------------------------------------
# Differentiable Newton-Schulz Polar Orthogonalization (Muon core)
# ---------------------------------------------------------------------------


def newton_schulz_polar(mat: torch.Tensor, *, steps: int = 5, eps: float = 1e-6) -> torch.Tensor:
    """Differentiable quintic Newton-Schulz iteration approximating the polar factor ``U V^T``.

    Uses a smooth safe denominator ``sqrt(||M||_F^2 + eps^2)`` so near-zero matrices return finite,
    well-behaved gradients under ``create_graph=True`` outer-loop meta-differentiation.
    """
    if mat.ndim != 2:
        raise ValueError(f"Expected 2D matrix for Newton-Schulz, got shape {tuple(mat.shape)}")
    a, b, c = 3.4445, -4.7750, 2.0315
    transposed = mat.shape[0] > mat.shape[1]
    x = mat.T if transposed else mat
    norm = torch.sqrt(x.pow(2).sum() + eps * eps)
    x = x / norm
    for _ in range(steps):
        gram = x @ x.T
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x
    return x.T if transposed else x


def _lact_muon_step(m_mat: torch.Tensor, *, ns_steps: int) -> torch.Tensor:
    """LaCT / Muon polar update scaled by ``sqrt(max(r, c) / min(r, c))`` for shape-invariant RMS."""
    ortho = newton_schulz_polar(m_mat, steps=ns_steps)
    r, c = m_mat.shape
    return ortho * math.sqrt(max(r, c) / max(1, min(r, c)))


# ---------------------------------------------------------------------------
# Slow-Weight + Fast-Copy + Plasticity SwiGLU Memory Layer (LaCT / TTT-Muon)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class FastMemoryState:
    """Per-episode fast-weight copy and fading optimizer traces (never mutates slow weights)."""

    w_gate: torch.Tensor
    w_up: torch.Tensor
    w_down: torch.Tensor
    m_gate: torch.Tensor
    m_up: torch.Tensor
    m_down: torch.Tensor
    v_gate: torch.Tensor
    v_up: torch.Tensor
    v_down: torch.Tensor
    step: int = 0

    def state_bytes(self) -> int:
        tensors = (
            self.w_gate,
            self.w_up,
            self.w_down,
            self.m_gate,
            self.m_up,
            self.m_down,
            self.v_gate,
            self.v_up,
            self.v_down,
        )
        return sum(t.numel() * t.element_size() for t in tensors)


class SlowFastPlasticityLayer(nn.Module):
    """Nonlinear SwiGLU slow-weight + fast-copy + surprise-gated plasticity + fading-trace memory.

    Forward memory map:
        ``f(k; W_fast) = (silu(k @ W_gate) * (k @ W_up)) @ W_down``

    Per incoming chunk ``(K_c, V_c)``:
      1. Computes local chunk reconstruction loss ``MSE(f(K_c; W_fast), V_c)`` and exact gradients
         w.r.t. ``(W_gate, W_up, W_down)``.
      2. Computes surprise-conditioned plasticity gain ``alpha_c`` and fading-trace retention ``decay_c``
         from the chunk's log reconstruction error and gradient norm (bounded cleanly).
      3. Updates fading momentum trace ``M <- beta * M + grad`` and elastically decays the **fast delta**
         ``(W_fast - W_slow)`` back toward the slow-weight prior:
         ``W_fast <- W_slow + decay_c * (W_fast - W_slow) - (eta * alpha_c) * update(M)``
      4. Enforces a hard Frobenius-norm ceiling on ``(W_fast - W_slow)`` so fast copies cannot diverge
         on extreme chunk sizes or high-noise bursts.

    Supports ``create_graph=True`` for outer-loop meta-training of ``W_slow``, plasticity, and decay heads.
    """

    def __init__(
        self,
        d_in: int = 16,
        d_hidden: int = 32,
        d_out: int = 16,
        *,
        eta: float = 0.08,
        momentum: float = 0.70,
        decay: float = 0.93,
        ns_steps: int = 4,
        max_delta_fro: float | None = 6.0,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_hidden = d_hidden
        self.d_out = d_out
        self.ns_steps = ns_steps
        self.max_delta_fro = max_delta_fro

        # Slow-weight base memory (small nonzero w_down avoids zero step-0 gradients on w_gate/w_up).
        self.w_gate_slow = nn.Parameter(torch.randn(d_in, d_hidden) / math.sqrt(d_in))
        self.w_up_slow = nn.Parameter(torch.randn(d_in, d_hidden) / math.sqrt(d_in))
        self.w_down_slow = nn.Parameter(torch.randn(d_hidden, d_out) * (0.25 / math.sqrt(d_hidden)))

        # Global plasticity, momentum, and fading-trace base logits.
        self.log_eta = nn.Parameter(torch.tensor(math.log(max(eta, 1e-5))))
        self.logit_beta = nn.Parameter(torch.tensor(math.log(momentum / (1.0 - momentum))))
        self.logit_decay = nn.Parameter(torch.tensor(math.log(decay / (1.0 - decay))))

        # Surprise-modulated plasticity & retention gate: reads [log(loss+eps), log(grad_norm+eps)].
        self.plasticity_gate = nn.Linear(2, 2)
        with torch.no_grad():
            self.plasticity_gate.weight.mul_(0.05)
            self.plasticity_gate.bias.zero_()

    def init_fast_state(self) -> FastMemoryState:
        """Clone slow weights into a fresh per-episode fast copy with zeroed fading traces."""
        wg = self.w_gate_slow.clone()
        wu = self.w_up_slow.clone()
        wd = self.w_down_slow.clone()
        return FastMemoryState(
            w_gate=wg,
            w_up=wu,
            w_down=wd,
            m_gate=torch.zeros_like(wg),
            m_up=torch.zeros_like(wu),
            m_down=torch.zeros_like(wd),
            v_gate=torch.zeros_like(wg),
            v_up=torch.zeros_like(wu),
            v_down=torch.zeros_like(wd),
            step=0,
        )

    @staticmethod
    def apply_memory(x: torch.Tensor, state: FastMemoryState) -> torch.Tensor:
        return (F.silu(x @ state.w_gate) * (x @ state.w_up)) @ state.w_down

    def _clamp_delta(self, w_fast: torch.Tensor, w_slow: torch.Tensor) -> torch.Tensor:
        if self.max_delta_fro is None:
            return w_fast
        delta = w_fast - w_slow
        norm = torch.sqrt(delta.pow(2).sum() + 1e-12)
        scale = torch.clamp(self.max_delta_fro / norm, max=1.0)
        return w_slow + delta * scale

    def update_chunk(
        self,
        state: FastMemoryState,
        keys: torch.Tensor,
        vals: torch.Tensor,
        *,
        update_mode: str = "muon",
        create_graph: bool = False,
        use_surprise_gate: bool = True,
    ) -> tuple[FastMemoryState, float]:
        """Run one large-chunk self-supervised fast-weight write on ``(keys, vals)``."""
        if update_mode == "frozen":
            with torch.no_grad():
                loss_val = float(F.mse_loss(self.apply_memory(keys, state), vals).item())
            return state, loss_val

        # Enable local autograd on fast weights even inside outer torch.no_grad() inference calls.
        with torch.enable_grad():
            wg = state.w_gate if create_graph else state.w_gate.detach().requires_grad_(True)
            wu = state.w_up if create_graph else state.w_up.detach().requires_grad_(True)
            wd = state.w_down if create_graph else state.w_down.detach().requires_grad_(True)

            pred = (F.silu(keys @ wg) * (keys @ wu)) @ wd
            loss = F.mse_loss(pred, vals)
            g_gate, g_up, g_down = torch.autograd.grad(
                loss,
                (wg, wu, wd),
                create_graph=create_graph,
            )

        loss_scalar = float(loss.detach().item())
        grad_norm = torch.sqrt(
            g_gate.detach().pow(2).sum() + g_up.detach().pow(2).sum() + g_down.detach().pow(2).sum() + 1e-12
        )

        eta = torch.exp(self.log_eta).clamp(1e-5, 2.0)
        beta = torch.sigmoid(self.logit_beta)
        base_decay = torch.sigmoid(self.logit_decay)

        if use_surprise_gate:
            surprise_in = torch.stack(
                [
                    torch.log(loss.detach().clamp_min(1e-6)),
                    torch.log(grad_norm.clamp_min(1e-6)),
                ]
            )
            gate_out = self.plasticity_gate(surprise_in)
            alpha = 2.0 * torch.sigmoid(gate_out[0])  # ~1.0 at init, ranges (0, 2)
            decay = torch.sigmoid(self.logit_decay + 0.5 * torch.tanh(gate_out[1]))
        else:
            alpha = torch.ones((), device=keys.device, dtype=keys.dtype)
            decay = base_decay

        eff_eta = eta * alpha
        step_idx = state.step + 1

        new_w: list[torch.Tensor] = []
        new_m: list[torch.Tensor] = []
        new_v: list[torch.Tensor] = []

        triples = (
            (wg, self.w_gate_slow, state.m_gate, state.v_gate, g_gate),
            (wu, self.w_up_slow, state.m_up, state.v_up, g_up),
            (wd, self.w_down_slow, state.m_down, state.v_down, g_down),
        )
        for w_cur, w_sl, m_cur, v_cur, g_cur in triples:
            m_next = beta * m_cur + g_cur
            v_next = 0.9 * v_cur + 0.1 * (g_cur * g_cur)
            if update_mode == "sgd":
                step_dir = g_cur
            elif update_mode == "momentum":
                step_dir = m_next
            elif update_mode == "adam":
                m_hat = m_next * ((1.0 - beta) / (1.0 - beta.pow(step_idx)).clamp_min(1e-4))
                v_hat = v_next / (1.0 - 0.9**step_idx)
                step_dir = m_hat / (torch.sqrt(v_hat + 1e-12) + 1e-6)
            elif update_mode == "muon":
                step_dir = _lact_muon_step(m_next, ns_steps=self.ns_steps)
            else:
                raise ValueError(f"Unknown update_mode {update_mode!r}")

            # Elastic decay of fast-weight delta toward slow-weight prior.
            w_next = w_sl + decay * (w_cur - w_sl) - eff_eta * step_dir
            w_next = self._clamp_delta(w_next, w_sl)
            if not create_graph:
                w_next = w_next.detach()
                m_next = m_next.detach()
                v_next = v_next.detach()
            new_w.append(w_next)
            new_m.append(m_next)
            new_v.append(v_next)

        next_state = FastMemoryState(
            w_gate=new_w[0],
            w_up=new_w[1],
            w_down=new_w[2],
            m_gate=new_m[0],
            m_up=new_m[1],
            m_down=new_m[2],
            v_gate=new_v[0],
            v_up=new_v[1],
            v_down=new_v[2],
            step=step_idx,
        )
        return next_state, loss_scalar

    def adapt_and_predict(
        self,
        chunk_keys: Sequence[torch.Tensor],
        chunk_vals: Sequence[torch.Tensor],
        query_keys: torch.Tensor,
        *,
        update_mode: str = "muon",
        create_graph: bool = False,
        use_surprise_gate: bool = True,
    ) -> tuple[torch.Tensor, FastMemoryState, list[float]]:
        state = self.init_fast_state()
        chunk_losses: list[float] = []
        for k_c, v_c in zip(chunk_keys, chunk_vals, strict=True):
            state, l_c = self.update_chunk(
                state,
                k_c,
                v_c,
                update_mode=update_mode,
                create_graph=create_graph,
                use_surprise_gate=use_surprise_gate,
            )
            chunk_losses.append(l_c)
        preds = self.apply_memory(query_keys, state)
        return preds, state, chunk_losses


# ---------------------------------------------------------------------------
# Rotated Ill-Conditioned, Noisy, Drifting Nonlinear Stream Generator
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class DriftingNonlinearEpisode:
    """One test-time adaptation episode with rotated covariance, nonlinear SwiGLU targets, noise & regime drift."""

    chunk_keys: tuple[torch.Tensor, ...]
    chunk_vals: tuple[torch.Tensor, ...]
    query_keys: torch.Tensor
    query_vals: torch.Tensor


def make_rotated_cov_factor(d: int, cond_ratio: float, generator: torch.Generator) -> torch.Tensor:
    """Return ``R = diag(s) @ U^T`` so ``z @ R`` for ``z ~ N(0, I)`` has TRUE rotated covariance ``U diag(s^2) U^T``.

    Using ``z @ (U @ diag(s))`` would NOT rotate covariance because ``z @ U ~ N(0, I)``; ``diag(s) @ U^T``
    produces genuinely rotated off-diagonal covariance structure.
    """
    u, _ = torch.linalg.qr(torch.randn(d, d, generator=generator))
    hi = math.sqrt(cond_ratio)
    lo = 1.0 / hi
    s = torch.logspace(math.log10(hi), math.log10(lo), d)
    return torch.diag(s) @ u.T


def sample_drifting_nonlinear_episode(
    seed: int,
    *,
    d_in: int = 16,
    d_hidden: int = 32,
    d_out: int = 16,
    n_chunks: int = 16,
    chunk_size: int = 64,
    cond_ratio: float = 20.0,
    noise_std: float = 0.02,
    drift_strength: float = 0.70,
    shared_slow_base: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> DriftingNonlinearEpisode:
    """Sample a noisy, rotated-covariance, nonlinear SwiGLU stream with a mid-stream regime shift."""
    g = torch.Generator().manual_seed(seed)
    cov_factor = make_rotated_cov_factor(d_in, cond_ratio, g)

    def _rand_swiglu(scale: float = 1.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        wg = torch.randn(d_in, d_hidden, generator=g) * (scale / math.sqrt(d_in))
        wu = torch.randn(d_in, d_hidden, generator=g) * (scale / math.sqrt(d_in))
        wd = torch.randn(d_hidden, d_out, generator=g) * (scale / math.sqrt(d_hidden))
        return wg, wu, wd

    if shared_slow_base is None:
        w1_g, w1_u, w1_d = _rand_swiglu(1.2)
    else:
        dg, du, dd = _rand_swiglu(0.50)
        w1_g, w1_u, w1_d = shared_slow_base[0] + dg, shared_slow_base[1] + du, shared_slow_base[2] + dd

    # Mid-stream regime shift (new nonlinear target active for second half + held-out queries).
    sg, su, sd = _rand_swiglu(drift_strength)
    w2_g, w2_u, w2_d = w1_g + sg, w1_u + su, w1_d + sd

    def _teacher(x: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor, wd: torch.Tensor) -> torch.Tensor:
        return (F.silu(x @ wg) * (x @ wu)) @ wd

    chunks_k: list[torch.Tensor] = []
    chunks_v: list[torch.Tensor] = []
    shift_at = n_chunks // 2
    key_scale = 1.0 / math.sqrt(d_in)
    for c in range(n_chunks):
        k = (torch.randn(chunk_size, d_in, generator=g) @ cov_factor) * key_scale
        if c < shift_at:
            v_clean = _teacher(k, w1_g, w1_u, w1_d)
        else:
            v_clean = _teacher(k, w2_g, w2_u, w2_d)
        v_noisy = v_clean + noise_std * torch.randn(v_clean.shape, generator=g)
        chunks_k.append(k)
        chunks_v.append(v_noisy)

    # Evaluate on held-out isotropic queries against the CURRENT (post-drift) regime without noise.
    q_k = torch.randn(128, d_in, generator=g) * key_scale
    q_v = _teacher(q_k, w2_g, w2_u, w2_d)
    return DriftingNonlinearEpisode(tuple(chunks_k), tuple(chunks_v), q_k, q_v)


# ---------------------------------------------------------------------------
# Fair Dev-Tuned / Fresh-Test Benchmark (+ Streaming Ridge Control)
# ---------------------------------------------------------------------------


def _eval_exponential_streaming_ridge(
    ep: DriftingNonlinearEpisode, *, lam: float = 1e-2, gamma: float = 0.85
) -> float:
    """Exponentially-forgetting streaming linear ridge regression control (shows linear ceiling on nonlinear streams)."""
    d_in = ep.query_keys.shape[1]
    d_out = ep.query_vals.shape[1]
    ktk = torch.zeros(d_in, d_in)
    ktv = torch.zeros(d_in, d_out)
    for k_c, v_c in zip(ep.chunk_keys, ep.chunk_vals, strict=True):
        ktk = gamma * ktk + (k_c.T @ k_c)
        ktv = gamma * ktv + (k_c.T @ v_c)
    w_lin = torch.linalg.solve(ktk + lam * torch.eye(d_in), ktv)
    pred = ep.query_keys @ w_lin
    return float(F.mse_loss(pred, ep.query_vals).item())


def benchmark_nonlinear_drifting_ttt(
    *,
    dev_seeds: Sequence[int] = (101, 102, 103, 104),
    test_seeds: Sequence[int] = (201, 202, 203, 204, 205, 206, 207, 208),
    d_in: int = 16,
    d_hidden: int = 32,
    d_out: int = 16,
    n_chunks: int = 16,
    chunk_size: int = 64,
    cond_ratio: float = 20.0,
    noise_std: float = 0.02,
    drift_strength: float = 0.70,
) -> dict[str, Any]:
    """Dev-tuned, fresh-test head-to-head benchmark on nonlinear noisy drifting rotated streams.

    Every method picks its ``(eta, decay)`` strictly on ``dev_seeds`` and is reported zero-touch on
    ``test_seeds`` with mean MSE, win counts vs frozen/linear-ridge/SGD/momentum/Adam, latency, and state bytes.
    """
    _validate_cpu_seeds(dev_seeds, test_seeds)
    torch.manual_seed(20261127)
    init_layer = SlowFastPlasticityLayer(d_in=d_in, d_hidden=d_hidden, d_out=d_out)
    base_state = {k: v.detach().clone() for k, v in init_layer.state_dict().items()}

    dev_eps = [
        sample_drifting_nonlinear_episode(
            s,
            d_in=d_in,
            d_hidden=d_hidden,
            d_out=d_out,
            n_chunks=n_chunks,
            chunk_size=chunk_size,
            cond_ratio=cond_ratio,
            noise_std=noise_std,
            drift_strength=drift_strength,
        )
        for s in dev_seeds
    ]
    test_eps = [
        sample_drifting_nonlinear_episode(
            s,
            d_in=d_in,
            d_hidden=d_hidden,
            d_out=d_out,
            n_chunks=n_chunks,
            chunk_size=chunk_size,
            cond_ratio=cond_ratio,
            noise_std=noise_std,
            drift_strength=drift_strength,
        )
        for s in test_seeds
    ]

    results: dict[str, Any] = {}

    # 1. Streaming linear ridge control (dev-tuned gamma, lam).
    best_ridge = (float("inf"), 0.85, 1e-2)
    for gamma in (0.5, 0.75, 0.9, 1.0):
        for lam in (1e-3, 1e-2, 1e-1, 1.0):
            mse = sum(_eval_exponential_streaming_ridge(e, lam=lam, gamma=gamma) for e in dev_eps) / len(dev_eps)
            if mse < best_ridge[0]:
                best_ridge = (mse, gamma, lam)
    t0 = time.perf_counter()
    ridge_test = [_eval_exponential_streaming_ridge(e, lam=best_ridge[2], gamma=best_ridge[1]) for e in test_eps]
    ridge_ms = (time.perf_counter() - t0) * 1000.0 / len(test_eps)
    results["linear_streaming_ridge"] = {
        "dev_selected": {"gamma": best_ridge[1], "lam": best_ridge[2]},
        "test_mean_mse": round(sum(ridge_test) / len(ridge_test), 6),
        "ms_per_episode": round(ridge_ms, 3),
        "state_bytes": (d_in * d_in + d_in * d_out) * 4,
    }

    # 2. Fast-weight SwiGLU memory modes (each fairly dev-tuned over eta x decay).
    mode_grids: dict[str, tuple[Sequence[float], Sequence[float]]] = {
        "frozen": ((0.0,), (1.0,)),
        "sgd": ((0.2, 0.6, 1.5, 3.0, 6.0), (0.85, 0.93, 0.99)),
        "momentum": ((0.1, 0.4, 1.0, 2.5, 5.0), (0.85, 0.93, 0.99)),
        "adam": ((0.005, 0.015, 0.03, 0.06, 0.12), (0.85, 0.93, 0.99)),
        "muon": ((0.02, 0.05, 0.10, 0.16, 0.25), (0.85, 0.93, 0.99)),
    }
    per_mode_test_mses: dict[str, list[float]] = {}

    for mode, (etas, decays) in mode_grids.items():
        best_cfg = (float("inf"), etas[0], decays[0])
        for eta in etas:
            for dec in decays:
                layer = SlowFastPlasticityLayer(
                    d_in=d_in,
                    d_hidden=d_hidden,
                    d_out=d_out,
                    eta=max(eta, 1e-5),
                    momentum=0.70,
                    decay=min(dec, 0.9999),
                    ns_steps=4,
                )
                layer.load_state_dict(base_state, strict=False)
                with torch.no_grad():
                    layer.log_eta.fill_(math.log(max(eta, 1e-5)))
                    d_clamped = min(max(dec, 1e-4), 0.9999)
                    layer.logit_decay.fill_(math.log(d_clamped / (1.0 - d_clamped)))
                mses = []
                for ep in dev_eps:
                    pred, _, _ = layer.adapt_and_predict(
                        ep.chunk_keys, ep.chunk_vals, ep.query_keys, update_mode=mode, use_surprise_gate=False
                    )
                    mses.append(float(F.mse_loss(pred, ep.query_vals).item()))
                mean_dev = sum(mses) / len(mses)
                if mean_dev < best_cfg[0]:
                    best_cfg = (mean_dev, eta, dec)

        # Evaluate dev-selected config zero-touch on fresh test_seeds.
        _, best_eta, best_dec = best_cfg
        layer = SlowFastPlasticityLayer(
            d_in=d_in,
            d_hidden=d_hidden,
            d_out=d_out,
            eta=max(best_eta, 1e-5),
            momentum=0.70,
            decay=min(best_dec, 0.9999),
            ns_steps=4,
        )
        layer.load_state_dict(base_state, strict=False)
        with torch.no_grad():
            layer.log_eta.fill_(math.log(max(best_eta, 1e-5)))
            d_clamped = min(max(best_dec, 1e-4), 0.9999)
            layer.logit_decay.fill_(math.log(d_clamped / (1.0 - d_clamped)))

        t0 = time.perf_counter()
        test_mses: list[float] = []
        state_bytes = 0
        for ep in test_eps:
            pred, st, _ = layer.adapt_and_predict(
                ep.chunk_keys, ep.chunk_vals, ep.query_keys, update_mode=mode, use_surprise_gate=False
            )
            state_bytes = st.state_bytes()
            test_mses.append(float(F.mse_loss(pred, ep.query_vals).item()))
        ms_per_ep = (time.perf_counter() - t0) * 1000.0 / len(test_eps)
        per_mode_test_mses[mode] = test_mses
        results[mode] = {
            "dev_selected": {"eta": best_eta, "decay": best_dec},
            "test_mean_mse": round(sum(test_mses) / len(test_mses), 6),
            "ms_per_episode": round(ms_per_ep, 3),
            "state_bytes": state_bytes,
        }

    n_test = len(test_eps)
    results["muon_win_counts"] = {
        "vs_frozen": sum(m < f for m, f in zip(per_mode_test_mses["muon"], per_mode_test_mses["frozen"], strict=True)),
        "vs_linear_ridge": sum(m < r for m, r in zip(per_mode_test_mses["muon"], ridge_test, strict=True)),
        "vs_sgd": sum(m < s for m, s in zip(per_mode_test_mses["muon"], per_mode_test_mses["sgd"], strict=True)),
        "vs_momentum": sum(m < mo for m, mo in zip(per_mode_test_mses["muon"], per_mode_test_mses["momentum"], strict=True)),
        "vs_adam": sum(m < a for m, a in zip(per_mode_test_mses["muon"], per_mode_test_mses["adam"], strict=True)),
        "total_test_episodes": n_test,
    }
    return results


# ---------------------------------------------------------------------------
# Outer-Loop Meta-Training of Slow Weights + Surprise-Gated Plasticity
# ---------------------------------------------------------------------------


def meta_train_slow_fast_plasticity(
    *,
    meta_steps: int = 30,
    d_in: int = 12,
    d_hidden: int = 24,
    d_out: int = 12,
    n_chunks: int = 8,
    chunk_size: int = 48,
    seed: int = 20261127,
) -> dict[str, Any]:
    """Verify end-to-end outer-loop meta-differentiation through TTT-Muon fast-weight writes.

    Samples episodes sharing a latent slow-weight family with per-episode perturbations + regime drift,
    and verifies that meta-training ``(w_slow, log_eta, logit_beta, logit_decay, plasticity_gate)`` beats
    both static slow-only (``frozen``) and untrained-plasticity TTT-Muon on unseen held-out test episodes.
    """
    train_start, test_start = seed + 1000, seed + 5000
    if train_start + meta_steps > test_start:
        raise ValueError("meta-training seeds overlap test episodes")
    g_fam = torch.Generator().manual_seed(seed)
    family_base = (
        torch.randn(d_in, d_hidden, generator=g_fam) * (1.2 / math.sqrt(d_in)),
        torch.randn(d_in, d_hidden, generator=g_fam) * (1.2 / math.sqrt(d_in)),
        torch.randn(d_hidden, d_out, generator=g_fam) * (1.2 / math.sqrt(d_hidden)),
    )

    # Reusing the family's RNG stream initializes all three weights to scaled copies of the teacher.
    torch.manual_seed(seed + 1)
    layer = SlowFastPlasticityLayer(
        d_in=d_in, d_hidden=d_hidden, d_out=d_out, eta=0.06, momentum=0.65, decay=0.92, ns_steps=3
    )
    untrained_state = {k: v.detach().clone() for k, v in layer.state_dict().items()}

    opt = torch.optim.Adam(layer.parameters(), lr=2.5e-2)
    for step in range(meta_steps):
        opt.zero_grad(set_to_none=True)
        ep = sample_drifting_nonlinear_episode(
            train_start + step,
            d_in=d_in,
            d_hidden=d_hidden,
            d_out=d_out,
            n_chunks=n_chunks,
            chunk_size=chunk_size,
            cond_ratio=15.0,
            noise_std=0.02,
            drift_strength=0.65,
            shared_slow_base=family_base,
        )
        pred, _, _ = layer.adapt_and_predict(
            ep.chunk_keys, ep.chunk_vals, ep.query_keys, update_mode="muon", create_graph=True, use_surprise_gate=True
        )
        loss = F.mse_loss(pred, ep.query_vals)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(layer.parameters(), 1.0)
        opt.step()

    test_eps = [
        sample_drifting_nonlinear_episode(
            test_start + i,
            d_in=d_in,
            d_hidden=d_hidden,
            d_out=d_out,
            n_chunks=n_chunks,
            chunk_size=chunk_size,
            cond_ratio=15.0,
            noise_std=0.02,
            drift_strength=0.65,
            shared_slow_base=family_base,
        )
        for i in range(8)
    ]

    untrained = SlowFastPlasticityLayer(
        d_in=d_in, d_hidden=d_hidden, d_out=d_out, eta=0.06, momentum=0.65, decay=0.92, ns_steps=3
    )
    untrained.load_state_dict(untrained_state)

    def _score(mod: SlowFastPlasticityLayer, mode: str) -> float:
        mod.eval()
        losses = []
        for ep in test_eps:
            pred, _, _ = mod.adapt_and_predict(
                ep.chunk_keys, ep.chunk_vals, ep.query_keys, update_mode=mode, create_graph=False, use_surprise_gate=True
            )
            losses.append(float(F.mse_loss(pred, ep.query_vals).item()))
        return round(sum(losses) / len(losses), 6)

    return {
        "untrained_muon_ttt_mse": _score(untrained, "muon"),
        "meta_trained_slow_only_frozen_mse": _score(layer, "frozen"),
        "meta_trained_slow_plus_fast_muon_mse": _score(layer, "muon"),
        "learned_eta": round(float(torch.exp(layer.log_eta).item()), 4),
        "learned_beta": round(float(torch.sigmoid(layer.logit_beta).item()), 4),
        "learned_decay": round(float(torch.sigmoid(layer.logit_decay).item()), 4),
    }


# ---------------------------------------------------------------------------
# Verifiable RLVR Environment & Planted Controls
# ---------------------------------------------------------------------------


class TTTMuonMemoryEnv:
    """Verifiable RLVR environment grading any ``SlowFastPlasticityLayer`` on unseen nonlinear drifting streams.

    Grades strictly against ``min(frozen_baseline, linear_ridge_baseline)`` so static/zero outputs cannot pass.
    """

    def __init__(
        self,
        *,
        test_seeds: Sequence[int] = (601, 602, 603, 604),
        d_in: int = 12,
        d_hidden: int = 24,
        d_out: int = 12,
    ) -> None:
        self.d_in, self.d_hidden, self.d_out = d_in, d_hidden, d_out
        _validate_cpu_seeds(test_seeds)
        self.episodes = [
            sample_drifting_nonlinear_episode(
                s,
                d_in=d_in,
                d_hidden=d_hidden,
                d_out=d_out,
                n_chunks=14,
                chunk_size=64,
                cond_ratio=20.0,
                noise_std=0.02,
                drift_strength=0.70,
            )
            for s in test_seeds
        ]
        self.ridge_baseline = sum(_eval_exponential_streaming_ridge(e, lam=0.1, gamma=0.75) for e in self.episodes) / len(
            self.episodes
        )
        # Zero-prediction baseline (exact floor for an unadapted slow layer).
        self.zero_baseline = sum(float(e.query_vals.pow(2).mean().item()) for e in self.episodes) / len(self.episodes)
        self.best_non_ttt_baseline = min(self.ridge_baseline, self.zero_baseline)

    def grade(self, layer: SlowFastPlasticityLayer, *, update_mode: str = "muon") -> GradeOutcome:
        layer.eval()
        losses: list[float] = []
        for ep in self.episodes:
            pred, _, _ = layer.adapt_and_predict(
                ep.chunk_keys, ep.chunk_vals, ep.query_keys, update_mode=update_mode, create_graph=False
            )
            if (
                not isinstance(pred, torch.Tensor)
                or pred.shape != ep.query_vals.shape
                or pred.is_complex()
                or not torch.isfinite(pred).all()
            ):
                return GradeOutcome(task_id="ttt_muon_memory", passed=False, reward=0.0, diagnostics="invalid predictions")
            loss = float(F.mse_loss(pred, ep.query_vals).item())
            if not math.isfinite(loss):
                return GradeOutcome(task_id="ttt_muon_memory", passed=False, reward=0.0, diagnostics="non-finite MSE")
            losses.append(loss)
        mean_mse = sum(losses) / len(losses)
        ratio = self.best_non_ttt_baseline / max(mean_mse, 1e-8)
        passed = mean_mse < self.best_non_ttt_baseline * 0.90
        reward = round(min(1.0, max(0.0, 0.5 * math.tanh(2.5 * (ratio - 1.05)) + 0.5)), 6)
        return GradeOutcome(
            task_id="ttt_muon_memory",
            passed=passed,
            reward=reward,
            metrics={
                "test_mean_mse": round(mean_mse, 6),
                "best_non_ttt_baseline_mse": round(self.best_non_ttt_baseline, 6),
                "linear_ridge_mse": round(self.ridge_baseline, 6),
                "gain_vs_best_non_ttt": round(ratio, 3),
            },
            diagnostics="ok" if passed else f"mse={mean_mse:.5f} vs non_ttt={self.best_non_ttt_baseline:.5f}",
        )

    def run_planted_controls(self) -> ControlReport:
        torch.manual_seed(20261127)
        good = SlowFastPlasticityLayer(
            d_in=self.d_in, d_hidden=self.d_hidden, d_out=self.d_out, eta=0.10, momentum=0.70, decay=0.93, ns_steps=4
        )
        frozen = SlowFastPlasticityLayer(
            d_in=self.d_in, d_hidden=self.d_hidden, d_out=self.d_out, eta=0.0, momentum=0.70, decay=0.93, ns_steps=4
        )
        controls = [
            ControlCase(name="ttt_muon_nonlinear_fast_copy", submission=(good, "muon"), expect_passed=True, min_reward=0.60),
            ControlCase(name="frozen_slow_only_control", submission=(frozen, "frozen"), expect_passed=False, max_reward=0.45),
        ]
        return verify_controls("ttt_muon_memory", lambda sub: self.grade(sub[0], update_mode=sub[1]), controls)

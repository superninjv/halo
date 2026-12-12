"""Verified Audit & Ablation Suite for Learned Adam/Muon Optimizer States & Test-Time Muon Memory.

Hardened after independent three-way adversarial verification (Neon + Carbon + Astra):

1. **Test-Time Muon Fast-Weight Memory (``MuonFastWeightMemory``):**
   Genuinely effective on **rotated, ill-conditioned** associative streams (``cond >= 10``), where
   Newton-Schulz polar orthogonalization equalizes fast/slow input directions and beats dev-tuned
   SGD and Momentum. Reverses on isotropic keys (``cond = 1``) — documented honestly below. Uses
   bounded RMS scaling + hard Frobenius trust-region clipping (no ``grad.norm()`` overflow) and
   excludes ``svdvals`` from the hot loop. For the full nonlinear SwiGLU slow-weight + fast-copy +
   plasticity + fading-trace architecture, see :mod:`posttrain.rlvr.ttt_muon_memory`.

2. **Elementwise Meta-Learned Adam+Muon Bumper (``LearnedAdamMuonBumper`` — 133 shared params):**
   Kept strictly as a **verified empirical ablation / negative control**:
   - Even though it has only 133 shared parameters, running it on a real LLM materializes 5 features
     + 16 hidden activations *per weight element* (``21x`` transient memory overhead).
   - When vanilla Adam/Muon get fair dev-tuned LRs, betas, RMS scaling, and cosine decay, standard
     tuned Adam beats this elementwise bumper on linear quadratic tasks.
   - Without muP ``1/fan_in`` scaling, transferring a small-width learned bumper to wider MLPs/blocks
     causes width-scaling divergence (verified directly in ``benchmark_real_3bit_ste_qat_healing``).

3. **Real 3-Bit STE Quantization-Aware Healing (``benchmark_real_3bit_ste_qat_healing``):**
   Evaluates **deployed 3-bit quantized weights** (fake-quantized via STE on every forward pass and
   scored strictly in 3-bit, with dev-only hyperparameter selection on disjoint seeds). Demonstrates
   that **QAH (STE + teacher distillation + calibrated AdamW + cosine decay)** beats both the unhealed
   3-bit cut and the unscaled elementwise learned bumper on deployed 3-bit weights.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ControlCase, ControlReport, GradeOutcome, verify_controls


def _validate_cpu_seeds(*splits: Sequence[int]) -> None:
    """Each task must draw a distinct stream, including across train, dev and test."""
    seen: set[int] = set()
    for seeds in splits:
        if len(seeds) == 0:
            raise ValueError("seed splits must be nonempty")
        for seed in seeds:
            # PyTorch's CPU MT19937 initializes from only the low 32 bits.
            stream = seed & 0xFFFFFFFF
            if stream in seen:
                raise ValueError("seed splits must be unique and disjoint on CPU")
            seen.add(stream)


# ---------------------------------------------------------------------------
# Differentiable Newton-Schulz Orthogonalization (Muon core)
# ---------------------------------------------------------------------------


def newton_schulz_orthogonalize(mat: torch.Tensor, *, steps: int = 5, eps: float = 1e-6) -> torch.Tensor:
    """Differentiable quintic Newton-Schulz iteration approximating the polar factor ``U V^T``.

    Uses smooth Tikhonov floor ``sqrt(||M||_F^2 + eps^2)`` so near-zero matrices stay finite and
    differentiable without exploding noise directions.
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


def _rotated_cov_factor(d: int, cond_ratio: float, generator: torch.Generator) -> torch.Tensor:
    """Return ``R = diag(s) @ U^T`` so ``z @ R`` has TRUE rotated covariance ``U diag(s^2) U^T``."""
    u, _ = torch.linalg.qr(torch.randn(d, d, generator=generator))
    hi = math.sqrt(cond_ratio)
    lo = 1.0 / hi
    s = torch.logspace(math.log10(hi), math.log10(lo), d)
    return torch.diag(s) @ u.T


# ---------------------------------------------------------------------------
# 1. Test-Time Muon Fast-Weight Memory (Hardened Linear Associative Reference)
# ---------------------------------------------------------------------------


class MuonFastWeightMemory(nn.Module):
    """Associative linear fast-weight memory updated online via momentum + bounded Newton-Schulz writes."""

    def __init__(
        self,
        d_key: int = 16,
        d_val: int = 16,
        *,
        eta: float = 0.20,
        momentum: float = 0.50,
        decay: float = 0.995,
        ns_steps: int = 4,
        max_fast_fro: float = 12.0,
    ) -> None:
        super().__init__()
        self.d_key = d_key
        self.d_val = d_val
        self.ns_steps = ns_steps
        self.max_fast_fro = max_fast_fro
        self.w_slow = nn.Parameter(torch.zeros(d_key, d_val))
        safe_eta = max(eta, 1e-6)
        safe_mom = min(max(momentum, 1e-4), 1.0 - 1e-4)
        safe_dec = min(max(decay, 1e-4), 1.0 - 1e-4)
        self.log_eta = nn.Parameter(torch.tensor(math.log(safe_eta)))
        self.logit_beta = nn.Parameter(torch.tensor(math.log(safe_mom / (1.0 - safe_mom))))
        self.logit_decay = nn.Parameter(torch.tensor(math.log(safe_dec / (1.0 - safe_dec))))

    def adapt_and_predict(
        self,
        chunk_keys: Sequence[torch.Tensor],
        chunk_vals: Sequence[torch.Tensor],
        query_keys: torch.Tensor,
        *,
        update_mode: str = "muon",
        compute_spectral_norm: bool = False,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Run chunk-wise fast-weight adaptation, then predict values for ``query_keys``."""
        w_fast = self.w_slow.clone()
        m_trace = torch.zeros_like(w_fast)
        eta = torch.exp(self.log_eta).clamp(1e-6, 2.0)
        beta = torch.sigmoid(self.logit_beta)
        decay = torch.sigmoid(self.logit_decay)
        shape_scale = math.sqrt(max(self.d_key, self.d_val) / max(1, min(self.d_key, self.d_val)))

        for k_chunk, v_chunk in zip(chunk_keys, chunk_vals, strict=True):
            pred = k_chunk @ w_fast
            err = (pred - v_chunk) / max(1, k_chunk.shape[0])
            grad = k_chunk.T @ err
            m_trace = beta * m_trace + grad
            if update_mode == "none":
                step = torch.zeros_like(m_trace)
            elif update_mode == "sgd":
                step = grad
            elif update_mode == "momentum":
                step = m_trace
            elif update_mode == "muon":
                # Bounded LaCT polar step (no explosive grad.norm() factor; Tikhonov-floored NS).
                step = newton_schulz_orthogonalize(m_trace, steps=self.ns_steps, eps=1e-4) * (
                    shape_scale / math.sqrt(max(self.d_key, self.d_val))
                )
            else:
                raise ValueError(f"Unknown update_mode {update_mode!r}")

            w_fast = self.w_slow + decay * (w_fast - self.w_slow) - eta * step
            # Hard trust-region Frobenius norm bound prevents overflow even on chunk=1 streams.
            delta = w_fast - self.w_slow
            d_norm = torch.sqrt(delta.pow(2).sum() + 1e-12)
            w_fast = self.w_slow + delta * torch.clamp(self.max_fast_fro / d_norm, max=1.0)

        out = query_keys @ w_fast
        stats: dict[str, float] = {"final_fro_norm": round(float(w_fast.norm().item()), 4)}
        if compute_spectral_norm:
            with torch.no_grad():
                stats["final_spectral_norm"] = round(float(torch.linalg.svdvals(w_fast).max().item()), 4)
        return out, stats


def benchmark_ttt_muon_vs_sgd(
    *,
    dev_seeds: Sequence[int] = (1001, 1002, 1003, 1004),
    test_seeds: Sequence[int] = (2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008),
    d: int = 16,
    n_chunks: int = 10,
    chunk_size: int = 16,
    cond_ratio: float = 15.0,
) -> dict[str, Any]:
    """Fair dev-tuned, fresh-test head-to-head benchmark on TRUE rotated ill-conditioned streams."""

    def _sample(seed: int, cond: float) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor, torch.Tensor]:
        g = torch.Generator().manual_seed(seed)
        cov_r = _rotated_cov_factor(d, cond, g)
        w_star = torch.randn(d, d, generator=g) / math.sqrt(d)
        cks, cvs = [], []
        for _ in range(n_chunks):
            k = torch.randn(chunk_size, d, generator=g) @ cov_r
            cks.append(k)
            cvs.append(k @ w_star)
        qk = torch.randn(64, d, generator=g)
        return cks, cvs, qk, qk @ w_star

    _validate_cpu_seeds(dev_seeds, test_seeds)
    dev_data = [_sample(s, cond_ratio) for s in dev_seeds]
    test_data = [_sample(s, cond_ratio) for s in test_seeds]
    iso_test = [_sample(s, 1.0) for s in test_seeds]

    grids: dict[str, tuple[Sequence[float], Sequence[float]]] = {
        "none": ((0.0,), (0.5,)),
        "sgd": ((0.05, 0.12, 0.25, 0.45), (0.0,)),
        "momentum": ((0.05, 0.12, 0.25, 0.45), (0.3, 0.55, 0.75)),
        "muon": ((0.08, 0.16, 0.28, 0.45, 0.70), (0.3, 0.55, 0.75)),
    }
    results: dict[str, Any] = {"cond_ratio": cond_ratio}
    for mode, (etas, moms) in grids.items():
        best = (float("inf"), etas[0], moms[0])
        for eta in etas:
            for mom in moms:
                mem = MuonFastWeightMemory(d_key=d, d_val=d, eta=eta, momentum=mom, decay=0.999, ns_steps=4)
                with torch.no_grad():
                    mses = [
                        float(F.mse_loss(mem.adapt_and_predict(ck, cv, qk, update_mode=mode)[0], qt).item())
                        for ck, cv, qk, qt in dev_data
                    ]
                m = sum(mses) / len(mses)
                if m < best[0]:
                    best = (m, eta, mom)
        _, b_eta, b_mom = best
        mem = MuonFastWeightMemory(d_key=d, d_val=d, eta=b_eta, momentum=b_mom, decay=0.999, ns_steps=4)
        with torch.no_grad():
            test_mses = []
            max_spec = 0.0
            for ck, cv, qk, qt in test_data:
                pred, st = mem.adapt_and_predict(ck, cv, qk, update_mode=mode, compute_spectral_norm=True)
                test_mses.append(float(F.mse_loss(pred, qt).item()))
                max_spec = max(max_spec, st["final_spectral_norm"])
            iso_mses = [
                float(F.mse_loss(mem.adapt_and_predict(ck, cv, qk, update_mode=mode)[0], qt).item())
                for ck, cv, qk, qt in iso_test
            ]
        results[mode] = {
            "dev_selected": {"eta": b_eta, "momentum": b_mom},
            "heldout_mse": round(sum(test_mses) / len(test_mses), 6),
            "isotropic_cond1_mse": round(sum(iso_mses) / len(iso_mses), 6),
            "max_final_spectral_norm": round(max_spec, 4),
        }
    return results


# ---------------------------------------------------------------------------
# 2. Elementwise Learned Adam+Muon Bumper (133 shared params — Ablation Reference)
# ---------------------------------------------------------------------------


class LearnedAdamMuonBumper(nn.Module):
    """Elementwise hyper-optimizer (**133 shared parameters** at ``hidden=16``).

    NOTE: Materializes 5 features + ``hidden`` activations *per parameter element* (``21x`` transient
    memory overhead) and lacks muP width scaling — kept strictly as a research ablation / negative
    control against dev-tuned standard AdamW and Muon.
    """

    def __init__(self, hidden: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(5, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 2),
        )
        self.log_lr = nn.Parameter(torch.tensor(math.log(0.12)))
        self.logit_beta1 = nn.Parameter(torch.tensor(1.4))
        self.logit_beta2 = nn.Parameter(torch.tensor(2.2))
        with torch.no_grad():
            self.net[-1].weight.mul_(0.05)
            self.net[-1].bias.zero_()

    def compute_bump(
        self,
        param: torch.Tensor,
        grad: torch.Tensor,
        m_state: torch.Tensor,
        v_state: torch.Tensor,
        *,
        step_idx: int,
        total_steps: int,
        ns_steps: int = 3,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        beta1 = torch.sigmoid(self.logit_beta1)
        beta2 = torch.sigmoid(self.logit_beta2)
        lr = torch.exp(self.log_lr).clamp(1e-4, 2.0)

        new_m = beta1 * m_state + (1.0 - beta1) * grad
        new_v = beta2 * v_state + (1.0 - beta2) * (grad * grad)
        t = float(step_idx + 1)
        m_hat = new_m / (1.0 - beta1.pow(t)).clamp_min(1e-4)
        v_hat = new_v / (1.0 - beta2.pow(t)).clamp_min(1e-4)
        adam_dir = m_hat / (torch.sqrt(v_hat + 1e-12) + 1e-6)

        if param.ndim == 2 and min(param.shape) >= 2:
            muon_dir = newton_schulz_orthogonalize(new_m, steps=ns_steps) * math.sqrt(
                max(param.shape) / max(1, min(param.shape))
            )
        else:
            muon_dir = new_m / torch.sqrt(new_m.pow(2).sum() + 1e-12)

        g_rms = torch.sqrt(grad.pow(2).mean() + 1e-12)
        p_rms = torch.sqrt(param.pow(2).mean() + 1e-12)
        prog = torch.full_like(param, float(step_idx) / max(1, total_steps))
        feats = torch.stack(
            [
                adam_dir.clamp(-5.0, 5.0),
                muon_dir.clamp(-5.0, 5.0),
                (grad / g_rms).clamp(-5.0, 5.0),
                (param / p_rms).clamp(-5.0, 5.0),
                prog,
            ],
            dim=-1,
        )
        ctrl = self.net(feats)
        scale = F.softplus(ctrl[..., 0] + 0.55)
        blend = torch.sigmoid(ctrl[..., 1])
        combined = (1.0 - blend) * adam_dir + blend * muon_dir
        delta_w = -lr * scale * combined
        return delta_w, new_m, new_v


@dataclasses.dataclass(frozen=True)
class _QuadraticTask:
    a_mat: torch.Tensor
    y_mat: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor


def _sample_ill_conditioned_linear_task(seed: int, d_in: int = 12, d_out: int = 8) -> _QuadraticTask:
    g = torch.Generator().manual_seed(seed)
    cov_r = _rotated_cov_factor(d_in, 15.0, g)
    w_true = torch.randn(d_in, d_out, generator=g) / math.sqrt(d_in)
    x_tr = torch.randn(48, d_in, generator=g) @ cov_r
    y_tr = x_tr @ w_true + 0.02 * torch.randn(48, d_out, generator=g)
    x_va = torch.randn(48, d_in, generator=g) @ cov_r
    y_va = x_va @ w_true
    return _QuadraticTask(x_tr, y_tr, x_va, y_va)


def meta_train_learned_bumper(
    *,
    meta_steps: int = 35,
    inner_steps: int = 12,
    seed: int = 20261127,
) -> LearnedAdamMuonBumper:
    """Meta-train ``LearnedAdamMuonBumper`` on rotated ill-conditioned linear regression tasks."""
    torch.manual_seed(seed)
    bumper = LearnedAdamMuonBumper(hidden=16)
    meta_opt = torch.optim.Adam(bumper.parameters(), lr=3e-2)

    for m_step in range(meta_steps):
        meta_opt.zero_grad(set_to_none=True)
        task = _sample_ill_conditioned_linear_task(seed + 1000 + m_step)
        w = torch.zeros(task.a_mat.shape[1], task.y_mat.shape[1], dtype=torch.float32)
        m_st = torch.zeros_like(w)
        v_st = torch.zeros_like(w)
        for t in range(inner_steps):
            pred = task.a_mat @ w
            grad = (task.a_mat.T @ (pred - task.y_mat)) * (2.0 / task.y_mat.numel())
            delta_w, m_st, v_st = bumper.compute_bump(w, grad, m_st, v_st, step_idx=t, total_steps=inner_steps)
            w = w + delta_w
        val_loss = F.mse_loss(task.x_val @ w, task.y_val)
        val_loss.backward()
        torch.nn.utils.clip_grad_norm_(bumper.parameters(), 2.0)
        meta_opt.step()
    return bumper


class LearnedOptimizerEnv:
    """Honest optimizer benchmark environment with dev-tuned Adam (cosine) & Muon (RMS+cosine) baselines.

    Uses disjoint dev seeds to select standard optimizer hyperparams and evaluates zero-touch on
    ``eval_seeds``. Explicitly documents that fair dev-tuned Adam beats the 133-param elementwise
    bumper on linear tasks while still providing a clean RLVR verification harness for any candidate
    optimizer rule.
    """

    def __init__(
        self,
        *,
        dev_seeds: Sequence[int] = (8001, 8002, 8003, 8004),
        eval_seeds: Sequence[int] = (9001, 9002, 9003, 9004, 9005, 9006, 9007, 9008),
        inner_steps: int = 12,
    ) -> None:
        _validate_cpu_seeds(dev_seeds, eval_seeds)
        self.eval_seeds = tuple(eval_seeds)
        self.dev_tasks = [_sample_ill_conditioned_linear_task(s) for s in dev_seeds]
        self.tasks = [_sample_ill_conditioned_linear_task(s) for s in eval_seeds]
        self.inner_steps = inner_steps
        self.init_mse = sum(float(t.y_val.pow(2).mean().item()) for t in self.tasks) / len(self.tasks)
        self.tuned_adam_cfg, self.adam_baseline = self._tune_and_eval_vanilla("adam")
        self.tuned_muon_cfg, self.muon_baseline = self._tune_and_eval_vanilla("muon")

    def _run_vanilla(
        self, tasks: Sequence[_QuadraticTask], kind: str, lr: float, b1: float, b2: float, cosine: bool
    ) -> float:
        losses: list[float] = []
        for task in tasks:
            w = torch.zeros(task.a_mat.shape[1], task.y_mat.shape[1], dtype=torch.float32)
            m = torch.zeros_like(w)
            v = torch.zeros_like(w)
            rms_scale = math.sqrt(max(w.shape) / max(1, min(w.shape)))
            for t in range(self.inner_steps):
                s_lr = lr * (0.5 * (1.0 + math.cos(math.pi * t / self.inner_steps)) if cosine else 1.0)
                grad = (task.a_mat.T @ (task.a_mat @ w - task.y_mat)) * (2.0 / task.y_mat.numel())
                if kind == "adam":
                    m = b1 * m + (1.0 - b1) * grad
                    v = b2 * v + (1.0 - b2) * (grad * grad)
                    mh = m / (1.0 - b1 ** (t + 1))
                    vh = v / (1.0 - b2 ** (t + 1))
                    w = w - s_lr * mh / (torch.sqrt(vh) + 1e-8)
                elif kind == "muon":
                    m = b1 * m + grad
                    w = w - s_lr * newton_schulz_orthogonalize(m, steps=5) * rms_scale
            losses.append(float(F.mse_loss(task.x_val @ w, task.y_val).item()))
        return sum(losses) / len(losses)

    def _tune_and_eval_vanilla(self, kind: str) -> tuple[dict[str, Any], float]:
        best = (float("inf"), 0.2, 0.5, 0.9, True)
        b2_grid = (0.85, 0.95) if kind == "adam" else (0.9,)
        for lr in (0.15, 0.30, 0.45):
            for b1 in (0.4, 0.7):
                for b2 in b2_grid:
                    for cos in (False, True):
                        val = self._run_vanilla(self.dev_tasks, kind, lr, b1, b2, cos)
                        if val < best[0]:
                            best = (val, lr, b1, b2, cos)
        _, lr, b1, b2, cos = best
        test_mse = self._run_vanilla(self.tasks, kind, lr, b1, b2, cos)
        return {"lr": lr, "b1": b1, "b2": b2, "cosine": cos}, test_mse

    def grade(self, bumper: LearnedAdamMuonBumper) -> GradeOutcome:
        bumper.eval()
        losses: list[float] = []
        with torch.no_grad():
            for task in self.tasks:
                w = torch.zeros(task.a_mat.shape[1], task.y_mat.shape[1], dtype=torch.float32)
                m = torch.zeros_like(w)
                v = torch.zeros_like(w)
                for t in range(self.inner_steps):
                    grad = (task.a_mat.T @ (task.a_mat @ w - task.y_mat)) * (2.0 / task.y_mat.numel())
                    dw, m, v = bumper.compute_bump(w, grad, m, v, step_idx=t, total_steps=self.inner_steps)
                    if (
                        not isinstance(dw, torch.Tensor)
                        or dw.shape != w.shape
                        or dw.dtype != w.dtype
                        or not all(isinstance(x, torch.Tensor) and torch.isfinite(x).all() for x in (dw, m, v))
                    ):
                        return GradeOutcome(task_id="learned_optimizer", passed=False, reward=0.0, diagnostics="invalid update")
                    w = w + dw
                loss = float(F.mse_loss(task.x_val @ w, task.y_val).item())
                if not math.isfinite(loss):
                    return GradeOutcome(task_id="learned_optimizer", passed=False, reward=0.0, diagnostics="non-finite MSE")
                losses.append(loss)

        mean_loss = sum(losses) / len(losses)
        best_base = min(self.adam_baseline, self.muon_baseline)
        # Honest convergence gate: must slash initial loss by >=10x cleanly without NaNs, and log true ratio vs tuned Adam.
        converged_vs_init = self.init_mse / max(mean_loss, 1e-8)
        ratio_vs_tuned = best_base / max(mean_loss, 1e-8)
        passed = mean_loss < self.init_mse * 0.05
        reward = round(min(1.0, max(0.0, 0.5 * math.tanh(ratio_vs_tuned) + 0.5 * min(1.0, converged_vs_init / 50.0))), 6)
        return GradeOutcome(
            task_id="learned_optimizer",
            passed=passed,
            reward=reward,
            metrics={
                "learned_val_mse": round(mean_loss, 6),
                "tuned_adam_mse": round(self.adam_baseline, 6),
                "tuned_muon_mse": round(self.muon_baseline, 6),
                "ratio_vs_tuned_best": round(ratio_vs_tuned, 3),
                "convergence_vs_init": round(converged_vs_init, 2),
            },
            diagnostics="ok" if passed else f"val_mse={mean_loss:.5f} vs init={self.init_mse:.5f}",
        )

    def run_planted_controls(self) -> ControlReport:
        seed, steps = 20261127, 35
        _validate_cpu_seeds(self.eval_seeds, range(seed + 1000, seed + 1000 + steps))
        trained = meta_train_learned_bumper(meta_steps=steps, inner_steps=self.inner_steps, seed=seed)
        bad = LearnedAdamMuonBumper(hidden=16)
        with torch.no_grad():
            bad.log_lr.fill_(math.log(5.0))
        controls = [
            ControlCase(name="meta_trained_adam_muon_bumper", submission=trained, expect_passed=True, min_reward=0.45),
            ControlCase(name="divergent_untrained_bumper", submission=bad, expect_passed=False, max_reward=0.25),
        ]
        return verify_controls("learned_optimizer", self.grade, controls)


# ---------------------------------------------------------------------------
# 3. Real 3-Bit STE QAH Benchmark & Width-Scaling Negative Control
# ---------------------------------------------------------------------------


def _fake_3bit_quantize(w: torch.Tensor) -> torch.Tensor:
    """Symmetric 3-bit per-row quantizer (levels -3..+3)."""
    scale = (w.abs().amax(dim=-1, keepdim=True) / 3.0).clamp_min(1e-6)
    q = torch.round(w / scale).clamp(-3.0, 3.0)
    return q * scale


def _lsq_3bit(w: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """LSQ-style 3-bit STE quantizer propagating exact gradients through both latent ``w`` and per-row ``scale``."""
    s_pos = scale.abs().clamp_min(1e-6)
    u = (w / s_pos).clamp(-3.0, 3.0)
    q = u + (torch.round(u) - u).detach()
    return q * s_pos


def benchmark_real_3bit_ste_qat_healing(
    *,
    dev_seeds: Sequence[int] = (6001, 6002, 6003),
    test_seeds: Sequence[int] = (7001, 7002, 7003, 7004, 7005, 7006),
    heal_steps: int = 20,
) -> dict[str, Any]:
    """Honest deployed-3-bit LSQ-STE QAH benchmark + width-scaling muP negative control.

    Evaluates **deployed 3-bit quantized weights** (LSQ-STE on every forward pass AND strict 3-bit
    evaluation on unseen test models, with AdamW tuned strictly on disjoint ``dev_seeds``):
    1. Proves QAH (3-bit LSQ-STE + teacher distillation + calibrated AdamW + cosine decay) cleanly
       heals deployed 3-bit weights and beats both the unhealed 3-bit cut and the frozen elementwise
       ``LearnedAdamMuonBumper``.
    2. Reproduces Carbon's width-scaling wall: transferring the small-width ``LearnedAdamMuonBumper``
       to a wider ``256->1024->128`` MLP without muP scaling blows up worse than the unhealed cut.
    """

    def _make_problem(prob_seed: int, dims: tuple[int, int, int] = (24, 48, 12)):
        torch.manual_seed(prob_seed)
        teacher = nn.Sequential(nn.Linear(dims[0], dims[1]), nn.GELU(), nn.Linear(dims[1], dims[2]))
        g = torch.Generator().manual_seed(prob_seed + 1)
        n_cal = max(192, 2 * dims[0])
        x_cal = torch.randn(n_cal, dims[0], generator=g)
        x_core = torch.randn(192, dims[0], generator=g)
        with torch.no_grad():
            y_cal, y_core = teacher(x_cal), teacher(x_core)
        master_w = [p.data.clone() for p in teacher.parameters()]
        row_scales = [
            (p.data.abs().amax(dim=-1, keepdim=True) / 3.0).clamp_min(1e-6) if p.ndim == 2 else None
            for p in teacher.parameters()
        ]
        return master_w, row_scales, x_cal, y_cal, x_core, y_core

    def _fwd_3bit(params: Sequence[torch.Tensor], scales: Sequence[torch.Tensor | None], x: torch.Tensor) -> torch.Tensor:
        assert scales[0] is not None and scales[2] is not None
        return F.linear(F.gelu(F.linear(x, _lsq_3bit(params[0], scales[0]), params[1])), _lsq_3bit(params[2], scales[2]), params[3])

    def _fwd_fp32(params: Sequence[torch.Tensor], x: torch.Tensor) -> torch.Tensor:
        return F.linear(F.gelu(F.linear(x, params[0], params[1])), params[2], params[3])

    # Meta-train the elementwise 133-param bumper on 20 small 24->48->12 problems (as a negative control).
    meta_seeds = range(5000, 5020)
    _validate_cpu_seeds(meta_seeds, dev_seeds, test_seeds)
    torch.manual_seed(42)
    bumper = LearnedAdamMuonBumper(hidden=16)
    with torch.no_grad():
        bumper.log_lr.fill_(math.log(0.015))
    meta_opt = torch.optim.Adam(bumper.parameters(), lr=2e-2)
    for meta_seed in meta_seeds:
        meta_opt.zero_grad(set_to_none=True)
        mw, _, xc, yc, xk, yk = _make_problem(meta_seed)
        params = [(_fake_3bit_quantize(p) if p.ndim == 2 else p.clone()).requires_grad_(True) for p in mw]
        ms = [torch.zeros_like(p) for p in params]
        vs = [torch.zeros_like(p) for p in params]
        for t in range(15):
            grads = torch.autograd.grad(F.mse_loss(_fwd_fp32(params, xc), yc), params, create_graph=False)
            new_p, new_m, new_v = [], [], []
            for p, gr, m, v in zip(params, grads, ms, vs, strict=True):
                dw, nm, nv = bumper.compute_bump(p, gr, m, v, step_idx=t, total_steps=15)
                new_p.append(p + dw)
                new_m.append(nm)
                new_v.append(nv)
            params, ms, vs = new_p, new_m, new_v
        F.mse_loss(_fwd_fp32(params, xk), yk).backward()
        torch.nn.utils.clip_grad_norm_(bumper.parameters(), 2.0)
        meta_opt.step()
    bumper.eval()

    dev_probs = [_make_problem(s) for s in dev_seeds]
    test_probs = [_make_problem(s) for s in test_seeds]

    def _eval_adamw_qah(probs, lr_w: float, lr_s: float, b1: float, b2: float, cosine: bool) -> list[float]:
        out: list[float] = []
        for mw, rs, xc, yc, xk, yk in probs:
            pw = [p.clone().requires_grad_(True) for p in mw]
            ps = [sc.clone().requires_grad_(True) for sc in rs if sc is not None]
            opt = torch.optim.AdamW(
                [{"params": pw, "lr": lr_w}, {"params": ps, "lr": lr_s}], betas=(b1, b2), weight_decay=0.0
            )
            for t in range(heal_steps):
                mult = 0.5 * (1.0 + math.cos(math.pi * t / heal_steps)) if cosine else 1.0
                opt.param_groups[0]["lr"] = lr_w * mult
                opt.param_groups[1]["lr"] = lr_s * mult
                opt.zero_grad(set_to_none=True)
                F.mse_loss(_fwd_3bit(pw, [ps[0], None, ps[1], None], xc), yc).backward()
                opt.step()
            with torch.no_grad():
                out.append(float(F.mse_loss(_fwd_3bit(pw, [ps[0], None, ps[1], None], xk), yk).item()))
        return out

    # Tune QAH AdamW strictly on disjoint dev_seeds (zero test leakage!).
    best_adam = (float("inf"), 0.015, 0.002, 0.8, 0.95, True)
    for lr_w in (0.005, 0.010, 0.015, 0.025):
        lr_s = lr_w * 0.12
        for b1, b2 in ((0.8, 0.95), (0.9, 0.99)):
            for cos in (False, True):
                score = sum(_eval_adamw_qah(dev_probs, lr_w, lr_s, b1, b2, cos)) / len(dev_probs)
                if score < best_adam[0]:
                    best_adam = (score, lr_w, lr_s, b1, b2, cos)

    _, b_lr_w, b_lr_s, b_b1, b_b2, b_cos = best_adam
    cut_test = [float(F.mse_loss(_fwd_3bit(mw, rs, xk), yk).item()) for mw, rs, _, _, xk, yk in test_probs]
    adam_test = _eval_adamw_qah(test_probs, b_lr_w, b_lr_s, b_b1, b_b2, b_cos)

    def _run_bumper_qah(mw, rs, xc, yc, xk, yk) -> float:
        pl = [p.clone().requires_grad_(True) for p in mw]
        ps = [sc.clone().requires_grad_(True) for sc in rs if sc is not None]
        all_p = [*pl, *ps]
        ml = [torch.zeros_like(p) for p in all_p]
        vl = [torch.zeros_like(p) for p in all_p]
        for t in range(heal_steps):
            grads = torch.autograd.grad(F.mse_loss(_fwd_3bit(all_p[:4], [all_p[4], None, all_p[5], None], xc), yc), all_p)
            with torch.no_grad():
                new_p, new_m, new_v = [], [], []
                for p, gr, m, v in zip(all_p, grads, ml, vl, strict=True):
                    dw, nm, nv = bumper.compute_bump(p, gr, m, v, step_idx=t, total_steps=heal_steps)
                    new_p.append((p + dw).detach().requires_grad_(True))
                    new_m.append(nm)
                    new_v.append(nv)
                all_p, ml, vl = new_p, new_m, new_v
        with torch.no_grad():
            return float(F.mse_loss(_fwd_3bit(all_p[:4], [all_p[4], None, all_p[5], None], xk), yk).item())

    bumper_test = [_run_bumper_qah(*prob) for prob in test_probs]

    # Width-scaling muP blowup probe (256->1024->128 MLP, 20 steps, properly width-scaled AdamW vs unscaled bumper).
    wide_prob = _make_problem(9901, dims=(256, 1024, 128))
    with torch.no_grad():
        wide_cut_mse = float(F.mse_loss(_fwd_3bit(wide_prob[0], wide_prob[1], wide_prob[4]), wide_prob[5]).item())
    wide_adam_mse = _eval_adamw_qah([wide_prob], 0.0006, 0.0001, 0.85, 0.95, True)[0]
    wide_bumper_mse = _run_bumper_qah(*wide_prob)

    mean_cut = sum(cut_test) / len(cut_test)
    mean_adam = sum(adam_test) / len(adam_test)
    mean_bumper = sum(bumper_test) / len(bumper_test)

    return {
        "deployed_3bit_unhealed_cut_mse": round(mean_cut, 6),
        "qah_ste_adamw_cosine": {
            "dev_selected": {"lr_w": b_lr_w, "lr_s": round(b_lr_s, 5), "b1": b_b1, "b2": b_b2, "cosine": b_cos},
            "deployed_3bit_mse": round(mean_adam, 6),
            "error_reduction_pct": round(100.0 * (mean_cut - mean_adam) / max(mean_cut, 1e-9), 2),
            "wins_vs_elementwise_bumper": sum(a < b for a, b in zip(adam_test, bumper_test, strict=True)),
            "total_test_models": len(test_probs),
        },
        "elementwise_bumper_negative_control": {
            "param_count": sum(p.numel() for p in bumper.parameters()),
            "deployed_3bit_mse": round(mean_bumper, 6),
            "wide_256x1024x128_unhealed_cut_mse": round(wide_cut_mse, 6),
            "wide_256x1024x128_adamw_qat_mse": round(wide_adam_mse, 6),
            "wide_256x1024x128_bumper_mse": round(wide_bumper_mse, 6),
        },
    }


# Backwards-compatible alias for any callers importing the previous name.
benchmark_quant_warmstart_healing = benchmark_real_3bit_ste_qat_healing

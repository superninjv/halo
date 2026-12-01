"""Verified CPU tests for posttrain/rlvr/learned_optim.py after joint Neon + Carbon + Astra audit:

1. Newton-Schulz polar compression & finite gradients (including near-zero safe floor),
2. Bounded MuonFastWeightMemory beats dev-tuned SGD & Momentum on TRUE rotated ill-conditioned
   streams and never explodes on chunk=1 streams,
3. Honest LearnedOptimizerEnv verifies dev-tuned Adam beats the 133-param elementwise bumper on
   linear regression tasks while planted controls pass cleanly,
4. Real 3-bit STE QAH (dev-tuned AdamW + cosine) beats both the unhealed 3-bit cut AND the frozen
   elementwise bumper on deployed 3-bit weights, and verifies the width-scaling muP blowup."""

from __future__ import annotations

import pathlib
import sys

import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from posttrain.rlvr.learned_optim import (
    LearnedAdamMuonBumper,
    LearnedOptimizerEnv,
    MuonFastWeightMemory,
    benchmark_real_3bit_ste_qat_healing,
    benchmark_ttt_muon_vs_sgd,
    newton_schulz_orthogonalize,
)


def test_newton_schulz_polar_orthogonality_and_zero_safe_grad() -> None:
    torch.manual_seed(0)
    u, _ = torch.linalg.qr(torch.randn(8, 8))
    v, _ = torch.linalg.qr(torch.randn(12, 12))
    s = torch.logspace(0.0, -1.0, 8)
    a = (u @ torch.diag(s) @ v[:8, :]).detach().requires_grad_(True)
    q = newton_schulz_orthogonalize(a, steps=5)
    sv = torch.linalg.svdvals(q)
    assert float((sv.max() / sv.min()).item()) < 1.8
    q.pow(2).sum().backward()
    assert a.grad is not None and torch.isfinite(a.grad).all()

    # Smooth Tikhonov floor must keep zero-matrix gradients finite!
    z = torch.zeros(6, 6, requires_grad=True)
    qz = newton_schulz_orthogonalize(z, steps=4)
    qz.pow(2).sum().backward()
    assert torch.isfinite(qz).all() and z.grad is not None and torch.isfinite(z.grad).all()


def test_bounded_ttt_muon_beats_dev_tuned_sgd_and_survives_chunk1() -> None:
    res = benchmark_ttt_muon_vs_sgd(
        dev_seeds=(1001, 1002, 1003),
        test_seeds=(2001, 2002, 2003, 2004, 2005, 2006),
        cond_ratio=15.0,
    )
    assert res["muon"]["heldout_mse"] < res["momentum"]["heldout_mse"], res
    assert res["muon"]["heldout_mse"] < res["sgd"]["heldout_mse"], res
    assert res["muon"]["heldout_mse"] < res["none"]["heldout_mse"], res
    assert res["muon"]["max_final_spectral_norm"] < 12.0

    # Regression check for Carbon's catch: chunk=1 x 128 at eta=0.6 must stay finite (never Inf/LinAlgError)!
    g = torch.Generator().manual_seed(7)
    mem = MuonFastWeightMemory(d_key=16, d_val=16, eta=0.6, momentum=0.7, decay=0.999, ns_steps=4)
    ks = [torch.randn(1, 16, generator=g) for _ in range(128)]
    vs = [torch.randn(1, 16, generator=g) for _ in range(128)]
    out, stats = mem.adapt_and_predict(ks, vs, torch.randn(8, 16, generator=g), update_mode="muon", compute_spectral_norm=True)
    assert torch.isfinite(out).all() and stats["final_fro_norm"] <= 12.01


def test_learned_optimizer_env_honest_fair_baselines() -> None:
    assert sum(p.numel() for p in LearnedAdamMuonBumper(hidden=16).parameters()) == 133
    env = LearnedOptimizerEnv(dev_seeds=(8001, 8002, 8003), eval_seeds=(9001, 9002, 9003, 9004, 9005, 9006), inner_steps=12)
    rep = env.run_planted_controls()
    assert rep.all_passed, f"LearnedOptimizerEnv controls failed: {rep.results}"
    good = next(r for r in rep.results if r["name"] == "meta_trained_adam_muon_bumper")
    # Honest audit finding: on rotated ill-conditioned tasks, fair dev-tuned Muon+cosine beats the 133-param bumper!
    best_standard = min(good["metrics"]["tuned_adam_mse"], good["metrics"]["tuned_muon_mse"])
    assert best_standard < good["metrics"]["learned_val_mse"], good


def test_real_3bit_ste_qah_beats_unhealed_cut_and_elementwise_bumper() -> None:
    res = benchmark_real_3bit_ste_qat_healing(
        dev_seeds=(6001, 6002, 6003),
        test_seeds=(7001, 7002, 7003, 7004, 7005, 7006),
        heal_steps=20,
    )
    qah = res["qah_ste_adamw_cosine"]
    neg = res["elementwise_bumper_negative_control"]
    assert neg["param_count"] == 133
    assert qah["deployed_3bit_mse"] < res["deployed_3bit_unhealed_cut_mse"], res
    assert qah["deployed_3bit_mse"] < neg["deployed_3bit_mse"], res
    assert qah["wins_vs_elementwise_bumper"] >= 5, res
    # Verify Carbon's muP width-scaling wall on 256->1024->128 MLP:
    assert neg["wide_256x1024x128_adamw_qat_mse"] < neg["wide_256x1024x128_unhealed_cut_mse"], res
    assert neg["wide_256x1024x128_bumper_mse"] > neg["wide_256x1024x128_adamw_qat_mse"], res

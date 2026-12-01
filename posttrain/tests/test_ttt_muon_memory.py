"""CPU verification of Slow-Weight + Fast-Copy + Plasticity Large-Chunk TTT-Muon (LaCT)."""

from __future__ import annotations

import pathlib
import sys

import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from posttrain.rlvr.ttt_muon_memory import (
    TTTMuonMemoryEnv,
    benchmark_nonlinear_drifting_ttt,
    make_rotated_cov_factor,
    meta_train_slow_fast_plasticity,
)


def test_rotated_covariance_actually_has_off_diagonal_structure() -> None:
    """Guard against the z @ (U @ diag(s)) bug: rotated covariance must have strong off-diagonal energy."""
    g = torch.Generator().manual_seed(7)
    r = make_rotated_cov_factor(16, cond_ratio=15.0, generator=g)
    cov = r.T @ r
    off_diag = (cov - torch.diag(torch.diag(cov))).abs().max().item()
    assert off_diag > 1.0, f"Expected rotated off-diagonal covariance > 1.0, got {off_diag:.4f}"


def test_nonlinear_drifting_ttt_muon_beats_non_ttt_and_sgd() -> None:
    res = benchmark_nonlinear_drifting_ttt(
        dev_seeds=(101, 102, 103),
        test_seeds=(201, 202, 203, 204, 205, 206),
    )
    muon_mse = res["muon"]["test_mean_mse"]
    assert muon_mse < res["frozen"]["test_mean_mse"], f"Expected Muon TTT < frozen: {res}"
    assert muon_mse < res["linear_streaming_ridge"]["test_mean_mse"], f"Expected Muon TTT < linear ridge: {res}"
    assert muon_mse < res["sgd"]["test_mean_mse"], f"Expected Muon TTT < dev-tuned SGD: {res}"
    assert muon_mse < res["momentum"]["test_mean_mse"], f"Expected Muon TTT < dev-tuned momentum: {res}"
    assert res["muon_win_counts"]["vs_linear_ridge"] == 6
    assert res["muon_win_counts"]["vs_frozen"] == 6


def test_outer_loop_meta_training_slow_weights_and_plasticity() -> None:
    res = meta_train_slow_fast_plasticity(meta_steps=25)
    assert res["meta_trained_slow_plus_fast_muon_mse"] < res["meta_trained_slow_only_frozen_mse"], res
    assert res["meta_trained_slow_plus_fast_muon_mse"] < res["untrained_muon_ttt_mse"], res


def test_ttt_muon_memory_env_planted_controls() -> None:
    rep = TTTMuonMemoryEnv().run_planted_controls()
    assert rep.all_passed, f"TTTMuonMemoryEnv controls failed: {rep.results}"


def test_frontier_halo_yaml_configs_parse_cleanly() -> None:
    """Verify both Frontier 1 (Online SDPG RLVR) and Frontier 2 (QAH Teacher Distill) YAMLs pass Halo config validation."""
    from trl import GRPOConfig

    from halo.configs.distillation import TeacherDistillationConfig, TeacherDistillScriptArguments
    from halo.configs.grpo_online import OnlineGRPOScriptArguments
    from halo.configs.parallelism_arguments import ParallelismArguments
    from halo.configs.parser import HaloArgumentParser, _load_yaml
    from halo.configs.script_arguments import ModelArguments

    sdpg_yaml = str(REPO_ROOT / "posttrain/configs/synhalo1_online_sdpg_rlvr.yaml")
    s_args, g_cfg, m_cfg, p_cfg = HaloArgumentParser(
        (OnlineGRPOScriptArguments, GRPOConfig, ModelArguments, ParallelismArguments)
    ).parse_dict({**_load_yaml(sdpg_yaml), "use_cpu": True, "bf16": False})
    assert s_args.use_sdpg is True
    assert s_args.sdpg_loss == "reverse_kl"
    assert g_cfg.loss_type == "dapo"
    assert s_args.drop_degenerate_groups is True
    assert m_cfg.model_name_or_path and p_cfg.bf16_optimizer is True

    qah_yaml = str(REPO_ROOT / "posttrain/configs/synhalo1_qah_teacher_distill.yaml")
    t_args, t_cfg, tm_cfg, tp_cfg = HaloArgumentParser(
        (TeacherDistillScriptArguments, TeacherDistillationConfig, ModelArguments, ParallelismArguments)
    ).parse_dict({**_load_yaml(qah_yaml), "use_cpu": True, "bf16": False})
    assert t_args.teacher_model == tm_cfg.model_name_or_path
    assert t_cfg.distill_loss == "kl_divergence"
    assert t_cfg.distill_alpha == 1.0
    assert t_cfg.use_chunked_distillation_loss is True
    assert tp_cfg.lowp_precision == "fp4" and tp_cfg.bf16_optimizer is True

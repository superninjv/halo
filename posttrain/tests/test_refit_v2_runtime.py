# SPDX-License-Identifier: FSL-1.1-ALv2
"""Comprehensive CPU unit tests for the standalone RTX PRO 6000 fresh-fit runtime (`refit_v2`)."""

from __future__ import annotations

import inspect
import json
import math
import os
import shutil
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

TRELLIS_DIR = Path(__file__).resolve().parent.parent / "trellis"
EXCISION_DIR = Path(__file__).resolve().parent.parent / "excision"
for _p in (str(TRELLIS_DIR), str(EXCISION_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import refit_public_v945_sculpted as sc_mod  # noqa: E402
import refit_v2_rtxpro6000 as rv2  # noqa: E402
from cut import exact_rd, fast_bf16, fit, fit_dense, fit_joint_scales, statistics  # noqa: E402
from cut import trellis as trellis_code  # noqa: E402
from cut.score import assistant_target_mask  # noqa: E402
from reference.config import TextConfig  # noqa: E402


def _tiny_cfg() -> TextConfig:
    return TextConfig(
        hidden_size=32,
        num_layers=1,
        vocabulary_size=64,
        unpadded_vocabulary_size=64,
        query_heads=2,
        key_value_heads=1,
        head_size=16,
        relative_state_size=8,
        relative_extent=16,
        sliding_window=16,
        log_scaling_floor=16,
        log_scaling_alpha=0.1,
        rms_norm_epsilon=1e-6,
        query_key_clip=10.0,
        relative_clip=10.0,
        key_value_convolution_taps=4,
        final_logit_cap=30.0,
        layers_per_block=1,
        experts=2,
        experts_per_token=1,
        expert_intermediate_size=16,
        gate_cap=10.0,
        up_cap=10.0,
        route_scale=1.0,
        loop_start=0,
        loop_end=0,
        loop_passes=1,
        loop_gate_rank=8,
        sliding_layers=frozenset(),
        end_of_sequence_token=0,
    )


def test_mtp_union_counts_and_packed_v2_safe_merge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(7)
    num_experts = 16
    topk = 4
    doc_lengths = [7, 5, 2]
    doc_starts = [0, 7, 12]
    total_t = sum(doc_lengths)

    chosen = torch.stack([torch.randperm(num_experts)[:topk] for _ in range(total_t)], dim=0)
    flat = chosen.reshape(-1)
    perm = torch.argsort(flat, stable=True).to(torch.int32)
    exp_ids = flat[perm.long()].to(torch.int64)

    union_acc = {k: torch.zeros(num_experts, dtype=torch.float64) for k in (2, 3, 4)}
    fast_bf16.accumulate_mtp_union_counts(perm, exp_ids, topk, num_experts, doc_starts, doc_lengths, union_acc)

    for k in (2, 3, 4):
        expected = torch.zeros(num_experts, dtype=torch.float64)
        for ds, dl in zip(doc_starts, doc_lengths, strict=True):
            for w in range(dl // k):
                uniq = chosen[ds + w * k : ds + (w + 1) * k].unique()
                expected[uniq] += 1.0
        assert torch.equal(union_acc[k], expected), f"mismatch for K={k}"

    # Test packed_moments_v2 merge: complete v2 schema + concrete shape/dtype + receipt preservation + fail-closed checks!
    monkeypatch.setenv("INKLING_CUT_CACHE", str(tmp_path))
    s_root = tmp_path / "statistics"

    def _make_part(
        name: str,
        toks: int,
        ub2: int,
        val: float,
        *,
        fmt: str = "packed_moments_v2",
        ub: dict[str, int] | None = None,
        receipt: dict | None = None,
        with_receipt_files: bool = True,
        gu_cols: int = 10,
        dn_cols: int = 3,
        tok_dtype: torch.dtype = torch.float64,
        ckpt_sha: str = "e" * 64,
    ) -> Path:
        d = s_root / name
        d.mkdir(parents=True)
        m_tensors: dict[str, torch.Tensor] = {
            "gate_up_triu": torch.ones((2, gu_cols), dtype=torch.float32) * val,
            "down_triu": torch.ones((2, dn_cols), dtype=torch.float32) * val,
            "tokens": torch.tensor([val, val + 1.0], dtype=tok_dtype),
            "weight": torch.tensor([val, val], dtype=torch.float64),
            "weight_squared": torch.tensor([val, val], dtype=torch.float64),
        }
        ub_map = ub if ub is not None else {"2": ub2, "3": 20, "4": 10}
        for k_s in ub_map:
            m_tensors[f"union_k{k_s}"] = torch.tensor([1.0, 1.0], dtype=torch.float64)
        save_file(m_tensors, d / "layer00.moments.safetensors")
        save_file(
            {k: torch.ones((4, 4), dtype=torch.float64) * val for k in ("query", "key", "value", "output")},
            d / "layer00.attention.safetensors",
        )
        save_file({"final": torch.ones((4, 4), dtype=torch.float64) * val}, d / "final.safetensors")
        mf: dict = {
            "format": fmt,
            "dense_only": False,
            "yaqa_weighted": False,
            "num_layers": 1,
            "num_experts": 2,
            "intermediate_size": 2,
            "tokens": toks,
            "documents": 2,
            "text_sha256": "a" * 64,
            "checkpoint_sha256": ckpt_sha,
            "config_sha256": "c" * 64,
            "checkpoint_size": 12345,
            "settings": {"round_to_bfloat16": True},
            "cut": [],
        }
        if ub_map:
            mf["union_batches"] = ub_map
        (d / "manifest.json").write_text(json.dumps(mf))
        if receipt is not None:
            rec_out = dict(receipt)
            if with_receipt_files:
                rec_out["files_sha256"] = {
                    fn: rv2.rp.sha256_file(d / fn)
                    for fn in ("layer00.moments.safetensors", "layer00.attention.safetensors", "final.safetensors", "manifest.json")
                }
            (d / "STATS_RECEIPT.json").write_text(json.dumps(rec_out))
        return d

    base_rec = {"schema": "public_stats_receipt.v2", "run_id": "fit123", "checkpoint_sha256": "e" * 64}
    _make_part("p1", 100, 40, 2.0, receipt=base_rec)
    _make_part("p2", 150, 60, 3.0, receipt=base_rec)
    bad = _make_part("p_bad", 50, 10, 1.0, fmt="packed_moments_v1", ub={}, receipt=base_rec)

    # 1. Format mismatch fails closed and leaves sources intact.
    with pytest.raises(SystemExit, match="incompatible"):
        statistics.merge("merged_bad", ["p1", "p_bad"])
    assert (s_root / "p1" / "layer00.moments.safetensors").is_file()
    assert (bad / "layer00.moments.safetensors").is_file()

    # 2. Both parts omitting required K=3/4 widths MUST fail!
    _make_part("p_no34_a", 100, 40, 1.0, ub={"2": 40})
    _make_part("p_no34_b", 100, 40, 2.0, ub={"2": 40})
    with pytest.raises(SystemExit, match="missing required union_batches widths"):
        statistics.merge("merged_no34", ["p_no34_a", "p_no34_b"])

    # 3. Both parts having wrong gate_up_triu width, wrong down_triu width, or wrong tokens dtype MUST fail!
    _make_part("p_badshape_a", 100, 40, 1.0, gu_cols=6)
    _make_part("p_badshape_b", 100, 40, 2.0, gu_cols=6)
    with pytest.raises(SystemExit, match="gate_up_triu width"):
        statistics.merge("merged_badshape", ["p_badshape_a", "p_badshape_b"])
    _make_part("p_baddn_a", 100, 40, 1.0, dn_cols=6)
    _make_part("p_baddn_b", 100, 40, 2.0, dn_cols=6)
    with pytest.raises(SystemExit, match="down_triu width"):
        statistics.merge("merged_baddn", ["p_baddn_a", "p_baddn_b"])
    _make_part("p_baddt_a", 100, 40, 1.0, tok_dtype=torch.float32)
    _make_part("p_baddt_b", 100, 40, 2.0, tok_dtype=torch.float32)
    with pytest.raises(SystemExit, match="invalid moment scalar tensor"):
        statistics.merge("merged_baddt", ["p_baddt_a", "p_baddt_b"])

    # 4. Receipt provenance mismatch, missing files_sha256, tampered source file, or mixing receipted/unreceipted MUST fail!
    _make_part("p_diffckpt", 100, 40, 1.0, receipt={**base_rec, "checkpoint_sha256": "9" * 64}, ckpt_sha="9" * 64)
    with pytest.raises(SystemExit, match="provenance mismatch"):
        statistics.merge("merged_diffckpt", ["p1", "p_diffckpt"])
    _make_part("p_norec", 100, 40, 1.0, receipt=None)
    with pytest.raises(SystemExit, match="mixing parts with and without STATS_RECEIPT"):
        statistics.merge("merged_mixrec", ["p1", "p_norec"])
    _make_part("p_nofmap", 100, 40, 1.0, receipt=base_rec, with_receipt_files=False)
    with pytest.raises(SystemExit, match="missing files_sha256"):
        statistics.merge("merged_nofmap", ["p1", "p_nofmap"])
    p_tamp = _make_part("p_tampered", 100, 40, 1.0, receipt=base_rec)
    save_file({"final": torch.ones((4, 4), dtype=torch.float64) * 99.0}, p_tamp / "final.safetensors")
    with pytest.raises(SystemExit, match="live SHA-256 mismatch"):
        statistics.merge("merged_tampered", ["p1", "p_tampered"])

    # 4b. Unreceipted manifests missing checkpoint_sha256/config_sha256 MUST NOT pass None==None equality!
    p_nohash_a = _make_part("p_nohash_a", 100, 40, 1.0, receipt=None)
    p_nohash_b = _make_part("p_nohash_b", 100, 40, 2.0, receipt=None)
    for d_nh in (p_nohash_a, p_nohash_b):
        mf_nh = json.loads((d_nh / "manifest.json").read_text())
        mf_nh.pop("checkpoint_sha256", None)
        (d_nh / "manifest.json").write_text(json.dumps(mf_nh))
    with pytest.raises(SystemExit, match="missing valid 64-hex checkpoint_sha256/config_sha256"):
        statistics.merge("merged_nohash", ["p_nohash_a", "p_nohash_b"])

    # 4c. Receipt checkpoint_sha256 disagreeing with manifest checkpoint_sha256 MUST fail!
    _make_part("p_disagree", 100, 40, 1.0, receipt={**base_rec, "checkpoint_sha256": "1" * 64})
    _make_part("p_disagree_2", 100, 40, 2.0, receipt={**base_rec, "checkpoint_sha256": "1" * 64})
    with pytest.raises(SystemExit, match="disagrees with manifest checkpoint_sha256"):
        statistics.merge("merged_disagree", ["p_disagree", "p_disagree_2"])

    # 5. Happy path merge commits completely, issues a verified destination STATS_RECEIPT.json, and retires sources.
    statistics.merge("merged_ok", ["p1", "p2"])
    m_dir = s_root / "merged_ok"
    m_rec_p = m_dir / "STATS_RECEIPT.json"
    assert m_rec_p.is_file()
    m_rec = json.loads(m_rec_p.read_text())
    assert m_rec["run_id"] == "fit123"
    assert m_rec["checkpoint_sha256"] == "e" * 64
    assert m_rec["tokens"] == 250
    assert "manifest.json" in m_rec["files_sha256"]
    assert m_rec["files_sha256"]["layer00.moments.safetensors"] == rv2.rp.sha256_file(m_dir / "layer00.moments.safetensors")
    m_mf = json.loads((m_dir / "manifest.json").read_text())
    assert m_mf["tokens"] == 250
    assert m_mf["union_batches"]["2"] == 100
    assert torch.equal(load_file(m_dir / "layer00.moments.safetensors")["tokens"], torch.tensor([5.0, 7.0], dtype=torch.float64))
    assert not (s_root / "p1").exists()
    assert not (s_root / "p2").exists()


def test_exact_mckp_solves_astra_counterexample_and_bandwidth_tradeoff() -> None:
    # 1. Astra's exact 2-item counterexample with 1:2 down/gate-up step ratio!
    d_ce = torch.tensor([[3.0, 0.0], [5.0, 0.0]], dtype=torch.float64)
    s_ce = torch.tensor([[2.0, 3.0], [4.0, 6.0]], dtype=torch.float64)
    r_ce = s_ce.clone()
    ch_ce, used_s_ce, _, info_ce = exact_rd.solve_discrete_lagrangian(
        d_ce, s_ce, r_ce, budget_bytes=8.0, bw_tradeoff_beta=0.0, return_info=True
    )
    assert ch_ce.tolist() == [0, 1], f"Failed Astra counterexample: got {ch_ce.tolist()}"
    assert used_s_ce == 8.0
    assert float(d_ce[torch.arange(2), ch_ce].sum().item()) == 3.0
    assert info_ce["exact_dp"] is True

    # 2. Exact lam=0 lexicographic tie-breaking: tiny genuine distortion diff 1e-20 must NOT be flipped by W!
    d_tiny = torch.tensor([[1e-20, 0.0]], dtype=torch.float64)
    s_tiny = torch.tensor([[1.0, 100.0]], dtype=torch.float64)
    ch_tiny, _, _ = exact_rd.solve_discrete_lagrangian(d_tiny, s_tiny, s_tiny, budget_bytes=200.0, bw_tradeoff_beta=0.0)
    assert ch_tiny.tolist() == [1], "True distortion improvement of 1e-20 must beat smaller W at lam=0"

    # 3. Non-convex dip, sparse disallowed inf mask, and bandwidth tradeoff.
    torch.manual_seed(11)
    n_l, n_e = 4, 8
    s = torch.zeros((n_l, 2, n_e, 4), dtype=torch.float64)
    r = torch.zeros((n_l, 2, n_e, 4), dtype=torch.float64)
    d = torch.zeros((n_l, 2, n_e, 4), dtype=torch.float64)
    rates = torch.linspace(0.05, 0.80, n_e, dtype=torch.float64)[None, :].expand(n_l, n_e)
    for li in range(n_l):
        for p in range(2):
            unit = 2.0 if p == 0 else 1.0
            for e in range(n_e):
                for bi, b in enumerate((2, 3, 4, 5)):
                    bytes_b = unit * b * 1e6
                    s[li, p, e, bi] = bytes_b
                    r[li, p, e, bi] = rates[li, e] * bytes_b
                    d[li, p, e, bi] = (1.0 + 0.3 * li) * (4.0 ** (3 - b))
    d[0, 0, 0, 1] = d[0, 0, 0, 0] * 0.99
    d[1, 1, 2, 2] = float("inf")

    min_s = float(s[..., 0].sum().item())
    max_s = float(s[..., 3].sum().item())
    budget = 0.55 * min_s + 0.45 * max_s

    ch0, used_s0, used_r0, info0 = exact_rd.solve_discrete_lagrangian(
        d, s, r, budget, bw_tradeoff_beta=0.0, storage_unit_bytes=1e6, return_info=True
    )
    ch1, used_s1, used_r1, info1 = exact_rd.solve_discrete_lagrangian(
        d, s, r, budget, bw_tradeoff_beta=10.0, storage_unit_bytes=1e6, return_info=True
    )
    assert info0["exact_dp"] is True and info1["exact_dp"] is True
    assert used_s0 <= budget + 1e-6 and used_s1 <= budget + 1e-6
    assert int(ch0[1, 1, 2].item()) != 2 and int(ch1[1, 1, 2].item()) != 2
    assert used_r1 < used_r0

    # Input validation rejects negative beta.
    with pytest.raises(ValueError, match="bw_tradeoff_beta"):
        exact_rd.solve_discrete_lagrangian(d, s, r, budget, bw_tradeoff_beta=-1.0)

    # Report-only native NVFP4 pricing uses supplied storage_tcq directly.
    pricing = exact_rd._price_native_nvfp4_candidate(
        d, s, r, budget, bw_tradeoff_beta=2.0, num_nvfp4_layers=2, gu_elems=16_000_000, dn_elems=8_000_000, rows_gu=0, rows_dn=0
    )
    assert pricing["report_only_hypothetical"] is True
    assert pricing["selected_native_matrices"] > 0
    assert pricing["with_native_kl_proxy"] <= pricing["tcq_only_kl_proxy"]


def test_polish_trellis_choices_full_h_blocked_monotone_and_fixed_path() -> None:
    torch.manual_seed(42)
    levels = torch.linspace(-2.5, 2.5, 1 << 4)
    tbl = trellis_code.starting_table(levels, state_bits=4)
    tr = trellis_code.Trellis(tbl)

    # Use ncols=96 (> block_cols=64) to exercise multi-block GEMM gradient updates!
    n_exp, nrows, ncols = 2, 16, 96
    a = torch.randn(n_exp, ncols, ncols)
    moments = torch.bmm(a.transpose(1, 2), a) + 0.05 * torch.eye(ncols).unsqueeze(0)
    targets = torch.randn(n_exp, nrows, ncols)

    wins_list, ch_list = [], []
    for e in range(n_exp):
        w_e, c_e = tr.search(targets[e])
        wins_list.append(w_e)
        ch_list.append(c_e)
    wins = torch.stack(wins_list, dim=0)
    ch_init = torch.stack(ch_list, dim=0)

    wins_before = wins.clone()
    ch_new, flips, c_before, c_after = fit.polish_trellis_choices_full_h(tr, targets, wins, ch_init, moments, max_passes=2)

    assert torch.equal(wins, wins_before)
    assert flips > 0
    assert c_after < c_before
    for e in range(n_exp):
        old_c = fit.cost_of(targets[e], tr.values(wins[e], ch_init[e]), moments[e]).item()
        new_c = fit.cost_of(targets[e], tr.values(wins[e], ch_new[e]), moments[e]).item()
        assert new_c <= old_c + 1e-6


def test_refine_dense_group_scales_h_and_5bit_pack_roundtrip() -> None:
    torch.manual_seed(13)
    nrows, ncols, group = 32, 64, 32
    a = torch.randn(ncols, ncols)
    moments = a.T @ a + 0.05 * torch.eye(ncols)
    w = torch.randn(nrows, ncols) * 0.5
    w[0, :group] = 0.0

    nums, sc_full, _pdb, _fdb = fit_dense.fit_matrix(w, moments, bits=5, group=group, clip=True)
    sc_compact = sc_full[:, ::group].half().contiguous()
    sc_noisy = (sc_compact.float() * 1.08).half()
    sc_ref, n_imp, c_bef, c_aft = fit_dense.refine_dense_group_scales_h(w, nums, sc_noisy, moments, group)

    assert sc_ref.dtype == torch.float16
    assert bool(torch.isfinite(sc_ref).all().item())
    assert n_imp > 0
    assert c_aft < c_bef

    all_vals = torch.arange(-15, 16, dtype=torch.int8)
    grid = all_vals.repeat(12)[: 32 * 8].reshape(4, 64).contiguous()
    packed = fit_dense.pack_dense_5bit(grid)
    assert packed.dtype == torch.uint8 and packed.shape == (4, 40)
    assert torch.equal(fit_dense.unpack_dense_5bit(packed, cols=64), grid)


def test_joint_routed_output_chunked_and_stratified_disjoint_splits(tmp_path: Path) -> None:
    torch.manual_seed(99)
    n_exp, topk, dim = 16, 4, 32
    true_mults = torch.linspace(0.92, 1.10, n_exp, dtype=torch.float64)
    active_experts = n_exp - 1

    def make_split(n_tok: int, noise_std: float = 0.01):
        chosen = torch.stack([torch.randperm(active_experts)[:topk] for _ in range(n_tok)], dim=0)
        raw_down = torch.randn(n_tok * topk, dim).to(torch.bfloat16)
        inv_2d = torch.arange(n_tok * topk, dtype=torch.int32).view(n_tok, topk)
        rw = torch.rand(n_tok, topk).clamp(min=0.1)
        z = raw_down[inv_2d.long()].float() * rw.unsqueeze(-1)
        y = (z * true_mults[chosen].float().unsqueeze(-1)).sum(dim=1) + noise_std * torch.randn(n_tok, dim)
        g1 = torch.zeros((n_exp, n_exp), dtype=torch.float64)
        b1 = torch.zeros(n_exp, dtype=torch.float64)
        y2_1 = torch.zeros((), dtype=torch.float64)
        c1 = torch.zeros(n_exp, dtype=torch.float64)
        fit_joint_scales.accumulate_routed_output_normal_eqs(z, y, chosen, g1, b1, y2_1, c1, chunk_tokens=17)

        g2 = torch.zeros((n_exp, n_exp), dtype=torch.float64)
        b2 = torch.zeros(n_exp, dtype=torch.float64)
        y2_2 = torch.zeros((), dtype=torch.float64)
        c2 = torch.zeros(n_exp, dtype=torch.float64)
        fit_joint_scales.accumulate_routed_output_from_down_bf16(
            raw_down, inv_2d, rw, y.to(torch.bfloat16), chosen, g2, b2, y2_2, c2, chunk_tokens=17
        )
        return g1, b1, float(y2_1.item()), g2, b2, z, y, chosen

    g_tr, b_tr, _y2_tr, g_tr2, b_tr2, z_tr, y_tr, ch_tr = make_split(256)
    g_va, b_va, y2_va, _, _, _, _, _ = make_split(128)

    z_dense = torch.zeros(256, n_exp, dim, dtype=torch.float64)
    for t in range(256):
        for s_i in range(topk):
            z_dense[t, ch_tr[t, s_i]] += z_tr[t, s_i].double()
    g_ref = torch.einsum("ted,tfd->ef", z_dense, z_dense)
    b_ref = torch.einsum("ted,td->e", z_dense, y_tr.double())
    assert torch.allclose(g_tr, g_ref, atol=1e-4, rtol=1e-4)
    assert torch.allclose(b_tr, b_ref, atol=1e-4, rtol=1e-4)
    assert torch.allclose(g_tr, g_tr2, atol=1e-4, rtol=1e-4)
    assert torch.allclose(b_tr, b_tr2, atol=5e-2, rtol=5e-2)  # bf16 rounding on y

    mults, rep = fit_joint_scales.solve_joint_down_scales(g_tr, b_tr, g_va, b_va, y2_va)
    assert rep["accepted"] is True
    assert rep["val_mse_after"] < rep["val_mse_before"] * 0.25
    assert abs(float(mults[15].item()) - 1.0) < 1e-6

    # Pillar-stratified selection + held-out exclusion + train/val SHARED_RUN dedup + coverage gate!
    held_doc = list(range(100, 180))
    held_file = tmp_path / "held.ids"
    held_file.write_text(" ".join(map(str, held_doc)) + "\n")

    cal_docs = [held_doc]
    cal_meta = [{"pillar": "pA", "source_id": "s1", "is_chat": False}]
    for i in range(24):
        pil = "pA" if i < 12 else "pB"
        base_tok = 10_000 + i * 200
        cal_docs.append(list(range(base_tok, base_tok + 120)))
        cal_meta.append({"pillar": pil, "source_id": f"{pil}_src{i % 2}", "is_chat": False})
    # Inject a near-duplicate doc inside pA that shares a 30-token run with doc 1!
    dup_doc = list(range(10_000, 10_040)) + list(range(90_000, 90_080))
    cal_docs.append(dup_doc)
    cal_meta.append({"pillar": "pA", "source_id": "pA_src0", "is_chat": False})

    cal_file = tmp_path / "cal.ids"
    cal_jsonl = tmp_path / "cal.jsonl"
    cal_file.write_text("\n".join(" ".join(map(str, d)) for d in cal_docs) + "\n")
    cal_jsonl.write_text("\n".join(json.dumps(m) for m in cal_meta) + "\n")

    tr_docs, va_docs, meta = fit_joint_scales.select_stratified_documents(
        cal_file,
        max_tokens=100_000,
        exclude_files=[held_file],
        max_doc_tokens=100,
        min_train_docs=8,
        min_val_docs=4,
        min_val_tokens=300,
    )
    assert meta["dropped_overlap_docs"] == 1
    assert set(meta["by_pillar"].keys()) == {"pA", "pB"}
    assert len(tr_docs) >= 8 and len(va_docs) >= 4
    # Verify ZERO SHARED_RUN overlap between train and val!
    tr_runs = set()
    for d in tr_docs:
        tr_runs.update(fit_joint_scales._doc_runs(d))
    for vd in va_docs:
        assert not fit_joint_scales.shares_a_run(vd, tr_runs)

    # Coverage gate fails closed when min_val_tokens is impossible.
    with pytest.raises(fit_joint_scales.InsufficientJointCoverageError):
        fit_joint_scales.select_stratified_documents(
            cal_file, max_tokens=500, exclude_files=[held_file], min_val_tokens=50_000
        )


def test_score_parsing_nested_assistant_and_t3_audit_fail_closed(tmp_path: Path) -> None:
    # Exact target-aligned assistant_target_mask check (next-token targets are doc[1:]):
    # token sequence has USER(200000), 10, 11, MODEL(200001), 20, 21, END_SAMPLING(200006), USER(200000), 30, 31.
    doc = [200000, 10, 11, 200001, 20, 21, 200006, 200000, 30, 31]
    assert assistant_target_mask(doc) == [False, False, True, True, True, True, False, False, False]

    # parse_and_validate_score_report reads nested report["assistant"] and NEVER falls back to full kl!
    good_rep = {
        "positions": 1000,
        "kl": 0.212822,
        "agree": 0.85,
        "assistant": {"positions": 400, "kl": 0.012201, "agree": 0.964},
    }
    verdict = rv2.parse_and_validate_score_report(
        good_rep, split_tag="replies", expected_positions=1000, max_kl=0.05, min_agree=0.93, expected_assistant_positions=400
    )
    assert verdict["metric_scope"] == "assistant"
    assert verdict["kl"] == pytest.approx(0.012201)
    assert verdict["passed"] is True

    # Missing nested "assistant" MUST raise (never label full-chat 0.2128 as assistant!).
    bad_rep = {"positions": 1000, "kl": 0.212822, "agree": 0.85}
    with pytest.raises(ValueError, match="missing nested"):
        rv2.parse_and_validate_score_report(
            bad_rep, split_tag="replies", expected_positions=1000, max_kl=0.05, min_agree=0.93, expected_assistant_positions=400
        )

    # Astra Pass 6 P1 #2: mathematically impossible scores (kl=-1.0 or agree=1.25 or agree=-0.05) MUST be rejected
    # by BOTH Stage 8 `parse_and_validate_score_report` AND Stage 9 `rp.verify_score_report` (full AND assistant)!
    for bad_raw in (
        {"positions": 1000, "kl": -1.0, "agree": 0.99},
        {"positions": 1000, "kl": -1e-4, "agree": 0.99},
        {"positions": 1000, "kl": 0.005, "agree": 1.25},
        {"positions": 1000, "kl": 0.005, "agree": -0.05},
    ):
        with pytest.raises(ValueError, match="Score domain check FAILED"):
            rv2.parse_and_validate_score_report(
                bad_raw, split_tag="raw", expected_positions=1000, max_kl=0.02, min_agree=0.95
            )
        with pytest.raises(ValueError, match="Score domain check FAILED"):
            rv2.rp.verify_score_report(
                bad_raw, split_tag="raw", expected_positions=1000, max_kl=0.02, min_agree=0.95
            )
    for bad_asst_rep in (
        {"positions": 1000, "kl": 0.01, "agree": 0.96, "assistant": {"positions": 400, "kl": -1.0, "agree": 0.98}},
        {"positions": 1000, "kl": 0.01, "agree": 0.96, "assistant": {"positions": 400, "kl": 0.005, "agree": 1.25}},
        {"positions": 1000, "kl": -1.0, "agree": 1.25, "assistant": {"positions": 400, "kl": 0.005, "agree": 0.98}},
    ):
        with pytest.raises(ValueError, match="Score domain check FAILED"):
            rv2.parse_and_validate_score_report(
                bad_asst_rep,
                split_tag="replies",
                expected_positions=1000,
                max_kl=0.02,
                min_agree=0.95,
                expected_assistant_positions=400,
            )
        with pytest.raises(ValueError, match="Score domain check FAILED"):
            rv2.rp.verify_score_report(
                bad_asst_rep,
                split_tag="replies",
                expected_positions=1000,
                max_kl=0.02,
                min_agree=0.95,
                expected_assistant_positions=400,
            )
    # Tiny FP64 identity-cancellation noise (-1e-12) and boundary agree=1.0 remain valid.
    tiny_noise_rep = {"positions": 1000, "kl": -1e-12, "agree": 1.0}
    assert rv2.parse_and_validate_score_report(
        tiny_noise_rep, split_tag="raw", expected_positions=1000, max_kl=0.02, min_agree=0.95
    )["passed"] is True
    assert rv2.rp.verify_score_report(
        tiny_noise_rep, split_tag="raw", expected_positions=1000, max_kl=0.02, min_agree=0.95
    )["passed"] is True

    # Persisted T3 audit fails closed on missing file, report-less passed=True, SHA mismatch, or passed=False!
    audit_p = tmp_path / "T3_AUDIT.json"
    with pytest.raises(FileNotFoundError):
        rv2.verify_persisted_t3_audit(
            audit_p, expected_run_id="r1", expected_dense_sha256="a" * 64, expected_basis_sha256="b" * 64, loop_alpha=0.5, coda_alpha=1.0
        )
    # Report-less passed=True audit MUST be rejected!
    rv2._write_t3_audit_record(
        audit_p,
        run_id="r1",
        dense_tag="attn-b5c-out-b5c",
        dense_file="dense.fit-attn-b5c-out-b5c.safetensors",
        dense_sha256="a" * 64,
        basis_sha256="b" * 64,
        loop_alpha=0.5,
        coda_alpha=1.0,
        passed=True,
    )
    with pytest.raises(RuntimeError, match="without valid report evidence"):
        rv2.verify_persisted_t3_audit(
            audit_p, expected_run_id="r1", expected_dense_sha256="a" * 64, expected_basis_sha256="b" * 64, loop_alpha=0.5, coda_alpha=1.0
        )

    # Build complete 18-layer L6..L23 T3 audit report and test every malformed Pass 3 counterexample!
    full_per_layer = {
        f"L{li}": {
            "alpha": 0.5 if li < 18 else 1.0,
            "retained_pct": 97.5,
            "target_err": 0.02,
            "harm_drift": 0.01,
        }
        for li in range(6, 24)
    }
    valid_t3_report = {
        "dense_file": "dense.fit-attn-b5c-out-b5c.safetensors",
        "dense_sha256": "a" * 64,
        "layers_audited": 18,
        "min_retained_pct": 97.5,
        "max_retained_pct": 97.5,
        "max_target_err": 0.02,
        "max_harm_drift": 0.01,
        "thresholds": {"min_retained_pct": 90.0, "max_target_err": 0.12, "max_harm_drift": 0.12},
        "passed": True,
        "per_layer": full_per_layer,
    }
    # Astra Pass 3 counterexample: L0=null, -100% retained, +100 err/harm MUST be rejected!
    bogus_report = {
        "dense_file": "dense.fit-attn-b5c-out-b5c.safetensors",
        "dense_sha256": "a" * 64,
        "layers_audited": 1,
        "min_retained_pct": -100.0,
        "max_target_err": 100.0,
        "max_harm_drift": 100.0,
        "passed": True,
        "per_layer": {"L0": None},
    }
    rv2._write_t3_audit_record(
        audit_p,
        run_id="r1",
        dense_tag="attn-b5c-out-b5c",
        dense_file="dense.fit-attn-b5c-out-b5c.safetensors",
        dense_sha256="a" * 64,
        basis_sha256="b" * 64,
        loop_alpha=0.5,
        coda_alpha=1.0,
        passed=True,
        report=bogus_report,
    )
    with pytest.raises(RuntimeError, match="without valid report evidence"):
        rv2.verify_persisted_t3_audit(
            audit_p, expected_run_id="r1", expected_dense_sha256="a" * 64, expected_basis_sha256="b" * 64, loop_alpha=0.5, coda_alpha=1.0
        )

    # Full 18-layer keys, but one layer violates retention threshold -> MUST be rejected!
    bad_thr_rep = json.loads(json.dumps(valid_t3_report))
    bad_thr_rep["per_layer"]["L12"]["retained_pct"] = 85.0
    bad_thr_rep["min_retained_pct"] = 85.0
    rv2._write_t3_audit_record(
        audit_p,
        run_id="r1",
        dense_tag="attn-b5c-out-b5c",
        dense_file="dense.fit-attn-b5c-out-b5c.safetensors",
        dense_sha256="a" * 64,
        basis_sha256="b" * 64,
        loop_alpha=0.5,
        coda_alpha=1.0,
        passed=True,
        report=bad_thr_rep,
    )
    with pytest.raises(RuntimeError, match="violates thresholds"):
        rv2.verify_persisted_t3_audit(
            audit_p, expected_run_id="r1", expected_dense_sha256="a" * 64, expected_basis_sha256="b" * 64, loop_alpha=0.5, coda_alpha=1.0
        )

    # Summary mismatching per_layer metrics -> MUST be rejected!
    bad_sum_rep = json.loads(json.dumps(valid_t3_report))
    bad_sum_rep["min_retained_pct"] = 99.0
    rv2._write_t3_audit_record(
        audit_p,
        run_id="r1",
        dense_tag="attn-b5c-out-b5c",
        dense_file="dense.fit-attn-b5c-out-b5c.safetensors",
        dense_sha256="a" * 64,
        basis_sha256="b" * 64,
        loop_alpha=0.5,
        coda_alpha=1.0,
        passed=True,
        report=bad_sum_rep,
    )
    with pytest.raises(RuntimeError, match="disagrees with per-layer"):
        rv2.verify_persisted_t3_audit(
            audit_p, expected_run_id="r1", expected_dense_sha256="a" * 64, expected_basis_sha256="b" * 64, loop_alpha=0.5, coda_alpha=1.0
        )

    # Astra Pass 4 counterexample: report fails its OWN stricter recorded thresholds (99%, 0.001, 0.001)!
    self_contra_rep = json.loads(json.dumps(valid_t3_report))
    self_contra_rep["thresholds"] = {"min_retained_pct": 99.0, "max_target_err": 0.001, "max_harm_drift": 0.001}
    rv2._write_t3_audit_record(
        audit_p,
        run_id="r1",
        dense_tag="attn-b5c-out-b5c",
        dense_file="dense.fit-attn-b5c-out-b5c.safetensors",
        dense_sha256="a" * 64,
        basis_sha256="b" * 64,
        loop_alpha=0.5,
        coda_alpha=1.0,
        passed=True,
        report=self_contra_rep,
    )
    with pytest.raises(RuntimeError, match="violates thresholds"):
        rv2.verify_persisted_t3_audit(
            audit_p, expected_run_id="r1", expected_dense_sha256="a" * 64, expected_basis_sha256="b" * 64, loop_alpha=0.5, coda_alpha=1.0
        )

    # Negative norm-derived error/drift MUST be rejected!
    neg_err_rep = json.loads(json.dumps(valid_t3_report))
    neg_err_rep["per_layer"]["L6"]["target_err"] = -0.01
    rv2._write_t3_audit_record(
        audit_p,
        run_id="r1",
        dense_tag="attn-b5c-out-b5c",
        dense_file="dense.fit-attn-b5c-out-b5c.safetensors",
        dense_sha256="a" * 64,
        basis_sha256="b" * 64,
        loop_alpha=0.5,
        coda_alpha=1.0,
        passed=True,
        report=neg_err_rep,
    )
    with pytest.raises(RuntimeError, match="negative norm-derived"):
        rv2.verify_persisted_t3_audit(
            audit_p, expected_run_id="r1", expected_dense_sha256="a" * 64, expected_basis_sha256="b" * 64, loop_alpha=0.5, coda_alpha=1.0
        )

    # Astra Pass 5 corner: caller floor 0.0 MUST reject recorded min_retained_pct = -5e-10 (no tolerance bypass!),
    # and negative caller floor raises ValueError.
    neg_thr_rep = json.loads(json.dumps(valid_t3_report))
    neg_thr_rep["thresholds"]["min_retained_pct"] = -5e-10
    rv2._write_t3_audit_record(
        audit_p,
        run_id="r1",
        dense_tag="attn-b5c-out-b5c",
        dense_file="dense.fit-attn-b5c-out-b5c.safetensors",
        dense_sha256="a" * 64,
        basis_sha256="b" * 64,
        loop_alpha=0.5,
        coda_alpha=1.0,
        passed=True,
        report=neg_thr_rep,
    )
    with pytest.raises(RuntimeError, match="thresholds missing, negative, or looser"):
        rv2.verify_persisted_t3_audit(
            audit_p,
            expected_run_id="r1",
            expected_dense_sha256="a" * 64,
            expected_basis_sha256="b" * 64,
            loop_alpha=0.5,
            coda_alpha=1.0,
            min_retained_pct=0.0,
        )
    with pytest.raises(ValueError, match="Invalid caller T3 audit thresholds"):
        rv2.verify_persisted_t3_audit(
            audit_p,
            expected_run_id="r1",
            expected_dense_sha256="a" * 64,
            expected_basis_sha256="b" * 64,
            loop_alpha=0.5,
            coda_alpha=1.0,
            min_retained_pct=-1.0,
        )

    rv2._write_t3_audit_record(
        audit_p,
        run_id="r1",
        dense_tag="attn-b5c-out-b5c",
        dense_file="dense.fit-attn-b5c-out-b5c.safetensors",
        dense_sha256="a" * 64,
        basis_sha256="b" * 64,
        loop_alpha=0.5,
        coda_alpha=1.0,
        passed=True,
        report=valid_t3_report,
    )
    ok_rec = rv2.verify_persisted_t3_audit(
        audit_p, expected_run_id="r1", expected_dense_sha256="a" * 64, expected_basis_sha256="b" * 64, loop_alpha=0.5, coda_alpha=1.0
    )
    assert ok_rec["passed"] is True
    with pytest.raises(RuntimeError, match="mismatch"):
        rv2.verify_persisted_t3_audit(
            audit_p, expected_run_id="r1", expected_dense_sha256="c" * 64, expected_basis_sha256="b" * 64, loop_alpha=0.5, coda_alpha=1.0
        )

    # select_best_arm rejects missing boolean t3_retention_passed!
    with pytest.raises(RuntimeError, match="t3_retention_passed"):
        rv2.select_best_arm(
            {"arm_a_base": {"raw": {"kl": 0.01, "agree": 0.97}, "replies": {"kl": 0.01, "agree": 0.97}}},
            max_raw_kl=0.02,
            max_replies_kl=0.05,
            min_raw_agree=0.95,
            min_replies_agree=0.93,
        )


def test_strict_production_contract_and_export_safety(tmp_path: Path) -> None:
    cfg = _tiny_cfg()
    exp_dir = tmp_path / "export_ok"
    exp_dir.mkdir()
    dense_shapes = rv2.rp.expected_dense_b5c_shapes(cfg)
    dense_tensors, dense_meta = {}, {}
    for tname, (r, c) in dense_shapes.items():
        dense_tensors[f"{tname}.numbers"] = torch.zeros((r, c), dtype=torch.int8)
        dense_tensors[f"{tname}.scales"] = torch.ones((r, c // 32), dtype=torch.float16)
        dense_meta[f"{tname}.grid"] = "block5"
        dense_meta[f"{tname}.group"] = "32"
    save_file(dense_tensors, exp_dir / "dense.fit-attn-b5c-out-b5c.safetensors", metadata=dense_meta)

    t_shas = {}
    for b in (2, 3, 4, 5):
        tbl = torch.randn((512, 1 << (b - 1)), dtype=torch.float32)
        save_file(
            {"table": tbl},
            exp_dir / f"trellis-table-{b}bit.safetensors",
            metadata={"fit_db": f"{6.0 * b:.1f}", "held_out_db": f"{6.0 * b - 0.5:.1f}"},
        )
        t_shas[b] = trellis_code.table_hash(tbl)

    bits_p = tmp_path / "bits.json"
    bits_p.write_text(json.dumps({"experts": {"layer0.gate-up": [2, 2], "layer0.down": [2, 2]}}))

    def write_valid_shards():
        for part, rows, cols in (("gate-up", 32, 32), ("down", 32, 16)):
            save_file(
                {
                    "experts": torch.tensor([0, 1], dtype=torch.int32),
                    "scale": torch.ones(2, dtype=torch.float32),
                    "start_state": torch.zeros((2, rows), dtype=torch.uint8),
                    "plane.0": torch.zeros((2, rows, cols // 8), dtype=torch.uint8),
                    "plane.1": torch.zeros((2, rows, cols // 8), dtype=torch.uint8),
                },
                exp_dir / f"layer0.{part}.fit-ok.b2.safetensors",
                metadata={"table_sha256": t_shas[2]},
            )

    write_valid_shards()
    res = rv2.verify_whole_expert_production_contract(
        export_dir=exp_dir, expert_tag="ok", dense_filename="dense.fit-attn-b5c-out-b5c.safetensors", config=cfg, bits_json_path=bits_p
    )
    assert res["whole_expert_contract_ok"] is True

    # Extra `order` or `row_scale` key MUST fail closed (breaks engine_hip.hip / b200)!
    save_file(
        {
            "experts": torch.tensor([0, 1], dtype=torch.int32),
            "scale": torch.ones(2, dtype=torch.float32),
            "start_state": torch.zeros((2, 32), dtype=torch.uint8),
            "plane.0": torch.zeros((2, 32, 4), dtype=torch.uint8),
            "plane.1": torch.zeros((2, 32, 4), dtype=torch.uint8),
            "order": torch.zeros((2, 32), dtype=torch.int16),
        },
        exp_dir / "layer0.gate-up.fit-ok.b2.safetensors",
        metadata={"table_sha256": t_shas[2]},
    )
    with pytest.raises(RuntimeError, match="non-production extra keys"):
        rv2.verify_whole_expert_production_contract(
            export_dir=exp_dir, expert_tag="ok", dense_filename="dense.fit-attn-b5c-out-b5c.safetensors", config=cfg
        )

    # Non-finite scale MUST fail closed!
    save_file(
        {
            "experts": torch.tensor([0, 1], dtype=torch.int32),
            "scale": torch.tensor([1.0, float("nan")], dtype=torch.float32),
            "start_state": torch.zeros((2, 32), dtype=torch.uint8),
            "plane.0": torch.zeros((2, 32, 4), dtype=torch.uint8),
            "plane.1": torch.zeros((2, 32, 4), dtype=torch.uint8),
        },
        exp_dir / "layer0.gate-up.fit-ok.b2.safetensors",
        metadata={"table_sha256": t_shas[2]},
    )
    with pytest.raises(RuntimeError, match="non-finite scale"):
        rv2.verify_whole_expert_production_contract(
            export_dir=exp_dir, expert_tag="ok", dense_filename="dense.fit-attn-b5c-out-b5c.safetensors", config=cfg
        )

    # Wrong plane shape MUST fail closed!
    save_file(
        {
            "experts": torch.tensor([0, 1], dtype=torch.int32),
            "scale": torch.ones(2, dtype=torch.float32),
            "start_state": torch.zeros((2, 32), dtype=torch.uint8),
            "plane.0": torch.zeros((2, 32, 2), dtype=torch.uint8),
            "plane.1": torch.zeros((2, 32, 4), dtype=torch.uint8),
        },
        exp_dir / "layer0.gate-up.fit-ok.b2.safetensors",
        metadata={"table_sha256": t_shas[2]},
    )
    with pytest.raises(RuntimeError, match="invalid plane.0"):
        rv2.verify_whole_expert_production_contract(
            export_dir=exp_dir, expert_tag="ok", dense_filename="dense.fit-attn-b5c-out-b5c.safetensors", config=cfg
        )

    # Tiled YAQA pack MUST fail closed!
    save_file(
        {
            "tile_experts": torch.tensor([0, 1], dtype=torch.int32),
            "tile_row_starts": torch.tensor([0, 0], dtype=torch.int32),
            "scale": torch.ones(2, dtype=torch.float32),
            "start_state": torch.zeros((2, 32), dtype=torch.uint8),
            "plane.0": torch.zeros((2, 32, 4), dtype=torch.uint8),
            "plane.1": torch.zeros((2, 32, 4), dtype=torch.uint8),
        },
        exp_dir / "layer0.gate-up.fit-ok.b2.safetensors",
        metadata={"table_sha256": t_shas[2]},
    )
    with pytest.raises(RuntimeError, match="Refusing tiled pack"):
        rv2.verify_whole_expert_production_contract(
            export_dir=exp_dir, expert_tag="ok", dense_filename="dense.fit-attn-b5c-out-b5c.safetensors", config=cfg
        )

    # Export safety rejects non-empty unowned directory AND overlapping protected roots!
    unowned = tmp_path / "unowned_export"
    unowned.mkdir()
    (unowned / "important.txt").write_text("do not delete")
    with pytest.raises(ValueError, match="unowned"):
        rv2.validate_v2_export_dir_safety(unowned, protected_roots=[tmp_path / "base_model"])
    with pytest.raises(ValueError, match="overlapping"):
        rv2.validate_v2_export_dir_safety(tmp_path / "base_model", protected_roots=[tmp_path / "base_model"])


def test_t3_sculpt_api_contract_and_routing_count_validation(tmp_path: Path) -> None:
    # Verify real sculpted API symbol & exact parameter names (prevents P0 #1 API drift!).
    assert hasattr(sc_mod, "EXPECTED_TEACHER_SCULPTOR_BASIS_SHA256")
    basis_sig = inspect.signature(sc_mod.load_and_verify_basis)
    assert set(basis_sig.parameters.keys()) == {"basis_path", "hidden_size", "active_layers"}
    build_sig = inspect.signature(sc_mod.build_or_verify_sculpted_bf16_checkpoint)
    assert {
        "base_model_dir",
        "sculpted_model_dir",
        "base_model_meta",
        "config",
        "basis_name",
        "basis_sha256",
        "attn_dirs",
        "layer_alphas",
        "loop_alpha",
        "coda_alpha",
    }.issubset(set(build_sig.parameters.keys()))

    # Verify offline pristine SHA check blocks BOTH a modified checkpoint AND a modified config.json!
    fake_model = tmp_path / "fake_model"
    fake_model.mkdir()
    (fake_model / "config.json").write_text("{}")
    fake_ckpt = fake_model / "model-00001-of-00001.safetensors"
    save_file({"x": torch.zeros(4)}, fake_ckpt)
    with pytest.raises(RuntimeError, match="checkpoint SHA-256 mismatch"):
        rv2._stage0_verify_base_model(
            base_model_dir=fake_model,
            model_repo=rv2.rp.MODEL_REPO_DEFAULT,
            model_revision=rv2.PINNED_MODEL_REV_DEFAULT,
            allow_offline=True,
            expected_base_sha256=rv2.PRISTINE_BASE_CHECKPOINT_SHA256,
            expected_config_sha256=rv2.PRISTINE_BASE_CONFIG_SHA256,
            require_pristine=True,
        )
    # Matching checkpoint SHA but mutated config.json MUST ALSO fail closed!
    live_fake_ckpt_sha = rv2.rp.sha256_file(fake_ckpt)
    with pytest.raises(RuntimeError, match="config.json SHA-256 mismatch"):
        rv2._stage0_verify_base_model(
            base_model_dir=fake_model,
            model_repo=rv2.rp.MODEL_REPO_DEFAULT,
            model_revision=rv2.PINNED_MODEL_REV_DEFAULT,
            allow_offline=True,
            expected_base_sha256=live_fake_ckpt_sha,
            expected_config_sha256=rv2.PRISTINE_BASE_CONFIG_SHA256,
            require_pristine=True,
        )

    # Verify _load_routing_read_rates canonical verify_p2 + alias routing_mtp2 + count upper-bound check!
    class _FakeStats:
        tokens = 100
        directory = tmp_path

        def counts(self, layer: int) -> dict[str, torch.Tensor]:
            mult = 1.0 if layer == 0 else 3.0
            return {
                "tokens": torch.tensor([80.0 * mult, 20.0 * mult], dtype=torch.float64),
                "union_k2": torch.tensor([45.0 * mult, 30.0 * mult], dtype=torch.float64),
            }

        def union_batches(self, k: int) -> int:
            return 50 if k == 2 else 0

    rate0, _ = exact_rd._load_routing_read_rates(_FakeStats(), num_layers=2, num_experts=2, bw_mode="routing_mtp0")  # type: ignore[arg-type]
    assert torch.allclose(rate0[0], torch.tensor([0.8, 0.2], dtype=torch.float64))
    assert torch.allclose(rate0[1], torch.tensor([2.4, 0.6], dtype=torch.float64))
    rate_p2, all_r = exact_rd._load_routing_read_rates(_FakeStats(), num_layers=2, num_experts=2, bw_mode="verify_p2")  # type: ignore[arg-type]
    rate_alias, _ = exact_rd._load_routing_read_rates(_FakeStats(), num_layers=2, num_experts=2, bw_mode="routing_mtp2")  # type: ignore[arg-type]
    assert torch.allclose(rate_p2, rate_alias)
    assert torch.allclose(rate_p2[0], torch.tensor([0.45, 0.30], dtype=torch.float64))
    assert "verify_p2_pass" in all_r

    # Inconsistent union_batches > tokens // 2 must raise!
    class _BadStats(_FakeStats):
        def union_batches(self, k: int) -> int:
            return 999 if k == 2 else 0

    with pytest.raises(ValueError, match="inconsistent union_batches"):
        exact_rd._load_routing_read_rates(_BadStats(), num_layers=2, num_experts=2, bw_mode="verify_p2")  # type: ignore[arg-type]


def test_mckp_exact_tied_6144_milp_and_reuse_overlap(tmp_path: Path) -> None:
    # 1. Astra Pass 2 exact 6,144-item tied-slope counterexample (previously hit 25M DP cutoff -> suboptimal 4572.0).
    obj = torch.zeros((6144, 2), dtype=torch.float64)
    units = torch.zeros((6144, 2), dtype=torch.int64)
    obj[:6142, 0] = 4.0
    obj[:6142, 1] = 0.0
    units[:6142, 1] = 2
    obj[6142, 0] = 2.1
    obj[6142, 1] = 0.0
    units[6142, 1] = 1
    obj[6143, 0] = 0.1
    obj[6143, 1] = 0.0
    units[6143, 1] = 1

    ch, u_used, d_val, info = exact_rd.solve_mckp_exact_reduced(obj, units, 10000)
    assert u_used == 10000
    assert abs(d_val - 4570.2) < 1e-9, f"Expected exact optimum 4570.2, got {d_val}"
    assert info["exact_dp"] is True
    assert info["solver"] in ("exact_monge_i64_dp", "exact_monge_int_dp")

    # 2. Astra Pass 3 EXACT scaled perturbation killer: 1e-9 * (4 + linspace(0, 1e-4, 6142)) & 1e-8/1e-10/1e-100!
    obj_p3 = obj.clone()
    obj_p3[:6142, 0] = 4.0 + torch.linspace(0.0, 1e-4, 6142, dtype=torch.float64)
    exact_unscaled = float(obj_p3[: 6142 - 5000, 0].sum() + obj_p3[6142:, 0].sum())
    for scale in (1.0, 1e-6, 1e-8, 1e-9, 1e-10, 1e-100):
        _, u_s, v_s, info_s = exact_rd.solve_mckp_exact_reduced(obj_p3 * scale, units, 10000)
        assert u_s == 10000, f"Scale {scale} failed capacity utilization: {u_s}"
        assert info_s["exact_dp"] is True
        assert info_s["solver"] in ("exact_monge_i64_dp", "exact_monge_int_dp")
        assert abs(v_s - exact_unscaled * scale) <= 1e-13 * max(abs(exact_unscaled * scale), 1e-300)

    # 3. Small max_dp_states=0 case solves exactly via discrete branch-and-bound at scale=1e-8!
    d8 = torch.zeros((10, 2), dtype=torch.float64)
    u8 = torch.zeros((10, 2), dtype=torch.int64)
    d8[:8, 0] = (4.0 + torch.linspace(0.0, 1e-6, 8, dtype=torch.float64)) * 1e-8
    u8[:8, 1] = 2
    d8[8:, 0] = torch.tensor([2.1e-8, 0.1e-8], dtype=torch.float64)
    u8[8:, 1] = 1
    _, u8_used, v8, info8 = exact_rd.solve_mckp_exact_reduced(d8, u8, 10, max_dp_states=0)
    exact_v8 = float(d8[:3, 0].sum() + d8[8:, 0].sum())
    assert u8_used == 10
    assert info8["exact_dp"] is True
    assert info8["solver"] == "exact_bnb"
    assert abs(v8 - exact_v8) <= 1e-13 * abs(exact_v8)

    # 4. Large intractable non-convex case with max_dp_states=0 MUST fail closed (never certify wrong answer)!
    u_nc = torch.tensor([[0, 2, 3]] * 80, dtype=torch.int64)
    d_nc = torch.zeros((80, 3), dtype=torch.float64)
    d_nc[:, 0] = 10.0 + torch.linspace(0.0, 1e-3, 80, dtype=torch.float64)
    d_nc[:, 1] = 6.0 + torch.linspace(0.0, 1e-3, 80, dtype=torch.float64)
    with pytest.raises(RuntimeError, match="refusing to return uncertified incumbent"):
        exact_rd.solve_mckp_exact_reduced(d_nc, u_nc, 121, max_dp_states=0, require_exact=True)

    # 5. Wrapper solve_discrete_lagrangian MUST raise under require_exact=True even when storage_unit_bytes=None!
    d_incomm = torch.tensor([[10.0, 5.0], [10.0, 4.0]], dtype=torch.float64)
    s_incomm = torch.tensor([[100.0, 101.0], [100.0, 101.37]], dtype=torch.float64)
    with pytest.raises(RuntimeError, match="not commensurate"):
        exact_rd.solve_discrete_lagrangian(d_incomm, s_incomm, s_incomm, budget_bytes=201.5, require_exact=True)
    _, _, _, info_incomm = exact_rd.solve_discrete_lagrangian(
        d_incomm, s_incomm, s_incomm, budget_bytes=201.5, require_exact=False, return_info=True
    )
    assert info_incomm["exact_dp"] is False

    # 6. Astra Pass 4 ALL 5 solver counterexamples:
    # 6a. 42-item B&B witness (40x du=2M gain=2 + 2x du=1M gains 1+1e-13, 1-2e-13, cap=40M) -> exact 41.9999999999999,
    #     and NEVER falsely promotes to dual_certified when B&B hits node cap under max_dp_states=0!
    d42 = torch.zeros((42, 2), dtype=torch.float64)
    u42 = torch.zeros((42, 2), dtype=torch.int64)
    d42[:40, 0] = 2.0
    u42[:40, 1] = 2_000_000
    d42[40, 0] = 1.0 + 1e-13
    u42[40, 1] = 1_000_000
    d42[41, 0] = 1.0 - 2e-13
    u42[41, 1] = 1_000_000
    ch42, us42, v42, info42 = exact_rd.solve_mckp_exact_reduced(d42, u42, 40_000_000)
    assert ch42[40:].tolist() == [0, 0] and us42 == 40_000_000 and v42 < 42.0 and info42["exact_dp"] is True
    with pytest.raises(RuntimeError, match="refusing to return uncertified incumbent"):
        exact_rd.solve_mckp_exact_reduced(d42, u42, 40_000_000, max_dp_states=0, require_exact=True)

    # 6b. Direct DP float64 absorption (unaffordable 51-unit gain=1 + 50x 1-unit gain=5e-17, AND simultaneous active 1.0 + 5e-17)!
    d51 = torch.zeros((51, 2), dtype=torch.float64)
    u51 = torch.zeros((51, 2), dtype=torch.int64)
    d51[0, 0] = 1.0
    u51[0, 1] = 51
    d51[1:, 0] = 5e-17
    u51[1:, 1] = 1
    _, us51, v51, info51 = exact_rd.solve_mckp_exact_reduced(d51, u51, 50)
    assert us51 == 50 and v51 == 1.0 and info51["exact_dp"] is True
    d7 = torch.zeros((7, 2), dtype=torch.float64)
    u7 = torch.zeros((7, 2), dtype=torch.int64)
    d7[:2, 0] = 1.0
    u7[:2, 1] = 10
    d7[2:, 0] = 5e-17
    u7[2:, 1] = 1
    ch7, us7, v7, info7 = exact_rd.solve_mckp_exact_reduced(d7, u7, 15)
    assert us7 == 15 and v7 == 1.0 and int(ch7[2:].sum()) == 5 and info7["solver"] == "exact_int_dp"

    # 6c. Bandwidth scale invariance under D * 1e-100!
    d_bw = torch.tensor([[5.0, 0.0], [1.0, 0.0]], dtype=torch.float64)
    s_bw = torch.tensor([[2.0, 3.0], [2.0, 3.0]], dtype=torch.float64)
    r_bw = torch.tensor([[2.0, 3.0], [0.0, 0.0]], dtype=torch.float64)
    ch_bw1, _, _ = exact_rd.solve_discrete_lagrangian(d_bw, s_bw, r_bw, budget_bytes=5.0, bw_tradeoff_beta=1.0)
    ch_bw2, _, _ = exact_rd.solve_discrete_lagrangian(d_bw * 1e-100, s_bw, r_bw, budget_bytes=5.0, bw_tradeoff_beta=1.0)
    assert ch_bw1.tolist() == ch_bw2.tolist() == [1, 0]

    # 6d. Auto storage grid exact integer GCD (never rounds 3,999,999 up to 4,000,000!).
    d_ag = torch.tensor([[1.0, 0.0], [10.0, 0.0]], dtype=torch.float64)
    s_ag = torch.tensor([[0.0, 2_000_000.0], [0.0, 3_999_999.0]], dtype=torch.float64)
    ch_ag, us_ag, _, info_ag = exact_rd.solve_discrete_lagrangian(d_ag, s_ag, s_ag, budget_bytes=3_999_999.0, return_info=True)
    assert ch_ag.tolist() == [0, 1] and us_ag == 3_999_999.0 and info_ag["exact_dp"] is True

    # 6e. 6,144 identical non-convex items: iterative B&B NEVER hits RecursionError!
    d_rec = torch.tensor([[2.0, 1.25, 0.0]], dtype=torch.float64).repeat(6144, 1)
    u_rec = torch.tensor([[0, 1, 2]], dtype=torch.int64).repeat(6144, 1)
    _, _, _, info_rec = exact_rd.solve_mckp_exact_reduced(d_rec, u_rec, 9999, require_exact=False)
    assert info_rec["exact_dp"] is False
    with pytest.raises(RuntimeError, match="refusing to return uncertified incumbent"):
        exact_rd.solve_mckp_exact_reduced(d_rec, u_rec, 9999, require_exact=True)

    # 7. Astra Pass 5 ALL 5 solver & boundary counterexamples:
    # 7a. 5-item competing-sum ULP tie witness (must upgrade items 2,3,4 -> exact 3.02, NOT 1,2,3 -> 3.0200000000000005).
    d5 = torch.tensor(
        [
            [2.0, 0.0],
            [math.nextafter(2.0, 3.0), 0.0],
            [math.nextafter(2.0, 3.0), 0.0],
            [math.nextafter(2.0, 3.0), 0.0],
            [1.02, 0.0],
        ],
        dtype=torch.float64,
    )
    u5 = torch.tensor([[0, 2], [0, 2], [0, 2], [0, 2], [0, 1]], dtype=torch.int64)
    ch5, us5, v5, info5 = exact_rd.solve_mckp_exact_reduced(d5, u5, 6, require_exact=True)
    assert ch5.tolist() == [0, 1, 1, 1, 0] and us5 == 6 and v5 == 3.02 and info5["exact_dp"] is True
    ch5_l, us5_l, _, info5_l = exact_rd.solve_discrete_lagrangian(
        d5, u5.double(), u5.double(), 6.0, 0.0, return_info=True, require_exact=True
    )
    assert ch5_l.tolist() == [0, 1, 1, 1, 0] and us5_l == 6.0 and info5_l["exact_dp"] is True

    # 7b. dual_fixed dominance witness (1 vs nextafter(1,0) vs 3; never falsely collapsed by /3).
    d_df = torch.tensor([[1.0, math.nextafter(1.0, 0.0), 0.0], [3.0, 0.0, 0.0]], dtype=torch.float64)
    u_df = torch.tensor([[0, 1, 2], [0, 1, 2]], dtype=torch.int64)
    ch_df, us_df, v_df, info_df = exact_rd.solve_mckp_exact_reduced(d_df, u_df, 2, require_exact=True)
    assert ch_df.tolist() == [1, 1] and us_df == 2 and v_df == math.nextafter(1.0, 0.0) and info_df["exact_dp"] is True
    ch_dfl, us_dfl, _, info_dfl = exact_rd.solve_discrete_lagrangian(
        d_df, u_df.double(), u_df.double(), 2.0, 0.0, return_info=True, require_exact=True
    )
    assert ch_dfl.tolist() == [1, 1] and us_dfl == 2.0 and info_dfl["exact_dp"] is True

    # 7c. 6,144-item exact arbitrary-precision Monge DP witness (4999 doubles + 2 singles beats 5000 doubles by 2^-51).
    d_mg = torch.zeros((6144, 2), dtype=torch.float64)
    u_mg = torch.zeros((6144, 2), dtype=torch.int64)
    d_mg[:6142, 0] = 2.0
    u_mg[:6142, 1] = 2
    d_mg[6142:, 0] = math.nextafter(1.0, 2.0)
    u_mg[6142:, 1] = 1
    ch_mg, us_mg, _, info_mg = exact_rd.solve_mckp_exact_reduced(d_mg, u_mg, 10_000, require_exact=True)
    assert int(ch_mg[:6142].sum()) == 4999 and ch_mg[6142:].tolist() == [1, 1] and us_mg == 10_000
    assert info_mg["exact_dp"] is True and info_mg["solver"] == "exact_monge_int_dp"

    # 7d. B&B extreme dynamic range (1e-310) MUST NOT raise OverflowError.
    d_ov = torch.tensor([[1.0, 0.0], [1.0, 0.0], [1e-310, 0.0]], dtype=torch.float64)
    u_ov = torch.tensor([[0, 2], [0, 2], [0, 1]], dtype=torch.int64)
    ch_ov, us_ov, _, info_ov = exact_rd.solve_mckp_exact_reduced(d_ov, u_ov, 3, max_dp_states=0, require_exact=True)
    assert us_ov == 3 and int(ch_ov[2]) == 1 and int(ch_ov[:2].sum()) == 1
    assert info_ov["exact_dp"] is True and info_ov["solver"] == "exact_bnb"

    # 7e. Wrapper boundary: 1-byte choice against 0.9999999 MUST NOT violate budget (no 1e-6 slack!).
    ch_bd, us_bd, _, info_bd = exact_rd.solve_discrete_lagrangian(
        torch.tensor([[1.0, 0.0]], dtype=torch.float64),
        torch.tensor([[0.0, 1.0]], dtype=torch.float64),
        torch.tensor([[0.0, 1.0]], dtype=torch.float64),
        budget_bytes=0.9999999,
        return_info=True,
        require_exact=True,
    )
    assert ch_bd.tolist() == [0] and us_bd == 0.0 and info_bd["exact_dp"] is True
    with pytest.raises(ValueError, match="exceeds budget"):
        exact_rd.solve_discrete_lagrangian(
            torch.tensor([[0.0]], dtype=torch.float64),
            torch.tensor([[1.0]], dtype=torch.float64),
            torch.tensor([[1.0]], dtype=torch.float64),
            budget_bytes=0.9999999,
            require_exact=True,
        )

    # 8. Astra Pass 6 P1 #1 + generic storage API counterexamples:
    # 8a. 2-expert bandwidth shadow-price witness (0.1 vs nextafter(0.1, +inf) at beta=0.35 -> MUST upgrade B!).
    d_p6 = torch.tensor([[0.1, 0.0], [math.nextafter(0.1, 1.0), 0.0]], dtype=torch.float64)
    s_p6 = torch.tensor([[2.0, 3.0], [2.0, 3.0]], dtype=torch.float64)
    r_p6 = torch.tensor([[2.0, 3.0], [2.0, 3.0]], dtype=torch.float64)
    for sc in (1.0, 1e-100, 1e50):
        ch_p6, us_p6, ur_p6, info_p6 = exact_rd.solve_discrete_lagrangian(
            d_p6 * sc, s_p6, r_p6, budget_bytes=5.0, bw_tradeoff_beta=0.35, return_info=True, require_exact=True
        )
        assert ch_p6.tolist() == [0, 1] and us_p6 == 5.0 and ur_p6 == 5.0 and info_p6["exact_dp"] is True

    # 8b. 6,144-expert Stage 6 scale witness (0.0001 vs nextafter(0.0001, +inf) at bw_weight=0.35 -> [0, 1]!).
    d6_p6 = torch.zeros((6144, 4), dtype=torch.float64)
    s6_p6 = torch.zeros((6144, 4), dtype=torch.float64)
    r6_p6 = torch.zeros((6144, 4), dtype=torch.float64)
    for b_idx in range(4):
        s6_p6[:, b_idx] = 2304.0 + (b_idx + 2) * 331_776.0
        r6_p6[:, b_idx] = 0.0625 * s6_p6[:, b_idx]
    d6_p6[0, 0] = 0.0001
    d6_p6[1, 0] = math.nextafter(0.0001, 1.0)
    min_b_p6 = float(s6_p6[:, 0].sum().item())
    ch6_p6, _, _, info6_p6 = exact_rd.solve_discrete_lagrangian(
        d6_p6,
        s6_p6,
        r6_p6,
        budget_bytes=min_b_p6 + 331_776.0,
        bw_tradeoff_beta=0.35 / 0.0625,
        storage_unit_bytes=331_776.0,
        return_info=True,
        require_exact=True,
    )
    assert ch6_p6[:2].tolist() == [0, 1] and info6_p6["exact_dp"] is True

    # 8c. Generic storage API: int64 2**53+1 > 2**53 rejected (no float64 rounding!) & units > 10**15 work!
    with pytest.raises(ValueError, match="exceeds budget"):
        exact_rd.solve_discrete_lagrangian(
            torch.tensor([[0.0]], dtype=torch.float64),
            torch.tensor([[(1 << 53) + 1]], dtype=torch.int64),
            torch.tensor([[0.0]], dtype=torch.float64),
            budget_bytes=(1 << 53),
            require_exact=True,
        )
    ch_huge, uu_huge, v_huge, info_huge = exact_rd.solve_mckp_exact_reduced(
        torch.tensor([[3.0, 1.0]], dtype=torch.float64),
        torch.tensor([[0, 10**15 + 1]], dtype=torch.int64),
        10**15 + 1,
        require_exact=True,
    )
    assert ch_huge.tolist() == [1] and uu_huge == 10**15 + 1 and v_huge == 1.0 and info_huge["exact_dp"] is True

    # 3. Pairwise reuse-fits overlap check catches mismatch between source 2 and source 3 (not only vs source 1)!
    d_a, d_b, d_c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    for d in (d_a, d_b, d_c):
        d.mkdir()
    tbl_sha = "f" * 64
    for part in ("gate-up", "down"):
        save_file({"experts": torch.tensor([0], dtype=torch.int32), "scale": torch.tensor([1.0])}, d_a / f"layer0.{part}.fit-t0.b2.safetensors", metadata={"table_sha256": tbl_sha})
        save_file({"experts": torch.tensor([1], dtype=torch.int32), "scale": torch.tensor([2.0])}, d_b / f"layer0.{part}.fit-t1.b2.safetensors", metadata={"table_sha256": tbl_sha})
        save_file({"experts": torch.tensor([1], dtype=torch.int32), "scale": torch.tensor([9.0])}, d_c / f"layer0.{part}.fit-t2.b2.safetensors", metadata={"table_sha256": tbl_sha})
    with pytest.raises(SystemExit, match="non-bit-identical"):
        exact_rd._scan_reuse_fits([f"{d_a}:t0", f"{d_b}:t1", f"{d_c}:t2"], num_layers=1, num_experts=2)


def test_bank_namespace_isolation_block5_range_int_bits_and_symlink_safety(tmp_path: Path) -> None:
    cfg = _tiny_cfg()
    cache = tmp_path / "cut-cache"
    cache.mkdir()
    tbl = torch.randn((512, 2), dtype=torch.float32)
    t_sha2 = trellis_code.table_hash(tbl)

    # Place BOTH uniform bank `v2` AND assembled arms (`v2-base-*` legacy prefix + `arm-base-*`) in the same cache!
    for tag in ("v2", "v2-base-12345678", "arm-base-12345678"):
        for part, rows, cols in (("gate-up", 32, 32), ("down", 32, 16)):
            save_file(
                {
                    "experts": torch.tensor([0, 1], dtype=torch.int32),
                    "scale": torch.ones(2, dtype=torch.float32),
                    "start_state": torch.zeros((2, rows), dtype=torch.uint8),
                    "plane.0": torch.zeros((2, rows, cols // 8), dtype=torch.uint8),
                    "plane.1": torch.zeros((2, rows, cols // 8), dtype=torch.uint8),
                },
                cache / f"layer0.{part}.fit-{tag}.b2.safetensors",
                metadata={"table_sha256": t_sha2},
            )

    # verify_uniform_bank(bits=2) MUST succeed cleanly without treating `fit-v2-base-*` or `fit-arm-base-*` as stray!
    bfiles = rv2.rp.verify_uniform_bank(
        cache, bits=2, part="down", num_layers=1, num_experts=2, expected_table_sha256=t_sha2
    )
    assert [p.name for p in bfiles] == ["layer0.down.fit-v2.b2.safetensors"]

    # _unlink_tag_shards(cache, "v2", part="down") MUST delete ONLY `fit-v2` and NEVER touch `v2-base-*` or `arm-base-*`!
    rv2._unlink_tag_shards(cache, "v2", part="down")
    assert not (cache / "layer0.down.fit-v2.b2.safetensors").exists()
    assert (cache / "layer0.down.fit-v2-base-12345678.b2.safetensors").is_file()
    assert (cache / "layer0.down.fit-arm-base-12345678.b2.safetensors").is_file()

    # verify_dense_b5c MUST reject block5 code=16 (would wrap to -16 in dense_hip.cuh 5-bit packing)!
    dense_shapes = rv2.rp.expected_dense_b5c_shapes(cfg)
    dense_tensors, dense_meta = {}, {}
    for tname, (r, c) in dense_shapes.items():
        dense_tensors[f"{tname}.numbers"] = torch.zeros((r, c), dtype=torch.int8)
        dense_tensors[f"{tname}.scales"] = torch.ones((r, c // 32), dtype=torch.float16)
        dense_meta[f"{tname}.grid"] = "block5"
        dense_meta[f"{tname}.group"] = "32"
    dense_tensors["unembed.weight.numbers"][0, 0] = 16
    bad_dense = tmp_path / "dense.fit-attn-b5c-out-b5c.safetensors"
    save_file(dense_tensors, bad_dense, metadata=dense_meta)
    with pytest.raises(ValueError, match="out of \\[-15, 15\\]"):
        rv2.rp.verify_dense_b5c(bad_dense, config=cfg)

    # verify_whole_expert_production_contract MUST reject non-integer bit entry `3.9` in bits_json!
    dense_tensors["unembed.weight.numbers"][0, 0] = 15
    save_file(dense_tensors, cache / "dense.fit-attn-b5c-out-b5c.safetensors", metadata=dense_meta)
    for b in (2, 3, 4, 5):
        tb = tbl if b == 2 else torch.randn((512, 1 << (b - 1)), dtype=torch.float32)
        save_file(
            {"table": tb},
            cache / f"trellis-table-{b}bit.safetensors",
            metadata={"fit_db": f"{6.0 * b:.1f}", "held_out_db": f"{6.0 * b - 0.5:.1f}"},
        )
    bad_bits = tmp_path / "bad_bits.json"
    bad_bits.write_text(json.dumps({"experts": {"layer0.gate-up": [2.9, 2], "layer0.down": [2, 2]}}))
    with pytest.raises(RuntimeError, match="non-integer bit"):
        rv2.verify_whole_expert_production_contract(
            export_dir=cache,
            expert_tag="arm-base-12345678",
            dense_filename="dense.fit-attn-b5c-out-b5c.safetensors",
            config=cfg,
            bits_json_path=bad_bits,
        )

    # Symlink rejection BEFORE resolve catches symlinked export targets AND symlinked parent directories!
    real_dir = tmp_path / "real_target"
    real_dir.mkdir()
    sym_dir = tmp_path / "sym_export"
    sym_dir.symlink_to(real_dir)
    with pytest.raises(ValueError, match="Refusing symlink"):
        rv2.validate_v2_export_dir_safety(sym_dir, protected_roots=[tmp_path / "other"])
    with pytest.raises(ValueError, match="Refusing symlink"):
        rv2.validate_v2_export_dir_safety(sym_dir / "child", protected_roots=[tmp_path / "other"])


def test_hip_loader_weight_accounting_and_strict_905_cap() -> None:
    # Check exact HIP fixed loader bytes on real Inkling-2-Mini checkpoint when configured via INKLING_MODEL_DIR!
    env_model_dir = os.environ.get("INKLING_MODEL_DIR", "").strip()
    if not env_model_dir:
        return
    real_model = Path(env_model_dir)
    if (real_model / "config.json").is_file() and (real_model / "model-00001-of-00001.safetensors").is_file():
        cfg = rv2.read_text_config(real_model)
        fixed_b = rv2.compute_hip_fixed_loader_weight_bytes(real_model / "model-00001-of-00001.safetensors", cfg)
        assert fixed_b == 838_116_352, f"Expected exact 838,116,352 B HIP fixed bytes, got {fixed_b}"

        # Verify 8.22 exceeds 9.05 GB weights-only (~9.058 GB), whereas strict cap 9.05 GB caps experts <= 8,211,883,648 B!
        overhead = cfg.num_layers * cfg.experts * (2 * cfg.expert_intermediate_size + cfg.hidden_size)
        dn_step = (cfg.hidden_size * cfg.expert_intermediate_size) // 8
        u_822 = (int(8.22e9) - overhead) // dn_step
        assert overhead + u_822 * dn_step + fixed_b > 9.05e9
        cap_exp = int(9.05e9) - fixed_b
        u_cap = (cap_exp - overhead) // dn_step
        assert overhead + u_cap * dn_step + fixed_b <= 9.05e9


def test_teacher_final_receipt_and_joint_metadata_strictness(tmp_path: Path) -> None:
    # 1. Checkpoint-bound teacher-final verification catches shape mismatch, foreign checkpoint SHA, and file tampering!
    ids_p = tmp_path / "eval.ids"
    ids_p.write_text("1 2 3 4 5\n6 7 8 9\n")
    docs = rv2.rp.read_ids_documents(ids_p)
    ids_sha = rv2.rp.sha256_file(ids_p)

    tf_p = tmp_path / "ref.final.safetensors"
    rec_p = tmp_path / "ref.final.receipt.json"
    meta = {
        "ids_sha256": ids_sha,
        "cut": "[]",
        "made": json.dumps({"fast_bf16": True}),
        "settings": json.dumps({"round_expert_inputs": False, "round_to_bfloat16": True, "reversed_expert_sum_layers": []}),
    }
    save_file(
        {"final.0": torch.zeros((4, 32), dtype=torch.bfloat16), "final.1": torch.zeros((3, 32), dtype=torch.bfloat16)},
        tf_p,
        metadata=meta,
    )
    rv2.rp.atomic_write_json(
        rec_p,
        {
            "schema": rv2.TEACHER_FINAL_RECEIPT_SCHEMA,
            "active_checkpoint_sha256": "1" * 64,
            "active_config_sha256": "2" * 64,
            "ids_sha256": ids_sha,
            "docs": 2,
            "hidden_size": 32,
            "final_file": tf_p.name,
            "final_sha256": rv2.rp.sha256_file(tf_p),
        },
    )
    assert rv2._verify_teacher_final_with_receipt(
        tf_p, rec_p, docs=docs, hidden_size=32, expected_ids_sha256=ids_sha, expected_active_ckpt_sha256="1" * 64, expected_active_cfg_sha256="2" * 64
    )
    # Foreign checkpoint SHA MUST fail!
    assert not rv2._verify_teacher_final_with_receipt(
        tf_p, rec_p, docs=docs, hidden_size=32, expected_ids_sha256=ids_sha, expected_active_ckpt_sha256="9" * 64, expected_active_cfg_sha256="2" * 64
    )
    # Wrong hidden_size MUST fail!
    assert not rv2._verify_teacher_final_with_receipt(
        tf_p, rec_p, docs=docs, hidden_size=64, expected_ids_sha256=ids_sha, expected_active_ckpt_sha256="1" * 64, expected_active_cfg_sha256="2" * 64
    )

    # 2. fit_joint_scales._load_doc_metadata MUST fail closed on misaligned sibling .jsonl row count!
    bad_ids = tmp_path / "cal_bad.ids"
    bad_jsonl = tmp_path / "cal_bad.jsonl"
    bad_ids.write_text("1 2 3\n4 5 6\n")
    bad_jsonl.write_text('{"pillar": "pA"}\n')  # only 1 row for 2 docs!
    with pytest.raises(ValueError, match="row count mismatch"):
        fit_joint_scales._load_doc_metadata(bad_ids, [[1, 2, 3], [4, 5, 6]], None)

    # 3. Multi-pillar validation diversity gate fails closed when val covers only 1 of 2 surviving pillars!
    p_ids = tmp_path / "cal_pil.ids"
    p_jsonl = tmp_path / "cal_pil.jsonl"
    docs_l = [list(range(1000 + i * 200, 1000 + i * 200 + 80)) for i in range(10)]
    # 9 docs in pA, 1 doc in pB -> pB has only 1 doc so goes to train, leaving val with only 1 pillar!
    metas_l = [{"pillar": "pA", "source_id": "s1", "is_chat": False} for _ in range(9)] + [
        {"pillar": "pB", "source_id": "s2", "is_chat": False}
    ]
    p_ids.write_text("\n".join(" ".join(map(str, d)) for d in docs_l) + "\n")
    p_jsonl.write_text("\n".join(json.dumps(m) for m in metas_l) + "\n")
    with pytest.raises(fit_joint_scales.InsufficientJointCoverageError, match="known-pillar diversity"):
        fit_joint_scales.select_stratified_documents(
            p_ids, max_tokens=100_000, min_train_docs=4, min_val_docs=1, min_val_tokens=50, min_val_pillars=2
        )

    # Astra Pass 3 B4 reproduction: 24 disjoint docs with NO metadata -> 0 known pillars -> MUST fail coverage!
    nometa_ids = tmp_path / "nometa24.ids"
    docs_24 = [list(range(20_000 + i * 5000, 20_000 + i * 5000 + 4097)) for i in range(24)]
    nometa_ids.write_text("\n".join(" ".join(map(str, d)) for d in docs_24) + "\n")
    with pytest.raises(fit_joint_scales.InsufficientJointCoverageError, match="known-pillar diversity"):
        fit_joint_scales.select_stratified_documents(nometa_ids, max_tokens=262_144)

    # require_metadata=True refuses missing explicit metadata (even if sibling exists), missing num_tokens, wrong num_tokens, or null/unknown source_id!
    sib_jsonl = tmp_path / "nometa24.jsonl"
    sib_jsonl.write_text(
        "\n".join(json.dumps({"pillar": "pA" if i < 12 else "pB", "source_id": f"src_{i}", "num_tokens": 4097}) for i in range(24))
        + "\n"
    )
    with pytest.raises(ValueError, match="Verified --metadata-jsonl is required"):
        fit_joint_scales.select_stratified_documents(nometa_ids, max_tokens=262_144, require_metadata=True)
    bad_nt = tmp_path / "bad_nt.jsonl"
    bad_nt.write_text(
        "\n".join(json.dumps({"pillar": "pA" if i < 12 else "pB", "source_id": f"src_{i}", "num_tokens": 999}) for i in range(24))
        + "\n"
    )
    with pytest.raises(ValueError, match="alignment mismatch"):
        fit_joint_scales.select_stratified_documents(
            nometa_ids, max_tokens=262_144, metadata_jsonl=bad_nt, require_metadata=True
        )
    null_src_jsonl = tmp_path / "null_src.jsonl"
    null_src_jsonl.write_text(
        "\n".join(json.dumps({"pillar": "pA" if i < 12 else "pB", "source_id": None, "num_tokens": 4097}) for i in range(24))
        + "\n"
    )
    with pytest.raises(ValueError, match="missing/'unknown' source_id"):
        fit_joint_scales.select_stratified_documents(
            nometa_ids, max_tokens=262_144, metadata_jsonl=null_src_jsonl, require_metadata=True
        )
    tr_ok, va_ok, ok_meta = fit_joint_scales.select_stratified_documents(
        nometa_ids, max_tokens=262_144, metadata_jsonl=sib_jsonl, require_metadata=True
    )
    assert len(tr_ok) >= 8 and len(va_ok) >= 4
    # Consumed-bytes provenance binding catches any disk mutation between startup and Stage 7B!
    assert ok_meta["ids_sha256"] == rv2.rp.sha256_file(nometa_ids)
    assert ok_meta["metadata_sha256"] == rv2.rp.sha256_file(sib_jsonl)
    assert ok_meta["extra_pairs_sha256"] == []
    assert ok_meta["exclude_ids_sha256"] == []
    rv2._verify_joint_report_consumed_inputs(
        {"data": ok_meta},
        expected_cal_ids_sha256=rv2.rp.sha256_file(nometa_ids),
        expected_cal_jsonl_sha256=rv2.rp.sha256_file(sib_jsonl),
        expected_extra_pairs_sha256=[],
        expected_exclude_ids_sha256=[],
    )
    with pytest.raises(RuntimeError, match="extra_pairs_sha256 mismatch"):
        rv2._verify_joint_report_consumed_inputs(
            {"data": ok_meta},
            expected_cal_ids_sha256=rv2.rp.sha256_file(nometa_ids),
            expected_cal_jsonl_sha256=rv2.rp.sha256_file(sib_jsonl),
            expected_extra_pairs_sha256=[{"ids_sha256": "a" * 64, "metadata_sha256": "b" * 64}],
            expected_exclude_ids_sha256=[],
        )

    # Astra Pass 4 B4 counterexample: JSON `null` and `[]` MUST NOT coerce into known pillars "None" / "[]" !
    null_list_jsonl = tmp_path / "null_list.jsonl"
    null_list_jsonl.write_text(
        "\n".join(json.dumps({"pillar": None if i < 12 else [], "num_tokens": 4097}) for i in range(24)) + "\n"
    )
    with pytest.raises(ValueError, match="missing/'unknown' pillar|non-string pillar"):
        fit_joint_scales.select_stratified_documents(
            nometa_ids, max_tokens=262_144, metadata_jsonl=null_list_jsonl, require_metadata=True
        )
    with pytest.raises(fit_joint_scales.InsufficientJointCoverageError, match="known-pillar diversity"):
        fit_joint_scales.select_stratified_documents(
            nometa_ids, max_tokens=262_144, metadata_jsonl=null_list_jsonl, require_metadata=False
        )


def test_end_to_end_rd_resume_score_export_and_second_budget_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise REAL `run_refit_v2` across:
    1) `--stages rd` standalone resume (verifying P1 #3 `need_dense` fix),
    2) `--stages score,export` (full Stage 8 -> Stage 9 cryptographic binding + HIP loader weight cap + SHA256SUMS),
    3) Second-budget `--stages banks,rd` verifying uniform banks `v2..v5` AND first budget's `arm-*` packs stay 100% intact!
    """
    cfg = _tiny_cfg()
    monkeypatch.setattr(rv2.rp, "assert_inkling2_architecture", lambda c: (int(c.num_layers), int(c.experts)))
    monkeypatch.setattr(rv2, "compute_hip_fixed_loader_weight_bytes", lambda _ckpt, _cfg: 1000)

    # 1. Create tiny pristine base model + config.json + public data dir with valid receipt.
    model_dir = tmp_path / "base_model"
    model_dir.mkdir()
    cfg_dict = {
        "eos_token_id": 0,
        "text_config": {
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "vocab_size": 64,
            "unpadded_vocab_size": 64,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "d_rel": 8,
            "rel_extent": 16,
            "sliding_window_size": 16,
            "log_scaling_n_floor": 16,
            "log_scaling_alpha": 0.1,
            "rms_norm_eps": 1e-6,
            "qk_l2_clip_threshold": 10.0,
            "rel_l2_clip_threshold": 10.0,
            "sconv_kernel_size": 4,
            "final_logit_softcapping": 30.0,
            "n_layers_per_attn_res_block": 1,
            "n_routed_experts": 2,
            "num_experts_per_tok": 1,
            "intermediate_size": 16,
            "mlp_gate_softcap": 10.0,
            "mlp_up_softcap": 10.0,
            "route_scale": 1.0,
            "local_layer_ids": [],
            "loop_config": {
                "core_start": 0,
                "core_end": 0,
                "num_passes": 1,
                "gate_rank": 8,
            },
        },
    }
    cfg_path = model_dir / "config.json"
    cfg_path.write_text(json.dumps(cfg_dict))
    ckpt_path = model_dir / "model-00001-of-00001.safetensors"
    save_file({"model.llm.embed_norm.weight": torch.ones(32, dtype=torch.bfloat16)}, ckpt_path)
    ckpt_sha = rv2.rp.sha256_file(ckpt_path)
    cfg_sha = rv2.rp.sha256_file(cfg_path)

    data_dir = tmp_path / "pub_data"
    data_dir.mkdir()
    (data_dir / "public_long1_cal.ids").write_text("1 2 3 4 5 6\n7 8 9 10 11 12\n")
    (data_dir / "public_long1_cal.jsonl").write_text(
        '{"pillar":"pA","source_id":"s1","is_chat":false,"num_tokens":6}\n'
        '{"pillar":"pB","source_id":"s2","is_chat":false,"num_tokens":6}\n'
    )
    (data_dir / "public_probe.ids").write_text("1 2 3 4 5\n200000 10 200001 20 21 200006\n")
    (data_dir / "public_probe.jsonl").write_text('{"is_chat":false}\n{"is_chat":true}\n')
    (data_dir / "public_held1_raw.ids").write_text("1 2 3 4 5\n6 7 8 9 10\n")
    (data_dir / "public_held1_replies.ids").write_text("200000 10 11 200001 20 21 200006\n")
    files_map = {p.name: rv2.rp.sha256_file(p) for p in sorted(data_dir.iterdir())}
    (data_dir / "DATASET_PROVENANCE_RECEIPT.json").write_text(
        json.dumps({"schema_version": "test", "files_sha256": files_map})
    )

    work_root = tmp_path / "work"
    export1 = tmp_path / "export_b1"

    def _make_args(*, stages: str, target_gb: float, max_loader_gb: float, export_dir: Path | None):
        ap = rv2.build_arg_parser()
        cli = [
            "--model-dir", str(model_dir),
            "--data-dir", str(data_dir),
            "--work-root", str(work_root),
            "--expected-base-sha256", ckpt_sha,
            "--expected-config-sha256", cfg_sha,
            "--allow-offline",
            "--skip-disk-check",
            "--no-dense-hscale",
            "--no-refine-scale",
            "--no-joint-scales",
            "--no-price-native-nvfp4",
            "--bw-mode", "legacy_visits",
            "--target-expert-gb", str(target_gb),
            "--max-loader-weight-gb", str(max_loader_gb),
            "--stages", stages,
        ]
        if export_dir is not None:
            cli.extend(["--export-dir", str(export_dir)])
        return ap.parse_args(cli)

    # Compute exact IDs via preflight first, then seed verified upstream shared artifacts (tables, stats, dense, banks, sens, rd_costs).
    args1_rd = _make_args(stages="rd", target_gb=0.0005, max_loader_gb=0.001, export_dir=export1)
    # Verify honest offline provenance on custom non-default local snapshot (never launders unverified CLI revision!).
    local_meta = rv2._stage0_verify_base_model(
        base_model_dir=model_dir,
        model_repo=args1_rd.model_repo,
        model_revision=args1_rd.model_revision,
        allow_offline=True,
        require_pristine=False,
        expected_base_sha256=ckpt_sha,
        expected_config_sha256=cfg_sha,
    )
    assert local_meta["provenance_source"] == "local_content_sha256_only_no_hf_manifest"
    assert local_meta["resolved_model_sha"] == f"local-sha256:{ckpt_sha[:40]}"
    assert "hf_lfs_checkpoint_sha256" not in local_meta
    resolved_sha = str(local_meta["resolved_model_sha"])

    # Seed shared_fit_id & upstream artifacts identically to run_refit_v2.
    _, receipt_sha, ids_sha = rv2.rp.verify_public_data_receipt(data_dir)
    shared_fit_id = rv2._compute_digest_id(
        {
            "schema": rv2.SCHEMA,
            "model_repo": args1_rd.model_repo,
            "resolved_model_sha": resolved_sha,
            "active_checkpoint_sha256": ckpt_sha,
            "active_config_sha256": cfg_sha,
            "receipt_sha256": receipt_sha,
            "cal_ids_sha256": ids_sha["public_long1_cal.ids"],
            "scale_multipliers": rv2.rp.SCALE_MULTS,
            "fit_block": rv2.rp.FIT_BLOCK_COLUMNS,
            "fit_look_ahead": rv2.rp.FIT_LOOK_AHEAD,
            "sculpt_t3": False,
            "basis_sha256": None,
            "loop_alpha": None,
            "coda_alpha": None,
        }
    )
    assert len(shared_fit_id) == 32
    shared_root = work_root / "shared" / shared_fit_id
    cut_cache = shared_root / "cut-cache"
    shared_work = shared_root / "work"
    eval_cache = shared_root / "eval-cache"
    stats_dir = cut_cache / "statistics" / rv2.STATS_NAME
    for d in (cut_cache, shared_work, eval_cache, stats_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Tables b=2..5 + TABLES_MANIFEST.json
    t_shas, built_t = {}, {}
    for b in (2, 3, 4, 5):
        tbl = torch.randn((512, 1 << (b - 1)), dtype=torch.float32)
        tp = cut_cache / f"trellis-table-{b}bit.safetensors"
        save_file({"table": tbl}, tp, metadata={"fit_db": f"{6.0 * b:.1f}", "held_out_db": f"{6.0 * b - 0.5:.1f}"})
        f_sha, t_sha = rv2.rp.verify_trellis_table(tp, b)
        t_shas[b] = t_sha
        built_t[str(b)] = {"file_sha256": f_sha, "table_sha256": t_sha}
    rv2.rp.atomic_write_json(
        cut_cache / "TABLES_MANIFEST.json",
        {"resolved_model_sha": resolved_sha, "checkpoint_sha256": ckpt_sha, "tables": built_t},
    )

    # Stats packed_moments_v2 + STATS_RECEIPT.json
    save_file(
        {
            "gate_up_triu": torch.ones((2, 32 * 33 // 2), dtype=torch.float32),
            "down_triu": torch.ones((2, 16 * 17 // 2), dtype=torch.float32),
            "tokens": torch.tensor([6.0, 6.0], dtype=torch.float64),
            "weight": torch.tensor([6.0, 6.0], dtype=torch.float64),
            "weight_squared": torch.tensor([6.0, 6.0], dtype=torch.float64),
            "union_k2": torch.tensor([3.0, 3.0], dtype=torch.float64),
            "union_k3": torch.tensor([2.0, 2.0], dtype=torch.float64),
            "union_k4": torch.tensor([1.0, 1.0], dtype=torch.float64),
        },
        stats_dir / "layer00.moments.safetensors",
    )
    save_file({k: torch.eye(32, dtype=torch.float64) for k in ("query", "key", "value", "output")}, stats_dir / "layer00.attention.safetensors")
    save_file({"final": torch.eye(32, dtype=torch.float64)}, stats_dir / "final.safetensors")
    (stats_dir / "manifest.json").write_text(
        json.dumps(
            {
                "format": "packed_moments_v2",
                "dense_only": False,
                "num_layers": 1,
                "num_experts": 2,
                "tokens": 12,
                "documents": 2,
                "union_batches": {"2": 6, "3": 4, "4": 2},
            }
        )
    )
    stats_rec_sha = rv2.rp.write_stats_receipt(
        stats_dir, num_layers=1, run_id=shared_fit_id, ids_sha256=ids_sha["public_long1_cal.ids"], documents=2, tokens=12
    )

    # Dense b5c + DENSE_RECEIPT.json
    dense_p = cut_cache / f"dense.fit-{rv2.DENSE_BASE_TAG}.safetensors"
    dt, dm = {}, {}
    for tn, (r, c) in rv2.rp.expected_dense_b5c_shapes(cfg).items():
        dt[f"{tn}.numbers"] = torch.zeros((r, c), dtype=torch.int8)
        dt[f"{tn}.scales"] = torch.ones((r, c // 32), dtype=torch.float16)
        dm[f"{tn}.grid"] = "block5"
        dm[f"{tn}.group"] = "32"
    save_file(dt, dense_p, metadata=dm)
    dense_sha = rv2.rp.verify_dense_b5c(dense_p, config=cfg)
    rv2.rp.atomic_write_json(
        shared_work / "DENSE_RECEIPT.json",
        {"run_id": shared_fit_id, "stats_receipt_sha256": stats_rec_sha, "dense_file": dense_p.name, "sha256": dense_sha, "matrices": 7},
    )

    # Canonical unpolished uniform banks v2..v5 + receipts
    bank_files_by_b: dict[int, list[Path]] = {}
    for b in (2, 3, 4, 5):
        bank_files_by_b[b] = []
        for part, rows, cols in (("gate-up", 32, 32), ("down", 32, 16)):
            fp = cut_cache / f"layer0.{part}.fit-v{b}.b{b}.safetensors"
            pl_dict = {
                "experts": torch.tensor([0, 1], dtype=torch.int32),
                "scale": torch.ones(2, dtype=torch.float32),
                "start_state": torch.zeros((2, rows), dtype=torch.uint8),
                **{f"plane.{k}": torch.zeros((2, rows, cols // 8), dtype=torch.uint8) for k in range(b)},
            }
            save_file(pl_dict, fp, metadata={"table_sha256": t_shas[b]})
            bf = rv2.rp.verify_uniform_bank(cut_cache, bits=b, part=part, num_layers=1, num_experts=2, expected_table_sha256=t_shas[b])
            rv2.rp.write_uniform_bank_receipt(
                shared_work, bits=b, part=part, run_id=shared_fit_id, stats_receipt_sha256=stats_rec_sha, table_sha256=t_shas[b], bank_files=bf
            )
            bank_files_by_b[b].extend(bf)

    v23_digest, _ = rv2.rp.digest_file_map(bank_files_by_b[2] + bank_files_by_b[3])
    all_banks_digest, _ = rv2.rp.digest_file_map([p for b in (2, 3, 4, 5) for p in bank_files_by_b[b]])

    # Shared RD costs + receipt
    costs_st = shared_work / "rd_v2_costs.safetensors"
    costs_t = torch.tensor([[[[4.0, 2.0, 1.0, 0.5], [3.5, 1.8, 0.9, 0.4]], [[2.0, 1.0, 0.5, 0.25], [1.8, 0.9, 0.4, 0.2]]]], dtype=torch.float64)
    save_file({"costs": costs_t}, costs_st)
    rv2.rp.atomic_write_json(
        shared_work / "RD_COSTS_RECEIPT.json",
        {
            "shared_fit_id": shared_fit_id,
            "stats_receipt_sha256": stats_rec_sha,
            "uniform_banks_sha256": all_banks_digest,
            "costs_sha256": rv2.rp.sha256_file(costs_st),
        },
    )

    # Budget-independent shared sensitivity JSON under eval-cache
    sens_cache_id = rv2._compute_digest_id(
        {
            "shared_fit_id": shared_fit_id,
            "probe_ids_sha256": ids_sha["public_probe.ids"],
            "probe_jsonl_sha256": ids_sha["public_probe.jsonl"],
            "dense_sha256": dense_sha,
            "v2_v3_banks_sha256": v23_digest,
            "use_deployed_dense": True,
            "include_assistant": True,
            "max_positions_per_doc": 0,
        }
    )
    rv2.rp.atomic_write_json(
        eval_cache / f"sens_v2_{sens_cache_id}.json",
        {
            "schema": rv2.SENSITIVITY_V2_SCHEMA,
            "sens_cache_id": sens_cache_id,
            "use_deployed_dense": True,
            "include_assistant": True,
            "max_positions_per_doc": 0,
            "probe_ids_sha256": ids_sha["public_probe.ids"],
            "probe_jsonl_sha256": ids_sha["public_probe.jsonl"],
            "dense_sha256": dense_sha,
            "v2_v3_banks_sha256": v23_digest,
            "raw_positions": 4,
            "asst_positions": 4,
            "table_sha256": {"2": t_shas[2], "3": t_shas[3]},
            "parts": {
                "layer0.gate-up": {"delta_kl_3_to_2": 0.01, "delta_kl_raw": 0.01, "kl_v2": 0.02},
                "layer0.down": {"delta_kl_3_to_2": 0.008, "delta_kl_raw": 0.008, "kl_v2": 0.018},
            },
        },
    )

    # Intercept ONLY `cut.score` subprocess calls to write deterministic teacher finals / score JSONs;
    # let `cut.exact_rd assemble` run FOR REAL via Python!
    real_run_sub = rv2.rp._run_subprocess

    def _fake_sub(cmd: list[str], env: dict[str, str], *, capture: bool = False):
        if len(cmd) >= 3 and cmd[1] == "-m" and cmd[2] == "cut.score":
            res_dir = Path(env["INKLING_CUT_RESULTS"])
            res_dir.mkdir(parents=True, exist_ok=True)
            name = cmd[3]
            ids_p = Path(cmd[cmd.index("--ids") + 1])
            docs = rv2.rp.read_ids_documents(ids_p)
            ids_h = rv2.rp.sha256_file(ids_p)
            if "--save-final" in cmd:
                fdict = {f"final.{i}": torch.zeros((len(d) - 1, 32), dtype=torch.bfloat16) for i, d in enumerate(docs)}
                meta = {
                    "ids_sha256": ids_h,
                    "cut": "[]",
                    "made": json.dumps({"fast_bf16": True}),
                    "settings": json.dumps({"round_expert_inputs": False, "round_to_bfloat16": True, "reversed_expert_sum_layers": []}),
                }
                save_file(fdict, res_dir / f"{name}.final.safetensors", metadata=meta)
            else:
                teacher_name = cmd[cmd.index("--teacher") + 1]
                assert (res_dir / f"{teacher_name}.final.safetensors").is_file()
                total_pos = sum(len(d) - 1 for d in docs)
                rep: dict = {"name": name, "positions": total_pos, "kl": 0.009, "agree": 0.97}
                if "replies" in name:
                    asst_pos = sum(sum(assistant_target_mask(d)) for d in docs)
                    rep["assistant"] = {"positions": asst_pos, "kl": 0.011, "agree": 0.965}
                (res_dir / f"{name}.json").write_text(json.dumps(rep))
            return None
        return real_run_sub(cmd, env, capture=capture)

    monkeypatch.setattr(rv2.rp, "_run_subprocess", _fake_sub)

    # Step 1: Standalone `--stages rd` resume MUST succeed (P1 #3 regression test) using FULL 32-char assembly_id!
    out_rd = rv2.run_refit_v2(args1_rd)
    asm1_id = out_rd["assembly_id"]
    assert len(asm1_id) == 32
    arm1_tag = f"arm-base-{asm1_id}"
    arm1_files = rv2._tag_shard_paths(cut_cache, arm1_tag)
    assert len(arm1_files) > 0
    arm1_shas_before = {p: rv2.rp.sha256_file(p) for p in arm1_files}
    all_bank_shas_before = {
        p: rv2.rp.sha256_file(p)
        for b in (2, 3, 4, 5)
        for p in rv2._tag_shard_paths(cut_cache, f"v{b}")
    }
    assert len(all_bank_shas_before) == 8

    # Seed first-budget challenger-arm shards (dense hs-*, arm-refsc-*, arm-polish-*, arm-joint-*) so
    # isolation verification covers BOTH base-arm AND every challenger-arm namespace!
    challenger_shas_before: dict[Path, str] = {}
    hs_dense_p = cut_cache / f"dense.fit-hs-{asm1_id}.safetensors"
    shutil.copy2(dense_p, hs_dense_p)
    challenger_shas_before[hs_dense_p] = rv2.rp.sha256_file(hs_dense_p)
    for ch_prefix in ("arm-refsc", "arm-polish", "arm-joint"):
        ch_tag = f"{ch_prefix}-{asm1_id}"
        for src_p in arm1_files:
            dst_p = cut_cache / src_p.name.replace(f".fit-{arm1_tag}.", f".fit-{ch_tag}.")
            shutil.copy2(src_p, dst_p)
            challenger_shas_before[dst_p] = rv2.rp.sha256_file(dst_p)
    assert len(challenger_shas_before) == 1 + 3 * len(arm1_files)

    # Step 2: `--stages score,export` produces verified export + SHA256SUMS + HIP loader weight accounting!
    out_exp = rv2.run_refit_v2(_make_args(stages="score,export", target_gb=0.0005, max_loader_gb=0.001, export_dir=export1))
    assert out_exp["export"] is not None
    assert (export1 / "REFIT_V2_SUMMARY.json").is_file()
    assert (export1 / "SHA256SUMS").is_file()
    assert out_exp["export"]["hip_loader_weight_bytes_weights_only"] <= 1_000_000

    # Step 3: Second budget run with `--stages banks,rd` MUST preserve BYTE-IDENTICAL first-budget base + challenger `arm-*`/`hs-*` packs & ALL `v2..v5` banks!
    out_b2 = rv2.run_refit_v2(_make_args(stages="banks,rd", target_gb=0.0004, max_loader_gb=0.001, export_dir=None))
    asm2_id = out_b2["assembly_id"]
    assert len(asm2_id) == 32 and asm2_id != asm1_id
    for p, want_sha in arm1_shas_before.items():
        assert p.is_file(), f"Second-budget banks/rd deleted first assembly's shard: {p}"
        assert rv2.rp.sha256_file(p) == want_sha, f"Second-budget banks/rd mutated first assembly's shard: {p}"
    for p, want_sha in challenger_shas_before.items():
        assert p.is_file(), f"Second-budget banks/rd deleted first assembly's challenger shard: {p}"
        assert rv2.rp.sha256_file(p) == want_sha, f"Second-budget banks/rd mutated first assembly's challenger shard: {p}"
    for p, want_sha in all_bank_shas_before.items():
        assert p.is_file(), f"Second-budget banks/rd deleted uniform bank shard: {p}"
        assert rv2.rp.sha256_file(p) == want_sha, f"Second-budget banks/rd mutated uniform bank shard: {p}"
    assert len(rv2._tag_shard_paths(cut_cache, f"arm-base-{asm2_id}")) > 0

    # Step 4: Sub-1e-6 budget differences & swapped/duplicate-basename extra metadata pairs produce distinct assembly_ids,
    # and misaligned extra metadata fails immediately at --preflight-only!
    id_a = rv2._compute_digest_id({"target_expert_gb": 8.6100001})
    id_b = rv2._compute_digest_id({"target_expert_gb": 8.6100004})
    assert len(id_a) == 32 and id_a != id_b
    ex_d1, ex_d2 = tmp_path / "ex1", tmp_path / "ex2"
    ex_d1.mkdir()
    ex_d2.mkdir()
    # Deliberately identical basenames (`extra.ids` / `extra.jsonl`) in two directories!
    (ex_d1 / "extra.ids").write_text("1 2 3 4 5 6\n")
    (ex_d1 / "extra.jsonl").write_text('{"pillar":"pA","source_id":"sA","is_chat":false,"num_tokens":6}\n')
    (ex_d2 / "extra.ids").write_text("7 8 9 10 11 12\n")
    (ex_d2 / "extra.jsonl").write_text('{"pillar":"pB","source_id":"sB","is_chat":false,"num_tokens":6}\n')
    ap_ex = rv2.build_arg_parser()
    base_ex_cli = [
        "--model-dir", str(model_dir),
        "--data-dir", str(data_dir),
        "--work-root", str(work_root),
        "--expected-base-sha256", ckpt_sha,
        "--expected-config-sha256", cfg_sha,
        "--allow-offline",
        "--skip-disk-check",
        "--preflight-only",
    ]
    with pytest.raises(ValueError, match="--joint-extra-metadata-jsonl"):
        rv2.run_refit_v2(ap_ex.parse_args([*base_ex_cli, "--joint-extra-ids", str(ex_d1 / "extra.ids")]))

    pf_order1 = rv2.run_refit_v2(
        ap_ex.parse_args(
            [
                *base_ex_cli,
                "--joint-extra-ids", str(ex_d1 / "extra.ids"), str(ex_d2 / "extra.ids"),
                "--joint-extra-metadata-jsonl", str(ex_d1 / "extra.jsonl"), str(ex_d2 / "extra.jsonl"),
            ]
        )
    )
    pf_order2 = rv2.run_refit_v2(
        ap_ex.parse_args(
            [
                *base_ex_cli,
                "--joint-extra-ids", str(ex_d1 / "extra.ids"), str(ex_d2 / "extra.ids"),
                "--joint-extra-metadata-jsonl", str(ex_d2 / "extra.jsonl"), str(ex_d1 / "extra.jsonl"),
            ]
        )
    )
    assert len(pf_order1["joint_extra_pairs_sha256"]) == 2
    assert pf_order1["joint_extra_pairs_sha256"] != pf_order2["joint_extra_pairs_sha256"]
    assert rv2._compute_digest_id({"p": pf_order1["joint_extra_pairs_sha256"]}) != rv2._compute_digest_id(
        {"p": pf_order2["joint_extra_pairs_sha256"]}
    )

    # Misaligned extra metadata (wrong num_tokens) fails immediately at --preflight-only!
    bad_ex_meta = tmp_path / "bad_ex.jsonl"
    bad_ex_meta.write_text('{"pillar":"pA","source_id":"sA","is_chat":false,"num_tokens":99}\n')
    with pytest.raises(ValueError, match="alignment mismatch"):
        rv2.run_refit_v2(
            ap_ex.parse_args(
                [
                    *base_ex_cli,
                    "--joint-extra-ids", str(ex_d1 / "extra.ids"),
                    "--joint-extra-metadata-jsonl", str(bad_ex_meta),
                ]
            )
        )

    # Step 5: Compiled offline pin MUST reject repo/revision spoofing when bytes match pinned Inkling-2-Mini!
    monkeypatch.setattr(rv2.rp, "sha256_file", lambda p: rv2.PRISTINE_BASE_CHECKPOINT_SHA256 if p.name.endswith(".safetensors") else rv2.PRISTINE_BASE_CONFIG_SHA256)
    with pytest.raises(ValueError, match="mismatched --model-repo"):
        rv2._stage0_verify_base_model(
            base_model_dir=model_dir,
            model_repo="evil/spoofed-repo",
            model_revision=rv2.PINNED_MODEL_REV_DEFAULT,
            allow_offline=True,
            require_pristine=True,
            expected_base_sha256=rv2.PRISTINE_BASE_CHECKPOINT_SHA256,
            expected_config_sha256=rv2.PRISTINE_BASE_CONFIG_SHA256,
        )
    pin_ok = rv2._stage0_verify_base_model(
        base_model_dir=model_dir,
        model_repo=rv2.rp.MODEL_REPO_DEFAULT,
        model_revision=rv2.PINNED_MODEL_REV_DEFAULT,
        allow_offline=True,
        require_pristine=True,
        expected_base_sha256=rv2.PRISTINE_BASE_CHECKPOINT_SHA256,
        expected_config_sha256=rv2.PRISTINE_BASE_CONFIG_SHA256,
    )
    assert pin_ok["provenance_source"] == "compiled_offline_pin"
    assert pin_ok["resolved_model_sha"] == rv2.PINNED_MODEL_REV_DEFAULT
    assert pin_ok["hf_lfs_checkpoint_sha256"] == rv2.PRISTINE_BASE_CHECKPOINT_SHA256

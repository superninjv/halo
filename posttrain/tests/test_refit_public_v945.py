#!/usr/bin/env python3
"""CPU-only unit tests for standalone `posttrain/trellis/refit_public_v945.py`."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

TRELLIS_DIR = Path(__file__).resolve().parents[1] / "trellis"
if str(TRELLIS_DIR) not in sys.path:
    sys.path.insert(0, str(TRELLIS_DIR))

import refit_public_v945 as refit  # noqa: E402
from cut.grids import OUTPUT_TABLE  # noqa: E402
from cut.trellis import table_hash  # noqa: E402
from reference.config import TextConfig  # noqa: E402
from reference.model import CHECKPOINT_FILE, Settings  # noqa: E402


def _mini_config(num_layers: int = 2) -> TextConfig:
    return TextConfig(
        hidden_size=64,
        num_layers=num_layers,
        vocabulary_size=128,
        unpadded_vocabulary_size=96,
        query_heads=2,
        key_value_heads=1,
        head_size=32,
        relative_state_size=16,
        relative_extent=16,
        sliding_window=16,
        log_scaling_floor=8,
        log_scaling_alpha=1.0,
        rms_norm_epsilon=1e-6,
        query_key_clip=1.0,
        relative_clip=1.0,
        key_value_convolution_taps=4,
        final_logit_cap=30.0,
        layers_per_block=2,
        experts=4,
        experts_per_token=2,
        expert_intermediate_size=32,
        gate_cap=7.0,
        up_cap=7.0,
        route_scale=1.0,
        loop_start=0,
        loop_end=0,
        loop_passes=1,
        loop_gate_rank=4,
        sliding_layers=frozenset(),
        end_of_sequence_token=0,
    )


def _write_receipt_dir(tmp: Path, *, extra: dict | None = None) -> Path:
    data_dir = tmp / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for fname in refit.REQUIRED_IDS_FILES:
        p = data_dir / fname
        p.write_text("1 2 3 4 5\n6 7 8 9 10\n", encoding="utf-8")
        hashes[fname] = refit.sha256_file(p)
    probe_meta = data_dir / refit.PROBE_METADATA_FILE
    probe_meta.write_text(
        json.dumps({"split": "probe", "is_chat": False, "num_tokens": 5})
        + "\n"
        + json.dumps({"split": "probe", "is_chat": False, "num_tokens": 5})
        + "\n",
        encoding="utf-8",
    )
    hashes[refit.PROBE_METADATA_FILE] = refit.sha256_file(probe_meta)
    payload = {"zero_private_nc_nd_attestation": True, "files_sha256": hashes}
    if extra:
        payload.update(extra)
    (data_dir / "DATASET_PROVENANCE_RECEIPT.json").write_text(json.dumps(payload), encoding="utf-8")
    return data_dir


def test_deinterleave_gate_up_rows_exact_layout() -> None:
    e, inter, h = 2, 3, 4
    interleaved = torch.zeros((e, 2 * inter, h), dtype=torch.float32)
    for ei in range(e):
        for r in range(inter):
            interleaved[ei, 2 * r] = 100.0 * ei + r
            interleaved[ei, 2 * r + 1] = 100.0 * ei + 50 + r
    out = refit.deinterleave_gate_up_rows(interleaved)
    for ei in range(e):
        for r in range(inter):
            assert torch.all(out[ei, r] == 100.0 * ei + r)
            assert torch.all(out[ei, inter + r] == 100.0 * ei + 50 + r)


def test_receipt_verification_tamper_and_local_path_rejection(tmp_path: Path) -> None:
    data_dir = _write_receipt_dir(tmp_path)
    _, _, hashes = refit.verify_public_data_receipt(data_dir)
    assert set(hashes.keys()) == set(refit.REQUIRED_DATA_FILES)

    # Mount-independent local paths (including Colab `/content/drive/...`, `/tokenizer.json`, spaces, parens, and dict keys!)
    for idx, extra in enumerate(
        (
            {"source": "/"},
            {"source": "/etc"},
            {"source": "/2026"},
            {"source": "/-tmp"},
            {"source": "/workspace"},
            {"tokenizer": "/content/drive/MyDrive/private/tokenizer"},
            {"tokenizer": "/tokenizer.json"},
            {"tokenizer": "/My Drive/private/tokenizer"},
            {"tokenizer": "(/workspace/private/tokenizer)"},
            {"tokenizer": r"\\server\share\tokenizer"},
            {"tokenizer": r"C:\private\tokenizer"},
            {"/workspace/local_key": "ok"},
            {"notes": "https://huggingface.co/datasets/ok/repo and /vol/cache/x"},
        )
    ):
        bad_dir = _write_receipt_dir(tmp_path / f"bad_{idx}", extra=extra)
        with pytest.raises(ValueError, match="absolute local machine paths"):
            refit.verify_public_data_receipt(bad_dir)

    # Pure https:// URLs and normal ratios/identifiers MUST pass!
    url_dir = _write_receipt_dir(
        tmp_path / "url_ok",
        extra={"url": "https://huggingface.co/thinkingmachines/Inkling-2-Mini", "ratio": "85/15", "part": "gate/up"},
    )
    refit.verify_public_data_receipt(url_dir)

    (data_dir / "public_probe.ids").write_text("9 9 9 9\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        refit.verify_public_data_receipt(data_dir)


def test_run_id_architecture_and_offline_manifest_v2_pin(tmp_path: Path) -> None:
    ids = {k: "0" * 64 for k in refit.REQUIRED_IDS_FILES}
    with pytest.raises(ValueError, match="unpinned"):
        refit.compute_run_id(
            model_repo="thinkingmachines/Inkling-2-Mini",
            resolved_model_sha="main",
            checkpoint_sha256="a" * 64,
            receipt_sha256="b" * 64,
            ids_sha256=ids,
            target_expert_gb=8.610,
            bw_weight=1.0,
        )

    assert refit.assert_inkling2_architecture(SimpleNamespace(num_layers=24, experts=128)) == (24, 128)
    with pytest.raises(ValueError, match="Unsupported model architecture"):
        refit.assert_inkling2_architecture(SimpleNamespace(num_layers=12, experts=64))

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    cfg = model_dir / "config.json"
    ckpt = model_dir / CHECKPOINT_FILE
    cfg.write_text('{"num_layers": 24}', encoding="utf-8")
    save_file({"w": torch.zeros((2, 2))}, ckpt)
    sha_a, sha_b = "a" * 40, "b" * 40
    ckpt_sha = refit.sha256_file(ckpt)
    cfg_sha = refit.sha256_file(cfg)
    cfg_blob = refit.git_blob_sha1(cfg)

    # Legacy manifest (missing manifest_schema / hf_lfs_checkpoint_sha256) must fail closed!
    (model_dir / "HF_SNAPSHOT_MANIFEST.json").write_text(
        json.dumps(
            {
                "model_repo": "thinkingmachines/Inkling-2-Mini",
                "requested_revision": sha_a,
                "resolved_model_sha": sha_a,
                "config_sha256": cfg_sha,
                "checkpoint_sha256": ckpt_sha,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="legacy/unverified manifest schema"):
        refit.resolve_and_stage_model(
            model_dir, model_repo="thinkingmachines/Inkling-2-Mini", model_revision=sha_a, allow_offline=True
        )

    # Valid v2 manifest with pinned HF LFS SHA-256 + mandatory config_verification_mode passes for sha_a and rejects sha_b!
    (model_dir / "HF_SNAPSHOT_MANIFEST.json").write_text(
        json.dumps(
            {
                "manifest_schema": refit.HF_MANIFEST_SCHEMA,
                "model_repo": "thinkingmachines/Inkling-2-Mini",
                "requested_revision": sha_a,
                "resolved_model_sha": sha_a,
                "config_sha256": cfg_sha,
                "config_verification_mode": "git_blob_sha1",
                "hf_config_expected_digest": cfg_blob,
                "checkpoint_sha256": ckpt_sha,
                "hf_lfs_checkpoint_sha256": ckpt_sha,
            }
        ),
        encoding="utf-8",
    )
    meta = refit.resolve_and_stage_model(
        model_dir, model_repo="thinkingmachines/Inkling-2-Mini", model_revision=sha_a, allow_offline=True
    )
    assert meta["resolved_model_sha"] == sha_a
    with pytest.raises(RuntimeError, match="refusing to relabel"):
        refit.resolve_and_stage_model(
            model_dir, model_repo="thinkingmachines/Inkling-2-Mini", model_revision=sha_b, allow_offline=True
        )
    # Missing config_verification_mode must fail closed offline!
    (model_dir / "HF_SNAPSHOT_MANIFEST.json").write_text(
        json.dumps(
            {
                "manifest_schema": refit.HF_MANIFEST_SCHEMA,
                "model_repo": "thinkingmachines/Inkling-2-Mini",
                "requested_revision": sha_a,
                "resolved_model_sha": sha_a,
                "config_sha256": cfg_sha,
                "checkpoint_sha256": ckpt_sha,
                "hf_lfs_checkpoint_sha256": ckpt_sha,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="invalid/unpinned manifest"):
        refit.resolve_and_stage_model(
            model_dir, model_repo="thinkingmachines/Inkling-2-Mini", model_revision=sha_a, allow_offline=True
        )


def test_stats_file_level_hash_binding_and_crash_recovery(tmp_path: Path) -> None:
    sdir = tmp_path / "public-long1"
    sdir.mkdir()
    (sdir / "manifest.json").write_text(json.dumps({"tokens": 100, "documents": 2}), encoding="utf-8")
    save_file({"final": torch.ones((4, 4))}, sdir / "final.safetensors")
    save_file(
        {
            "gate_up_triu": torch.ones((4, 10)),
            "down_triu": torch.ones((4, 10)),
            "tokens": torch.ones((4,)),
            "weight": torch.ones((4,)),
            "weight_squared": torch.ones((4,)),
        },
        sdir / "layer00.moments.safetensors",
    )
    save_file(
        {"query": torch.ones((4, 4)), "key": torch.ones((4, 4)), "value": torch.ones((4, 4)), "output": torch.ones((4, 4))},
        sdir / "layer00.attention.safetensors",
    )
    refit.write_stats_receipt(sdir, num_layers=1, run_id="r1", ids_sha256="c" * 64, documents=2, tokens=100)
    _, rsha = refit.verify_stats_dir(
        sdir, num_layers=1, expected_run_id="r1", expected_tokens=100, expected_docs=2, expected_ids_sha256="c" * 64
    )
    assert len(rsha) == 64

    # Mutate layer00 moments under the same keys -> MUST fail live file-hash check!
    save_file(
        {
            "gate_up_triu": torch.full((4, 10), 2.0),
            "down_triu": torch.ones((4, 10)),
            "tokens": torch.ones((4,)),
            "weight": torch.ones((4,)),
            "weight_squared": torch.ones((4,)),
        },
        sdir / "layer00.moments.safetensors",
    )
    with pytest.raises(ValueError, match="live stats file SHA-256 mismatch"):
        refit.verify_stats_dir(
            sdir, num_layers=1, expected_run_id="r1", expected_tokens=100, expected_docs=2, expected_ids_sha256="c" * 64
        )

    # Crash recovery: if dst_dir vanished leaving `.public-long1.old-999`, `_recover_interrupted_dir` restores it!
    old_dir = tmp_path / ".public-long1.old-999"
    sdir.rename(old_dir)
    assert not sdir.exists()
    refit._recover_interrupted_dir(sdir, marker_file="STATS_RECEIPT.json")
    assert sdir.is_dir() and (sdir / "STATS_RECEIPT.json").is_file()


def test_dense_b5c_exact_shapes_shadow_key_and_receipt(tmp_path: Path) -> None:
    cfg = _mini_config(num_layers=2)
    dense_path = tmp_path / "dense.fit-attn-b5c-out-b5c.safetensors"
    rec_path = tmp_path / "DENSE_RECEIPT.json"
    tensors = {}
    meta = {}
    for base, (r, c) in refit.expected_dense_b5c_shapes(cfg).items():
        tensors[f"{base}.numbers"] = torch.zeros((r, c), dtype=torch.int8)
        tensors[f"{base}.scales"] = torch.ones((r, c // 32), dtype=torch.float16)
        meta[f"{base}.grid"] = "block5"
        meta[f"{base}.group"] = "32"
    save_file(tensors, dense_path, metadata=meta)
    dsha = refit.verify_dense_b5c(dense_path, config=cfg)
    rec_path.write_text(
        json.dumps({"run_id": "r1", "stats_receipt_sha256": "s" * 64, "dense_file": dense_path.name, "sha256": dsha}),
        encoding="utf-8",
    )
    assert refit.verify_dense_receipt(dense_path, rec_path, config=cfg, expected_run_id="r1", expected_stats_receipt_sha256="s" * 64) == dsha

    # Stale stats receipt must reject dense fit!
    with pytest.raises(ValueError, match="dense provenance receipt mismatch"):
        refit.verify_dense_receipt(dense_path, rec_path, config=cfg, expected_run_id="r1", expected_stats_receipt_sha256="z" * 64)

    # Wrong shape vs pinned model config must fail even if scales matches numbers // 32!
    bad_shape = dict(tensors)
    bad_shape[f"{OUTPUT_TABLE}.numbers"] = torch.zeros((32, 64), dtype=torch.int8)
    bad_shape[f"{OUTPUT_TABLE}.scales"] = torch.ones((32, 2), dtype=torch.float16)
    save_file(bad_shape, dense_path, metadata=meta)
    with pytest.raises(ValueError, match="shape mismatch"):
        refit.verify_dense_b5c(dense_path, config=cfg)

    # Extra shadow `.raw` key must fail!
    bad_extra = dict(tensors)
    bad_extra[f"{OUTPUT_TABLE}.raw"] = torch.zeros((96, 64), dtype=torch.float32)
    save_file(bad_extra, dense_path, metadata=meta)
    with pytest.raises(ValueError, match="unexpected extra dense tensors"):
        refit.verify_dense_b5c(dense_path, config=cfg)


def test_uniform_bank_stray_layer_and_shadow_file_rejection(tmp_path: Path) -> None:
    num_layers, num_experts = 2, 4
    tbl = {b: torch.randn((512, 1 << (b - 1)), dtype=torch.float32) for b in refit.TRELLIS_BITS}
    tshas = {}
    for b in refit.TRELLIS_BITS:
        tp = tmp_path / f"trellis-table-{b}bit.safetensors"
        save_file({"table": tbl[b]}, tp, metadata={"fit_db": "17.1", "held_out_db": "17.0"})
        _, tshas[b] = refit.verify_trellis_table(tp, b)
        assert tshas[b] == table_hash(tbl[b])

    for layer in range(num_layers):
        payload = {
            "experts": torch.arange(num_experts, dtype=torch.int32),
            "start_state": torch.zeros((num_experts, 4), dtype=torch.uint8),
            "scale": torch.ones((num_experts,), dtype=torch.float32),
            "plane.0": torch.zeros((num_experts, 4, 2), dtype=torch.uint8),
            "plane.1": torch.zeros((num_experts, 4, 2), dtype=torch.uint8),
            "plane.2": torch.zeros((num_experts, 4, 2), dtype=torch.uint8),
        }
        save_file(payload, tmp_path / f"layer{layer}.gate-up.fit-v3.b3.safetensors", metadata={"table_sha256": tshas[3]})
    bfiles = refit.verify_uniform_bank(tmp_path, bits=3, part="gate-up", num_layers=num_layers, num_experts=num_experts, expected_table_sha256=tshas[3])
    assert len(bfiles) == num_layers

    # Uniform bank receipt must bind to stats_receipt_sha256 (stale stats must fail reuse)!
    refit.write_uniform_bank_receipt(
        tmp_path, bits=3, part="gate-up", run_id="r1", stats_receipt_sha256="s1" * 32, table_sha256=tshas[3], bank_files=bfiles
    )
    refit.verify_uniform_bank_with_receipt(
        tmp_path, tmp_path, bits=3, part="gate-up", num_layers=num_layers, num_experts=num_experts,
        expected_run_id="r1", expected_stats_receipt_sha256="s1" * 32, expected_table_sha256=tshas[3],
    )
    with pytest.raises(ValueError, match="uniform bank receipt mismatch"):
        refit.verify_uniform_bank_with_receipt(
            tmp_path, tmp_path, bits=3, part="gate-up", num_layers=num_layers, num_experts=num_experts,
            expected_run_id="r1", expected_stats_receipt_sha256="s2" * 32, expected_table_sha256=tshas[3],
        )

    # Extra stray layer24 file must fail!
    stray_l = tmp_path / "layer24.gate-up.fit-v3.b3.safetensors"
    save_file({"x": torch.zeros((1,))}, stray_l)
    with pytest.raises(ValueError, match="Unexpected stray files"):
        refit.verify_uniform_bank(tmp_path, bits=3, part="gate-up", num_layers=num_layers, num_experts=num_experts, expected_table_sha256=tshas[3])
    stray_l.unlink()

    # Shadow single-file pack must fail!
    shadow_u = tmp_path / "layer0.gate-up.fit-v3.safetensors"
    save_file({"x": torch.zeros((1,))}, shadow_u)
    with pytest.raises(ValueError, match="Shadow single-file pack"):
        refit.verify_uniform_bank(tmp_path, bits=3, part="gate-up", num_layers=num_layers, num_experts=num_experts, expected_table_sha256=tshas[3])
    shadow_u.unlink()


def test_teacher_exact_keys_strict_score_thresholds_and_vram_preflight(tmp_path: Path) -> None:
    # Teacher final must require exact `final.0..N-1` keys (not arbitrary keys of right count)!
    t_path = tmp_path / "ref-public-held-raw.final.safetensors"
    valid_settings = json.dumps(asdict(Settings(round_expert_inputs=False, round_to_bfloat16=True)))
    save_file(
        {"final.0": torch.zeros((4, 8)), "final.1": torch.zeros((4, 8))},
        t_path,
        metadata={"ids_sha256": "h" * 64, "cut": "[]", "made": json.dumps({"fast_bf16": True}), "settings": valid_settings},
    )
    assert refit.verify_teacher_final(t_path, expected_ids_sha256="h" * 64, expected_docs=2)
    save_file(
        {"wrong.0": torch.zeros((4, 8)), "wrong.1": torch.zeros((4, 8))},
        t_path,
        metadata={"ids_sha256": "h" * 64, "cut": "[]", "made": json.dumps({"fast_bf16": True}), "settings": valid_settings},
    )
    assert not refit.verify_teacher_final(t_path, expected_ids_sha256="h" * 64, expected_docs=2)

    # Score gate rejects non-finite thresholds and float positions!
    with pytest.raises(ValueError, match="non-finite"):
        refit.verify_score_report({"positions": 100, "kl": 500.0, "agree": 0.0}, split_tag="raw", expected_positions=100, max_kl=float("inf"), min_agree=0.94)
    with pytest.raises(ValueError, match="expected int"):
        refit.verify_score_report({"positions": 100.5, "kl": 0.01, "agree": 0.96}, split_tag="raw", expected_positions=100, max_kl=0.025, min_agree=0.94)

    # VRAM preflight must reject explicit 32 GB cap on 6 GB free AND auto cap on 6 GB free!
    with pytest.raises(RuntimeError, match="GPU VRAM preflight FAILED"):
        refit.auto_card_memory_gb(None, free_vram_gb=6.0)
    with pytest.raises(RuntimeError, match="GPU VRAM preflight FAILED"):
        refit.auto_card_memory_gb(32.0, free_vram_gb=6.0)
    with pytest.raises(RuntimeError, match="exceeds safe free VRAM"):
        refit.auto_card_memory_gb(38.5, free_vram_gb=39.5)
    assert refit.auto_card_memory_gb(None, free_vram_gb=39.5) == 35.5

    # Cumulative disk estimator must reserve 22 GB even when an UNVERIFIED checkpoint exists on disk!
    unverified_m = tmp_path / "m_unverified"
    unverified_m.mkdir()
    (unverified_m / CHECKPOINT_FILE).write_bytes(b"stale")
    reqs_dl = refit.estimate_stage_disk_requirements(
        stages=["download"], model_dir=unverified_m, work_root=tmp_path / "w", export_dir=None, allow_offline=False
    )
    assert sum(g for _, g in reqs_dl) >= 22.0
    reqs_tables = refit.estimate_stage_disk_requirements(
        stages=["tables"], model_dir=unverified_m, work_root=tmp_path / "w", export_dir=None, allow_offline=False
    )
    assert sum(g for _, g in reqs_tables) > 22.0
    reqs_all = refit.estimate_stage_disk_requirements(
        stages=list(refit.ALL_STAGES), model_dir=tmp_path / "m", work_root=tmp_path / "w", export_dir=None, allow_offline=False
    )
    assert sum(g for _, g in reqs_all) >= 140.0

    # Empty existing export directory MUST succeed in `_replace_dir_recoverably`!
    empty_dst = tmp_path / "empty_export"
    empty_dst.mkdir()
    stg = tmp_path / ".empty_export.staging-1"
    stg.mkdir()
    (stg / refit.STAGING_OWNER_FILE).write_text("pid=1\n", encoding="utf-8")
    (stg / "REFIT_SUMMARY.json").write_text('{"ok": true}\n', encoding="utf-8")
    refit._replace_dir_recoverably(
        stg,
        empty_dst,
        existing_ownership_check=lambda p: refit._is_owned_export_dir(
            p, expected_bundle_name="empty_export", model_repo=refit.MODEL_REPO_DEFAULT
        ),
    )
    assert (empty_dst / "REFIT_SUMMARY.json").is_file() and not (empty_dst / refit.STAGING_OWNER_FILE).exists()

    # Non-empty unowned destination MUST fail BEFORE unlinking STAGING_OWNER_FILE!
    foreign = tmp_path / "foreign_out"
    foreign.mkdir()
    (foreign / "REFIT_SUMMARY.json").write_text(json.dumps({"not": "ours"}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing runner-owned REFIT_SUMMARY.json"):
        refit.validate_export_dir_safety(foreign, protected_roots=[tmp_path / "m"])
    stg2 = tmp_path / ".foreign_out.staging-2"
    stg2.mkdir()
    (stg2 / refit.STAGING_OWNER_FILE).write_text("pid=2\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="non-empty unowned"):
        refit._replace_dir_recoverably(
            stg2,
            foreign,
            existing_ownership_check=lambda p: refit._is_owned_export_dir(
                p, expected_bundle_name="foreign_out", model_repo=refit.MODEL_REPO_DEFAULT
            ),
        )
    assert (stg2 / refit.STAGING_OWNER_FILE).is_file()

    unowned_old = tmp_path / ".target_out.old-123"
    unowned_old.mkdir()
    (unowned_old / "REFIT_SUMMARY.json").write_text(json.dumps({"not": "ours"}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="unowned backup"):
        refit._recover_interrupted_dir(
            tmp_path / "target_out",
            marker_file="REFIT_SUMMARY.json",
            ownership_check=lambda p: refit._is_owned_export_dir(
                p, expected_bundle_name="target_out", model_repo=refit.MODEL_REPO_DEFAULT
            ),
        )

    # Sibling staging dirs without STAGING_OWNER_FILE are NEVER deleted!
    notes = tmp_path / ".out.staging-notes"
    notes.mkdir()
    (notes / "keep.txt").write_text("user data", encoding="utf-8")
    refit._reclaim_owned_staging_dirs(tmp_path, ".out.staging-")
    assert (notes / "keep.txt").is_file()


def test_assistant_target_mask_and_replies_gating(tmp_path: Path) -> None:
    from cut.score import (
        END_SAMPLING_TOKEN,
        ROLE_ASSISTANT_TOKEN,
        assistant_rows,
        assistant_target_mask,
    )

    # Single-turn chat: [sys, 10, user, 20, 21, model, think, 30, end_msg, model, text, 40, end_samp]
    chat_doc = [200002, 10, 200000, 20, 21, ROLE_ASSISTANT_TOKEN, 200008, 30, 200010, ROLE_ASSISTANT_TOKEN, 200004, 40, END_SAMPLING_TOKEN]
    mask = assistant_target_mask(chat_doc)
    assert len(mask) == len(chat_doc) - 1
    # Targets at indices 1..4 are user/system (False); indices 5..12 are model..end_sampling (True)
    assert mask == [False, False, False, False, True, True, True, True, True, True, True, True]

    # Multi-turn: trailing user tokens after END_SAMPLING_TOKEN or <|message_user|> must flip back to False
    multi = [200000, 5, ROLE_ASSISTANT_TOKEN, 6, END_SAMPLING_TOKEN, 99, 200000, 7, ROLE_ASSISTANT_TOKEN, 8]
    assert assistant_target_mask(multi) == [False, True, True, True, False, False, False, True, True]

    # Raw doc with no <|message_model|> -> all False
    raw_doc = [1, 2, 3, 4, 5]
    assert assistant_target_mask(raw_doc) == [False, False, False, False]

    # Doc starting directly with <|message_model|>
    start_asst = [ROLE_ASSISTANT_TOKEN, 10, 11, 200000, 12]
    assert assistant_target_mask(start_asst) == [True, True, False, False]

    # assistant_rows filters rows cleanly
    rows = [{"document": 0, "position": p, "kl": 0.01 * p} for p in range(len(chat_doc) - 1)]
    rows.extend({"document": 1, "position": p, "kl": 0.5} for p in range(len(raw_doc) - 1))
    filtered = assistant_rows([chat_doc, raw_doc], rows)
    assert len(filtered) == 8
    assert all(r["document"] == 0 and r["position"] >= 4 for r in filtered)

    # verify_score_report gates on assistant metrics while still validating full positions/finiteness
    good_rep = {
        "positions": 400,
        "kl": 0.22,
        "agree": 0.88,
        "assistant": {"positions": 100, "kl": 0.025, "agree": 0.95},
    }
    v = refit.verify_score_report(
        good_rep,
        split_tag="replies",
        expected_positions=400,
        expected_assistant_positions=100,
        max_kl=0.06,
        min_agree=0.92,
    )
    assert v["passed"] is True and v["metric_scope"] == "assistant"
    assert v["kl"] == 0.025 and v["full_kl"] == 0.22 and v["positions"] == 100 and v["full_positions"] == 400

    # Fails if assistant KL exceeds threshold even if full KL is low
    bad_asst = {
        "positions": 400,
        "kl": 0.01,
        "agree": 0.97,
        "assistant": {"positions": 100, "kl": 0.09, "agree": 0.95},
    }
    with pytest.raises(RuntimeError, match="Score gate FAILED \\(replies assistant\\)"):
        refit.verify_score_report(
            bad_asst,
            split_tag="replies",
            expected_positions=400,
            expected_assistant_positions=100,
            max_kl=0.06,
            min_agree=0.92,
        )

    # Fails if assistant section is missing or position count mismatches
    with pytest.raises(ValueError, match="missing assistant-turn summary"):
        refit.verify_score_report(
            {"positions": 400, "kl": 0.01, "agree": 0.96},
            split_tag="replies",
            expected_positions=400,
            expected_assistant_positions=100,
            max_kl=0.06,
            min_agree=0.92,
        )
    with pytest.raises(ValueError, match="expected int 100"):
        refit.verify_score_report(
            {"positions": 400, "kl": 0.22, "agree": 0.88, "assistant": {"positions": 99, "kl": 0.02, "agree": 0.95}},
            split_tag="replies",
            expected_positions=400,
            expected_assistant_positions=100,
            max_kl=0.06,
            min_agree=0.92,
        )

    # Export receipt gate enforces v3 schema + assistant-turn verification
    res_dir = tmp_path / "cut-results"
    res_dir.mkdir()
    raw_rep_p = res_dir / "raw.json"
    rep_rep_p = res_dir / "replies.json"
    raw_rep_p.write_text(json.dumps({"positions": 500, "kl": 0.012, "agree": 0.96}), encoding="utf-8")
    rep_rep_p.write_text(json.dumps(good_rep), encoding="utf-8")
    gate_p = tmp_path / "SCORE_GATE_RECEIPT.json"
    gate_payload = {
        "schema": refit.SCORE_GATE_SCHEMA,
        "run_id": "r1",
        "resolved_model_sha": "a" * 40,
        "quant_artifacts_sha256": "q" * 64,
        "all_passed": True,
        "splits": {
            "raw": {
                "passed": True,
                "metric_scope": "full",
                "ids_sha256": "1" * 64,
                "report_file": "raw.json",
                "report_sha256": refit.sha256_file(raw_rep_p),
            },
            "replies": {
                "passed": True,
                "metric_scope": "assistant",
                "ids_sha256": "2" * 64,
                "report_file": "replies.json",
                "report_sha256": refit.sha256_file(rep_rep_p),
            },
        },
    }
    gate_p.write_text(json.dumps(gate_payload), encoding="utf-8")
    verified = refit.verify_score_gate_receipt_for_export(
        score_gate_path=gate_p,
        cut_results=res_dir,
        run_id="r1",
        resolved_model_sha="a" * 40,
        quant_digest="q" * 64,
        ids_sha256={"public_held1_raw.ids": "1" * 64, "public_held1_replies.ids": "2" * 64},
        expected_positions_by_split={"raw": 500, "replies": 400},
        expected_assistant_positions_by_split={"raw": None, "replies": 100},
        thresholds_by_split={"raw": (0.025, 0.94), "replies": (0.06, 0.92)},
    )
    assert verified["replies"]["metric_scope"] == "assistant"
    # Stale v2 schema must fail closed
    gate_payload["schema"] = "public_v945_score_gate.v2"
    gate_p.write_text(json.dumps(gate_payload), encoding="utf-8")
    with pytest.raises(RuntimeError, match="stale or failed verification"):
        refit.verify_score_gate_receipt_for_export(
            score_gate_path=gate_p,
            cut_results=res_dir,
            run_id="r1",
            resolved_model_sha="a" * 40,
            quant_digest="q" * 64,
            ids_sha256={"public_held1_raw.ids": "1" * 64, "public_held1_replies.ids": "2" * 64},
            expected_positions_by_split={"raw": 500, "replies": 400},
            expected_assistant_positions_by_split={"raw": None, "replies": 100},
            thresholds_by_split={"raw": (0.025, 0.94), "replies": (0.06, 0.92)},
        )

    # v3 verifier itself MUST fail closed if replies expected_assistant_positions is None/0 or metric_scope is full
    gate_payload["schema"] = refit.SCORE_GATE_SCHEMA
    gate_p.write_text(json.dumps(gate_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="replies requires positive int"):
        refit.verify_score_gate_receipt_for_export(
            score_gate_path=gate_p,
            cut_results=res_dir,
            run_id="r1",
            resolved_model_sha="a" * 40,
            quant_digest="q" * 64,
            ids_sha256={"public_held1_raw.ids": "1" * 64, "public_held1_replies.ids": "2" * 64},
            expected_positions_by_split={"raw": 500, "replies": 400},
            expected_assistant_positions_by_split={"raw": None, "replies": None},
            thresholds_by_split={"raw": (0.025, 0.94), "replies": (0.06, 0.92)},
        )
    with pytest.raises(ValueError, match="exact keys"):
        refit.verify_score_gate_receipt_for_export(
            score_gate_path=gate_p,
            cut_results=res_dir,
            run_id="r1",
            resolved_model_sha="a" * 40,
            quant_digest="q" * 64,
            ids_sha256={"public_held1_raw.ids": "1" * 64, "public_held1_replies.ids": "2" * 64},
            expected_positions_by_split={"raw": 500, "replies": 400},
            expected_assistant_positions_by_split={"replies": 100},
            thresholds_by_split={"raw": (0.025, 0.94), "replies": (0.06, 0.92)},
        )


def test_resident_stats_policy_vectorized_counts_and_triton_nsplit(tmp_path: Path) -> None:
    import subprocess
    from cut.fast_bf16 import _available_host_ram_gb, pack_upper_triangle, unpack_upper_triangle

    # Auto --resident stats threshold policy
    assert refit.should_use_resident_stats(76.0) is True
    assert refit.should_use_resident_stats(68.0) is True
    assert refit.should_use_resident_stats(35.5) is False
    assert refit.should_use_resident_stats(76.0, no_resident_stats=True) is False
    assert _available_host_ram_gb() > 0.0

    # Verify cut.statistics CLI rejects invalid flag combinations including with --merge
    for bad_args in (
        ["dummy", "--ids-file", "x.ids", "--resident"],
        ["dummy", "--ids-file", "x.ids", "--dense-only"],
        ["dummy", "--merge", "a", "b", "--resident"],
        ["dummy", "--merge", "a", "b", "--streaming"],
    ):
        proc = subprocess.run(
            [sys.executable, "-m", "cut.statistics", *bad_args],
            cwd=str(TRELLIS_DIR),
            capture_output=True,
            text=True,
        )
        assert proc.returncode != 0, f"Expected nonzero exit for {bad_args}"

    # Verify torch.device(str) normalization and per-expert symmetrize/pack + sliced Hessian equivalence
    assert torch.device("cuda").type == "cuda"
    assert torch.device("cpu").type == "cpu"

    num_experts, hidden, inter = 8, 12, 6
    counts = torch.tensor([0, 3, 0, 5, 1, 0, 4, 2], dtype=torch.int32)
    offsets = torch.zeros(num_experts + 1, dtype=torch.int32)
    torch.cumsum(counts, 0, out=offsets[1:])
    n_tok = int(offsets[-1].item())
    inputs = torch.randn((n_tok, hidden), dtype=torch.bfloat16)
    activated = torch.randn((n_tok, inter), dtype=torch.bfloat16)
    tok_idx = torch.arange(n_tok, dtype=torch.long)
    flat_w = torch.randn(n_tok, dtype=torch.float32)

    h_gu_ref = torch.zeros((num_experts, hidden, hidden), dtype=torch.float32)
    h_dn_ref = torch.zeros((num_experts, inter, inter), dtype=torch.float32)
    x_all = inputs[tok_idx].float() * flat_w[:, None]
    a_all = activated.float() * flat_w[:, None]
    h_gu_slice = torch.zeros_like(h_gu_ref)
    h_dn_slice = torch.zeros_like(h_dn_ref)
    for e in range(num_experts):
        s, end = int(offsets[e]), int(offsets[e + 1])
        if s == end:
            continue
        h_gu_ref[e].addmm_(x_all[s:end].T, x_all[s:end])
        h_dn_ref[e].addmm_(a_all[s:end].T, a_all[s:end])
        xs = inputs[tok_idx[s:end]].float() * flat_w[s:end, None]
        h_gu_slice[e].addmm_(xs.T, xs)
        as_ = activated[s:end].float() * flat_w[s:end, None]
        h_dn_slice[e].addmm_(as_.T, as_)

    # In-place per-expert symmetrization matches out-of-place 0.5*(H + H^T)
    sym_ref = 0.5 * (h_gu_ref + h_gu_ref.transpose(-1, -2))
    for e in range(num_experts):
        m = h_gu_slice[e]
        m.copy_(0.5 * (m + m.T))
    assert torch.allclose(unpack_upper_triangle(pack_upper_triangle(h_gu_slice), hidden), sym_ref, atol=1e-6)
    assert torch.allclose(h_dn_slice, h_dn_ref, atol=1e-6)

    # Vectorized expert weight/count accumulation equivalence (including 0-count experts)
    ref_tok = torch.zeros(num_experts, dtype=torch.float64)
    ref_w = torch.zeros(num_experts, dtype=torch.float64)
    ref_w2 = torch.zeros(num_experts, dtype=torch.float64)
    for e in range(num_experts):
        s, end = int(offsets[e]), int(offsets[e + 1])
        if s == end:
            continue
        we = flat_w[s:end].double()
        ref_tok[e] += end - s
        ref_w[e] += we.sum()
        ref_w2[e] += we.square().sum()

    vec_tok = torch.zeros(num_experts, dtype=torch.float64)
    vec_w = torch.zeros(num_experts, dtype=torch.float64)
    vec_w2 = torch.zeros(num_experts, dtype=torch.float64)
    counts_e = (offsets[1:] - offsets[:-1]).to(torch.int64)
    vec_tok.add_(counts_e.to(torch.float64))
    exp_ids = torch.repeat_interleave(torch.arange(num_experts, dtype=torch.int64), counts_e)
    flat_w_d = flat_w.double()
    vec_w.index_add_(0, exp_ids, flat_w_d)
    vec_w2.index_add_(0, exp_ids, flat_w_d.square())

    assert torch.equal(vec_tok, ref_tok)
    assert torch.allclose(vec_w, ref_w, atol=1e-12, rtol=1e-12)
    assert torch.allclose(vec_w2, ref_w2, atol=1e-12, rtol=1e-12)

    # Exact algebraic equivalence of branchless Triton loop split `n_split` vs original `if`
    for block_n in (32, 64):
        for extent in (16, 64, 1024):
            for pos_lo in (0, 1, 63, 64, 65, 1023, 1024, 1025, 2048, 4097):
                for n_lo in (0, 1, 5, 16):
                    for n_hi in (n_lo, n_lo + 1, n_lo + 20, max(0, n_lo - 1)):
                        n_split = max(n_lo, min(n_hi, max(pos_lo - extent + 1, 0) // block_n))
                        no_bias_ns = list(range(n_lo, n_split))
                        bias_ns = list(range(n_split, n_hi))
                        assert no_bias_ns + bias_ns == list(range(n_lo, n_hi))
                        for n in no_bias_ns:
                            assert not (n * block_n + block_n > pos_lo - extent + 1)
                        for n in bias_ns:
                            assert n * block_n + block_n > pos_lo - extent + 1


def _make_verified_export_dir(path: Path, *, bundle_name: str, payload: bytes = b"quant-v1") -> None:
    path.mkdir(parents=True, exist_ok=True)
    w_p = path / "dense.fit-attn-b5c-out-b5c.safetensors"
    w_p.write_bytes(payload)
    sum_p = path / "REFIT_SUMMARY.json"
    sum_p.write_text(
        json.dumps(
            {
                "schema": refit.RECIPE_SCHEMA,
                "bundle_name": bundle_name,
                "model_repo": refit.MODEL_REPO_DEFAULT,
                "quant_artifacts_sha256": "a" * 64,
            }
        ),
        encoding="utf-8",
    )
    lines = [
        f"{refit.sha256_file(sum_p)}  REFIT_SUMMARY.json",
        f"{refit.sha256_file(w_p)}  {w_p.name}",
    ]
    (path / "SHA256SUMS").write_text("\n".join(sorted(lines)) + "\n", encoding="utf-8")


def test_modal_wrapper_atomic_sync_pruning_and_verified_export_swap(tmp_path: Path) -> None:
    import modal_refit_public_v945 as mwrap

    # Ephemeral filter must catch runner's `.name.tmp.<pid>` temporary atomic writes too!
    assert mwrap._is_ephemeral_name(".SCORE_GATE_RECEIPT.json.tmp.12345")
    assert mwrap._is_ephemeral_name(".refit.lock")
    assert mwrap._is_ephemeral_name("layer0.safetensors.partial")
    assert not mwrap._is_ephemeral_name("SCORE_GATE_RECEIPT.json")

    src = tmp_path / "nvme_runs"
    dst = tmp_path / "vol_runs"
    (src / "r1" / "work").mkdir(parents=True)
    (src / "r1" / "cut-cache" / "public-long1.staging-123").mkdir(parents=True)
    (src / "r1" / "cut-results").mkdir(parents=True)

    (src / "r1" / ".refit.lock").write_text("123", encoding="utf-8")
    (src / "r1" / "work" / ".SCORE_GATE_RECEIPT.json.tmp.999").write_text("partial", encoding="utf-8")
    (src / "r1" / "work" / "bits.json").write_text('{"ok": 1}', encoding="utf-8")
    (src / "r1" / "cut-cache" / "TABLES_MANIFEST.json").write_text('{"t": 1}', encoding="utf-8")
    (src / "r1" / "cut-cache" / "trellis-table-2bit.safetensors").write_bytes(b"tbl")
    (src / "r1" / "cut-cache" / "layer0.down.fit-v2.b2.safetensors").write_bytes(b"bank")
    (src / "r1" / "cut-cache" / "layer0.down.fit-v2.b2.safetensors.partial").write_bytes(b"part")
    (src / "r1" / "cut-cache" / "public-long1.staging-123" / "final.safetensors").write_bytes(b"stg")
    (src / "r1" / "cut-results" / "rep.json").write_text('{"kl": 0.01}', encoding="utf-8")
    (src / "r1" / "cut-results" / "ref.final.safetensors").write_bytes(b"teacher")
    (src / "r1" / "work" / "link.json").symlink_to(src / "r1" / "work" / "bits.json")

    # Lightweight mode keeps receipts/tables/json reports, skips banks/teacher finals/ephemerals/symlinks
    n_light, _ = mwrap._sync_tree_atomic(src, dst / "light", only_lightweight=True, prune_missing=True)
    assert n_light == 4
    assert (dst / "light" / "r1" / "work" / "bits.json").is_file()
    assert not (dst / "light" / "r1" / "work" / ".SCORE_GATE_RECEIPT.json.tmp.999").exists()
    assert not (dst / "light" / "r1" / "cut-cache" / "layer0.down.fit-v2.b2.safetensors").exists()
    assert not (dst / "light" / "r1" / ".refit.lock").exists()
    assert not (dst / "light" / "r1" / "work" / "link.json").exists()

    # Full mode with prune_missing=True propagates deletion of invalidated SCORE_GATE_RECEIPT.json!
    vol_full = dst / "full"
    (vol_full / "r1" / "work").mkdir(parents=True)
    (vol_full / "r1" / "work" / "SCORE_GATE_RECEIPT.json").write_text('{"stale": true}', encoding="utf-8")
    n_full, _ = mwrap._sync_tree_atomic(src, vol_full, only_lightweight=False, prune_missing=True)
    assert n_full == 6
    assert (vol_full / "r1" / "cut-cache" / "layer0.down.fit-v2.b2.safetensors").is_file()
    assert not (vol_full / "r1" / "work" / "SCORE_GATE_RECEIPT.json").exists()

    # Rejects symlinked destination child, symlinked ancestor ABOVE dst_root, AND symlinked temp target
    sym_parent = tmp_path / "sym_dst"
    sym_parent.mkdir()
    real_other = tmp_path / "real_other"
    real_other.mkdir()
    (sym_parent / "r1").symlink_to(real_other)
    with pytest.raises(ValueError, match="symlink"):
        mwrap._sync_tree_atomic(src, sym_parent, only_lightweight=False)
    sym_above = tmp_path / "sym_above"
    sym_above.symlink_to(real_other)
    with pytest.raises(ValueError, match="symlink"):
        mwrap._sync_tree_atomic(src, sym_above / "nested_dst", only_lightweight=False)
    import os
    sym_tmp_dst = tmp_path / "sym_tmp_dst"
    (sym_tmp_dst / "r1" / "work").mkdir(parents=True)
    (sym_tmp_dst / "r1" / "work" / f".bits.json.sync-{os.getpid()}.tmp").symlink_to(real_other)
    with pytest.raises(ValueError, match="symlink"):
        mwrap._sync_tree_atomic(src, sym_tmp_dst, only_lightweight=True)

    # Export safe swap rejects bad SHA256SUMS, symlinks, and unowned non-empty destination
    out_exp = tmp_path / "fit-public_long1_v3-v945-bw-b5c"
    bad_sha_exp = tmp_path / "bad_sha_exp"
    _make_verified_export_dir(bad_sha_exp, bundle_name=out_exp.name)
    (bad_sha_exp / "SHA256SUMS").write_text("abc  REFIT_SUMMARY.json\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Malformed SHA256SUMS"):
        mwrap._replace_export_dir_safely(bad_sha_exp, out_exp)

    sym_exp = tmp_path / "sym_exp"
    _make_verified_export_dir(sym_exp, bundle_name=out_exp.name)
    (sym_exp / "evil_link").symlink_to(bad_sha_exp / "REFIT_SUMMARY.json")
    with pytest.raises(RuntimeError, match="symlink"):
        mwrap._replace_export_dir_safely(sym_exp, out_exp)

    good_v1 = tmp_path / "good_v1"
    _make_verified_export_dir(good_v1, bundle_name=out_exp.name, payload=b"v1")
    unowned_dst = tmp_path / out_exp.name
    unowned_dst.mkdir()
    (unowned_dst / "USER_FILE.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(RuntimeError, match="non-empty unowned export destination"):
        mwrap._replace_export_dir_safely(good_v1, unowned_dst)
    assert (unowned_dst / "USER_FILE.txt").is_file()

    # Owned destination is atomically replaced AND crash-recovered from .old-* backup
    (unowned_dst / "USER_FILE.txt").unlink()
    mwrap._replace_export_dir_safely(good_v1, unowned_dst)
    assert (unowned_dst / "dense.fit-attn-b5c-out-b5c.safetensors").read_bytes() == b"v1"
    good_v2 = tmp_path / "good_v2"
    _make_verified_export_dir(good_v2, bundle_name=out_exp.name, payload=b"v2")
    mwrap._replace_export_dir_safely(good_v2, unowned_dst)
    assert (unowned_dst / "dense.fit-attn-b5c-out-b5c.safetensors").read_bytes() == b"v2"


def test_stage5_pure_raw_sensitivity_excludes_chat_and_look_ahead_64(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cut.fast_bf16 as fast_bf16
    import cut.score as score_mod
    import cut.streamed as streamed_mod

    # Recipe parity with Box 12: look_ahead == 64
    assert refit.FIT_LOOK_AHEAD == 64

    # Pure-raw control-token guard excludes every Inkling-2-Mini chat control token (200000..200006)
    raw_doc_a = [10, 11, 12, 13, 14]
    raw_doc_b = [20, 21, 22, 23, 24, 25]
    for tok in (200000, 200001, 200002, 200003, 200004, 200005, 200006):
        assert not refit.is_pure_raw_document([1, tok, 2, 3])
    assert refit.is_pure_raw_document(raw_doc_a)
    assert not refit.is_pure_raw_document([42])  # len < 2

    # Include BOTH a framed chat doc AND an UNFRAMED user-prompt doc (no control tokens, is_chat=True)!
    chat_doc_framed = [200000, 200004, 30, 31, 200001, 200004, 32, 200006]
    chat_doc_unframed = [40, 41, 42, 43, 44]
    mixed_docs = [raw_doc_a, chat_doc_framed, raw_doc_b, chat_doc_unframed]
    probe_meta_rows = [
        {"split": "probe", "is_chat": False, "num_tokens": len(raw_doc_a)},
        {"split": "probe", "is_chat": True, "num_tokens": len(chat_doc_framed)},
        {"split": "probe", "is_chat": False, "num_tokens": len(raw_doc_b)},
        {"split": "probe", "is_chat": True, "num_tokens": len(chat_doc_unframed)},
    ]
    probe_jsonl = tmp_path / "public_probe.jsonl"
    probe_jsonl.write_text("\n".join(json.dumps(r) for r in probe_meta_rows) + "\n", encoding="utf-8")
    probe_jsonl_sha = refit.sha256_file(probe_jsonl)

    # Row-aligned metadata excludes BOTH framed and unframed chat rows
    assert refit.select_pure_raw_probe_indices(mixed_docs, probe_jsonl) == [0, 2]

    # Fail closed on: 0 raw rows, mislabeled is_chat=False with chat token, row-count mismatch, num_tokens mismatch
    all_chat_meta = tmp_path / "all_chat.jsonl"
    all_chat_meta.write_text(
        "\n".join(json.dumps({"split": "probe", "is_chat": True, "num_tokens": len(d)}) for d in mixed_docs) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="0 pure raw"):
        refit.select_pure_raw_probe_indices(mixed_docs, all_chat_meta)

    mislabeled_meta = tmp_path / "mislabeled.jsonl"
    mislabeled_meta.write_text(
        "\n".join(json.dumps({"split": "probe", "is_chat": False, "num_tokens": len(d)}) for d in mixed_docs) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="control-token guard"):
        refit.select_pure_raw_probe_indices(mixed_docs, mislabeled_meta)

    short_meta = tmp_path / "short.jsonl"
    short_meta.write_text(json.dumps(probe_meta_rows[0]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="row-count mismatch"):
        refit.select_pure_raw_probe_indices(mixed_docs, short_meta)

    bad_len_meta = tmp_path / "bad_len.jsonl"
    bad_rows = [dict(r) for r in probe_meta_rows]
    bad_rows[0]["num_tokens"] = 999
    bad_len_meta.write_text("\n".join(json.dumps(r) for r in bad_rows) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="num_tokens"):
        refit.select_pure_raw_probe_indices(mixed_docs, bad_len_meta)

    missing_split_meta = tmp_path / "missing_split.jsonl"
    ms_rows = [dict(r) for r in probe_meta_rows]
    ms_rows[0].pop("split")
    missing_split_meta.write_text("\n".join(json.dumps(r) for r in ms_rows) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="split"):
        refit.select_pure_raw_probe_indices(mixed_docs, missing_split_meta)

    missing_nt_meta = tmp_path / "missing_nt.jsonl"
    mnt_rows = [dict(r) for r in probe_meta_rows]
    mnt_rows[0].pop("num_tokens")
    missing_nt_meta.write_text("\n".join(json.dumps(r) for r in mnt_rows) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="num_tokens"):
        refit.select_pure_raw_probe_indices(mixed_docs, missing_nt_meta)

    # Defense-in-depth: _eval_probe_kl_fp64 refuses chat docs when require_pure_raw=True
    class _DummyModel:
        def __init__(self, num_layers: int) -> None:
            self.device = torch.device("cpu")
            self.settings = Settings(round_expert_inputs=False, round_to_bfloat16=True)
            self.sixteen_bit = True
            self.weights: dict[str, torch.Tensor] = {}
            self.host_unembedding = torch.eye(4, dtype=torch.float32)
            layers = [
                SimpleNamespace(
                    gate_up=torch.full((2, 2, 2), 1.0, dtype=torch.bfloat16),
                    down=torch.full((2, 2, 2), 1.0, dtype=torch.bfloat16),
                )
                for _ in range(num_layers)
            ]
            self.expert_layers = SimpleNamespace(layers=layers)

        def unembed(self, x: torch.Tensor) -> torch.Tensor:
            return x.float() @ self.weights["unembed.weight"].T

    dummy = _DummyModel(num_layers=2)
    with pytest.raises(ValueError, match="chat/control tokens"):
        refit._eval_probe_kl_fp64(
            dummy,
            [chat_doc_framed],
            [torch.zeros((len(chat_doc_framed) - 1, 4))],
            [torch.zeros((len(chat_doc_framed) - 1, 4))],
            dummy.settings,
            dummy.host_unembedding,
            require_pure_raw=True,
        )

    # End-to-end Stage 5 regression: distinct teacher logits for each doc (raw_a != raw_b, huge chaos on chat)
    probe_ids = tmp_path / "public_probe.ids"
    probe_ids.write_text("\n".join(" ".join(map(str, d)) for d in mixed_docs) + "\n", encoding="utf-8")
    probe_sha = refit.sha256_file(probe_ids)

    cut_cache = tmp_path / "cut-cache"
    cut_results = tmp_path / "cut-results"
    model_dir = tmp_path / "model"
    for d in (cut_cache, cut_results, model_dir):
        d.mkdir()

    t_raw_a = torch.tensor([[1.2, 0.1, -0.3, 0.0]] * (len(raw_doc_a) - 1), dtype=torch.float32)
    t_chat_1 = torch.tensor([[50.0, -50.0, 0.0, 0.0]] * (len(chat_doc_framed) - 1), dtype=torch.float32)
    t_raw_b = torch.tensor([[0.4, 0.9, -0.2, 0.1]] * (len(raw_doc_b) - 1), dtype=torch.float32)
    t_chat_2 = torch.tensor([[-50.0, 50.0, 0.0, 0.0]] * (len(chat_doc_unframed) - 1), dtype=torch.float32)
    teacher_finals = [t_raw_a, t_chat_1, t_raw_b, t_chat_2]
    score_mod.save_run(
        cut_results / "ref-public-probe.final.safetensors",
        teacher_finals,
        Settings(round_expert_inputs=False, round_to_bfloat16=True),
        probe_ids,
        [],
        {**score_mod.DEFAULT_MADE, "fast_bf16": True},
    )

    part_shifts = {
        "layer0.gate-up": 0.3,
        "layer0.down": 0.5,
        "layer1.gate-up": 0.6,
        "layer1.down": 1.0,
    }
    base_shift = 0.2
    forwarded_inputs: list[list[int]] = []

    def _student_state(inp: list[int], shift: float) -> torch.Tensor:
        base_row = torch.tensor([1.0 - shift, shift, -0.1, 0.0], dtype=torch.float32)
        return base_row.unsqueeze(0).expand(len(inp), 4).clone()

    def _fake_final_states(model: _DummyModel, grp: list[list[int]]) -> list[torch.Tensor]:
        shift = base_shift
        for li, hl in enumerate(model.expert_layers.layers):
            if float(hl.gate_up[0, 0, 0].item()) > 1.5:
                shift += part_shifts[f"layer{li}.gate-up"]
            if float(hl.down[0, 0, 0].item()) > 1.5:
                shift += part_shifts[f"layer{li}.down"]
        out = []
        for inp in grp:
            forwarded_inputs.append(list(inp))
            out.append(_student_state(inp, shift))
        return out

    monkeypatch.setattr(refit, "read_text_config", lambda _d: _mini_config(num_layers=2))
    monkeypatch.setattr(refit, "assert_inkling2_architecture", lambda _c: (2, 4))
    monkeypatch.setattr(streamed_mod, "load_model", lambda *_a, **_kw: _DummyModel(num_layers=2))
    monkeypatch.setattr(fast_bf16, "final_states", _fake_final_states)
    monkeypatch.setattr(
        refit,
        "_decode_layer_write_only_bf16",
        lambda _name, *, part, shape, decode_device, out_device: torch.full(shape, 2.0, dtype=torch.bfloat16),
    )

    sens_path = tmp_path / "public_sens_leave1down.json"
    tshas = {2: "2" * 64, 3: "3" * 64}
    v23_sha = "f" * 64
    res = refit.run_leave_one_part_down_sensitivity(
        model_dir=model_dir,
        cut_cache=cut_cache,
        cut_results=cut_results,
        probe_ids=probe_ids,
        probe_sha256=probe_sha,
        probe_jsonl=probe_jsonl,
        probe_jsonl_sha256=probe_jsonl_sha,
        sens_json_path=sens_path,
        run_id="deadbeef12345678",
        table_shas=tshas,
        v2_v3_banks_sha256=v23_sha,
        positions_at_once=64,
        env={"INKLING_CARD_MEMORY_GB": "16.0"},
    )

    # Exact raw-only inputs forwarded: 5 evals x [raw_doc_a[:-1], raw_doc_b[:-1]] ONLY (never framed or unframed chat)
    assert len(forwarded_inputs) == 10
    for i in range(0, 10, 2):
        assert forwarded_inputs[i] == raw_doc_a[:-1]
        assert forwarded_inputs[i + 1] == raw_doc_b[:-1]

    # Compute expected raw-only KL & agree independently (without calling _eval_probe_kl_fp64),
    # weighting the two raw docs explicitly by their 4 and 5 scored positions (9 total).
    def _independent_raw_kl_agree(shift: float) -> tuple[float, float]:
        kl_tot = 0.0
        agr_tot = 0.0
        pos_tot = 0
        for doc_ids, t_logits in ((raw_doc_a, t_raw_a), (raw_doc_b, t_raw_b)):
            npos = len(doc_ids) - 1
            r_logits = _student_state(doc_ids[:-1], shift)
            t_lp = torch.log_softmax(t_logits.double(), dim=-1)
            r_lp = torch.log_softmax(r_logits.double(), dim=-1)
            kl_tot += float((t_lp.exp() * (t_lp - r_lp)).sum(dim=-1).sum().item())
            agr_tot += float((t_lp.argmax(dim=-1) == r_lp.argmax(dim=-1)).double().sum().item())
            pos_tot += npos
        assert pos_tot == 4 + 5
        return kl_tot / pos_tot, agr_tot / pos_tot

    expected_base_kl, expected_base_agree = _independent_raw_kl_agree(base_shift)
    assert res["schema"] == refit.SENSITIVITY_SCHEMA
    assert res["raw_only"] is True
    assert res["probe_jsonl_sha256"] == probe_jsonl_sha
    assert res["probe_docs"] == 4
    assert res["probe_raw_docs"] == 2
    assert res["probe_excluded_chat_docs"] == 2
    assert res["probe_raw_tokens"] == len(raw_doc_a) + len(raw_doc_b)
    assert res["baseline_v3_kl"] == pytest.approx(expected_base_kl, abs=1e-6)
    assert res["baseline_v3_agree"] == pytest.approx(expected_base_agree, abs=1e-6)

    p = res["parts"]
    for key, extra_shift in part_shifts.items():
        exp_kl_v2, exp_agree_v2 = _independent_raw_kl_agree(base_shift + extra_shift)
        assert p[key]["kl_v2"] == pytest.approx(exp_kl_v2, abs=1e-6)
        assert p[key]["agree_v2"] == pytest.approx(exp_agree_v2, abs=1e-6)
        assert p[key]["delta_kl_raw"] == pytest.approx(exp_kl_v2 - expected_base_kl, abs=1e-6)
        assert p[key]["delta_kl_raw"] == p[key]["delta_kl_3_to_2"]

    # Legacy v2, unmasked, or mismatched probe_jsonl_sha256 sensitivity JSON must be rejected on resume
    raw_obj = json.loads(sens_path.read_text(encoding="utf-8"))
    for mut_name, mut in (
        ("legacy_schema", {"schema": "public_real_stack_leave_one_down_3_to_2.v2"}),
        ("raw_only_false", {"raw_only": False}),
        ("bad_probe_jsonl_sha", {"probe_jsonl_sha256": "0" * 64}),
        ("missing_probe_jsonl_sha", {"probe_jsonl_sha256": None}),
        ("wrong_raw_docs", {"probe_raw_docs": 4}),
        ("wrong_excluded", {"probe_excluded_chat_docs": 0}),
    ):
        bad_p = tmp_path / f"bad_{mut_name}.json"
        bad_obj = {**raw_obj, **mut}
        bad_p.write_text(json.dumps(bad_obj), encoding="utf-8")
        with pytest.raises(ValueError):
            refit.verify_sensitivity_json(
                bad_p,
                num_layers=2,
                expected_run_id="deadbeef12345678",
                expected_probe_sha256=probe_sha,
                expected_probe_jsonl_sha256=probe_jsonl_sha,
                expected_probe_docs=4,
                expected_probe_tokens=sum(len(d) for d in mixed_docs),
                expected_probe_raw_docs=2,
                expected_probe_raw_tokens=len(raw_doc_a) + len(raw_doc_b),
                expected_table_shas=tshas,
                expected_v2_v3_banks_sha256=v23_sha,
            )


def test_grouped_syrk_triu_parity_triton_interpret_and_cpu() -> None:
    import os
    import subprocess

    from cut import vllm_kernels as vk_mod
    from cut.fast_bf16 import pack_upper_triangle, unpack_upper_triangle
    from cut.vllm_kernels import grouped_syrk_triu

    use_rna_inproc = (
        os.environ.get("TRITON_INTERPRET") == "1"
        and type(vk_mod._grouped_syrk_triu_kernel).__name__ == "InterpretedFunction"
    )

    # 1. Verify exact integer upper-triangle tile bijection for all N_TILES in 1..40 (even and odd)
    for n_tiles in range(1, 41):
        num_triu = n_tiles * (n_tiles + 1) // 2
        seen: list[tuple[int, int]] = []
        for t_idx in range(num_triu):
            if n_tiles % 2 == 0:
                p = t_idx // (n_tiles + 1)
                q = t_idx % (n_tiles + 1)
                upper = q < (n_tiles - p)
                ti = p if upper else n_tiles - 1 - p
                tj = (p + q) if upper else (q - 1)
            else:
                p = t_idx // n_tiles
                q = t_idx % n_tiles
                upper = q < (n_tiles - p)
                ti = p if upper else n_tiles - p
                tj = (p + q) if upper else q
            assert 0 <= ti <= tj < n_tiles
            seen.append((ti, tj))
        expected = [(i, j) for i in range(n_tiles) for j in range(i, n_tiles)]
        assert sorted(seen) == expected

    def _legacy_addmm_accumulate(
        batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        topk: int,
        gather: bool,
        use_rna: bool = False,
    ) -> torch.Tensor:
        """Persistent legacy addmm_ accumulator across micro-batches, symmetrized ONCE at visit end."""
        num_experts = batches[0][3].shape[0] - 1
        d = batches[0][0].shape[1]
        h = torch.zeros((num_experts, d, d), dtype=torch.float32)
        for x, scale, perm, offsets in batches:
            off = offsets.tolist()
            for e in range(num_experts):
                s, end = off[e], off[e + 1]
                if s >= end:
                    continue
                src = (perm[s:end].long() // topk) if gather else slice(s, end)
                xs = x[src].float() * scale[s:end, None].float()
                if use_rna:
                    u = xs.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
                    is_sp = (u & 0x7F800000) == 0x7F800000
                    xs = torch.where(is_sp, u, (u + 0x1000) & 0xFFFFE000).to(torch.int32).view(torch.float32)
                h[e].addmm_(xs.T, xs)
        h = 0.5 * (h + h.transpose(-1, -2))
        return pack_upper_triangle(h)

    torch.manual_seed(12345)
    # Cover aligned + unaligned D, even + odd N_TILES (N=1,2,3,4,5), gather=True/False, empty & odd-count experts
    cases = [
        (6, 12, 16, 16, 2, True),   # D < BD, N_TILES=1 (odd)
        (6, 32, 16, 16, 4, True),   # D aligned, N_TILES=2 (even)
        (6, 40, 16, 16, 4, False),  # D unaligned, N_TILES=3 (odd)
        (5, 64, 16, 16, 2, True),   # D aligned, N_TILES=4 (even)
        (5, 70, 16, 32, 2, False),  # D unaligned, N_TILES=5 (odd), BK=32
    ]

    for num_experts, d, bd, bk, topk, gather in cases:
        raw_counts = [0, 1, 17, 0, 32, 19][:num_experts]
        offsets = torch.zeros(num_experts + 1, dtype=torch.int32)
        offsets[1:] = torch.tensor(raw_counts, dtype=torch.int32).cumsum(0)
        m = int(offsets[-1].item())
        t_tokens = max(1, (m + topk - 1) // topk + 3)

        # Build 3 distinct micro-batches to test persistent accumulation against persistent legacy addmm_
        batches = []
        for _ in range(3):
            xb = torch.randn((t_tokens if gather else m, d), dtype=torch.bfloat16)
            sb = torch.randn(m, dtype=torch.float32)
            pb = torch.randint(0, t_tokens * topk, (m,), dtype=torch.int32)
            batches.append((xb, sb, pb, offsets))

        ref_single = _legacy_addmm_accumulate([batches[0]], topk=topk, gather=gather, use_rna=use_rna_inproc)
        ref_multi = _legacy_addmm_accumulate(batches, topk=topk, gather=gather, use_rna=use_rna_inproc)

        x0, s0, p0, o0 = batches[0]
        got = grouped_syrk_triu(
            x0, s0, p0, o0, topk=topk, gather=gather, block_d=bd, block_k=bk, allow_tf32=True, validate_indices=True
        )
        assert got.dtype == torch.float32 and got.shape == ref_single.shape
        rel_l2 = float((got - ref_single).norm() / ref_single.norm().clamp(min=1e-12))
        assert rel_l2 < 1e-6, f"single-batch rel_l2={rel_l2}"
        got_sym = unpack_upper_triangle(got, d)
        assert torch.equal(got_sym, got_sym.transpose(-1, -2))

        # Pre-filled out with accumulate=False MUST overwrite all experts AND zero empty experts
        prefilled = torch.full_like(ref_single, 999.0)
        grouped_syrk_triu(
            x0, s0, p0, o0, topk=topk, gather=gather, out=prefilled, accumulate=False, block_d=bd, block_k=bk
        )
        assert float((prefilled - ref_single).norm() / ref_single.norm().clamp(min=1e-12)) < 1e-6
        for e, cnt in enumerate(raw_counts):
            if cnt == 0:
                assert torch.all(prefilled[e] == 0.0)

        # Persistent 3-batch accumulate=True vs persistent legacy addmm_ symmetrized once at end
        acc = torch.zeros_like(ref_multi)
        for xb, sb, pb, ob in batches:
            grouped_syrk_triu(
                xb, sb, pb, ob, topk=topk, gather=gather, out=acc, accumulate=True, block_d=bd, block_k=bk
            )
        rel_l2_m = float((acc - ref_multi).norm() / ref_multi.norm().clamp(min=1e-12))
        assert rel_l2_m < 1e-6, f"multi-batch rel_l2={rel_l2_m}"

    # Empty scale edge case (M=0): accumulate=True preserves out, accumulate=False zeroes out
    empty_off = torch.zeros(5, dtype=torch.int32)
    empty_x = torch.randn((4, 16), dtype=torch.bfloat16)
    empty_s = torch.empty((0,), dtype=torch.float32)
    empty_p = torch.empty((0,), dtype=torch.int32)
    keep_buf = torch.full((4, 16 * 17 // 2), 7.5, dtype=torch.float32)
    grouped_syrk_triu(empty_x, empty_s, empty_p, empty_off, topk=2, gather=True, out=keep_buf, accumulate=True)
    assert torch.all(keep_buf == 7.5)
    grouped_syrk_triu(empty_x, empty_s, empty_p, empty_off, topk=2, gather=True, out=keep_buf, accumulate=False)
    assert torch.all(keep_buf == 0.0)

    # Validation guards: reject bad dtypes, out-of-bounds offsets/perm when validate_indices=True, bad tile overrides
    good_x = torch.randn((4, 16), dtype=torch.bfloat16)
    good_s = torch.ones((4,), dtype=torch.float32)
    good_p = torch.arange(4, dtype=torch.int32)
    good_o = torch.tensor([0, 2, 4], dtype=torch.int32)
    with pytest.raises(ValueError, match="fp16/bf16/fp32 x"):
        grouped_syrk_triu(torch.zeros((4, 16), dtype=torch.int32), good_s, good_p, good_o, topk=2, gather=True)
    with pytest.raises(ValueError, match="int32/int64 offsets"):
        grouped_syrk_triu(good_x, good_s, good_p, good_o.float(), topk=2, gather=True)
    with pytest.raises(ValueError, match="int32/int64"):
        grouped_syrk_triu(good_x, good_s, good_p.float(), good_o, topk=2, gather=True)
    with pytest.raises(ValueError, match="non-decreasing"):
        grouped_syrk_triu(
            good_x, good_s, good_p, torch.tensor([0, 3, 2, 4], dtype=torch.int32), topk=2, gather=True, validate_indices=True
        )
    with pytest.raises(ValueError, match="invalid offsets endpoints"):
        grouped_syrk_triu(
            good_x, good_s, good_p, torch.tensor([0, 2, 9], dtype=torch.int32), topk=2, gather=True, validate_indices=True
        )
    with pytest.raises(ValueError, match="invalid offsets endpoints"):
        grouped_syrk_triu(
            good_x, good_s, good_p, torch.tensor([0, 2], dtype=torch.int32), topk=2, gather=True, validate_indices=True
        )
    with pytest.raises(ValueError, match="gathered row index out of bounds"):
        grouped_syrk_triu(
            good_x, good_s, torch.tensor([0, 1, 2, 99], dtype=torch.int32), good_o, topk=2, gather=True, validate_indices=True
        )

    # Fresh-process TRITON_INTERPRET=1 verification (Triton checks TRITON_INTERPRET at import time)
    if os.environ.get("TRITON_INTERPRET") != "1":
        env = os.environ.copy()
        env["TRITON_INTERPRET"] = "1"
        env["PYTHONPATH"] = str(TRELLIS_DIR) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        script = r"""
import torch
from cut import vllm_kernels as vk
from cut.fast_bf16 import pack_upper_triangle, unpack_upper_triangle

assert type(vk._grouped_syrk_triu_kernel).__name__ == "InterpretedFunction"
assert type(vk._gather_scale_rna_kernel).__name__ == "InterpretedFunction"

def rna_tf32(x: torch.Tensor) -> torch.Tensor:
    u = x.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    is_special = (u & 0x7F800000) == 0x7F800000
    u_rna = torch.where(is_special, u, (u + 0x1000) & 0xFFFFE000)
    return u_rna.to(torch.int32).view(torch.float32)

def legacy_accum(batches, topk, gather, use_rna: bool = False):
    e_cnt, d = batches[0][3].shape[0] - 1, batches[0][0].shape[1]
    h = torch.zeros((e_cnt, d, d), dtype=torch.float32)
    for x, scale, perm, offsets in batches:
        off = offsets.tolist()
        for e in range(e_cnt):
            s, end = off[e], off[e + 1]
            if s >= end:
                continue
            src = (perm[s:end].long() // topk) if gather else slice(s, end)
            xs = x[src].float() * scale[s:end, None].float()
            if use_rna:
                xs = rna_tf32(xs)
            h[e].addmm_(xs.T, xs)
    h = 0.5 * (h + h.transpose(-1, -2))
    return pack_upper_triangle(h)

# Exact RNA TF32 rounding discriminator: BF16 ones * (1 + 3/4096) -> 64.1250305176 (NOT truncated 64.0)
x_disc = torch.ones((64, 16), dtype=torch.bfloat16)
s_disc = torch.full((64,), 1.0 + 3.0 / 4096.0, dtype=torch.float32)
p_disc = torch.arange(64, dtype=torch.int32)
o_disc = torch.tensor([0, 64], dtype=torch.int32)
got_disc = vk.grouped_syrk_triu(x_disc, s_disc, p_disc, o_disc, topk=1, gather=False, allow_tf32=True)
assert abs(got_disc[0, 0].item() - 64.1250305176) < 1e-4, f"RNA TF32 failed: got {got_disc[0, 0].item()}"

torch.manual_seed(99)
cases = [
    (6, 12, 16, 16, 2, True),
    (6, 32, 16, 16, 4, True),
    (6, 40, 16, 16, 4, False),
    (5, 64, 16, 16, 2, True),
    (5, 70, 16, 32, 2, False),
]
for num_experts, d, bd, bk, topk, gather in cases:
    raw_counts = [0, 1, 17, 0, 32, 19][:num_experts]
    offsets = torch.zeros(num_experts + 1, dtype=torch.int32)
    offsets[1:] = torch.tensor(raw_counts, dtype=torch.int32).cumsum(0)
    m = int(offsets[-1].item())
    t_tokens = max(1, (m + topk - 1) // topk + 3)
    batches = [
        (
            torch.randn((t_tokens if gather else m, d), dtype=torch.bfloat16),
            torch.randn(m, dtype=torch.float32),
            torch.randint(0, t_tokens * topk, (m,), dtype=torch.int32),
            offsets,
        )
        for _ in range(3)
    ]
    ref_single_rna = legacy_accum([batches[0]], topk, gather, use_rna=True)
    ref_single_fp32 = legacy_accum([batches[0]], topk, gather, use_rna=False)
    ref_multi_rna = legacy_accum(batches, topk, gather, use_rna=True)
    x0, s0, p0, o0 = batches[0]
    # Test BOTH single-chunk AND multi-chunk (small max_scratch_bytes splitting across expert boundaries!)
    for sc_bytes in (1024 * 1024, d * 4 * 11):
        got = vk.grouped_syrk_triu(
            x0, s0, p0, o0, topk=topk, gather=gather, block_d=bd, block_k=bk, allow_tf32=True, max_scratch_bytes=sc_bytes
        )
        rel1 = float((got - ref_single_rna).norm() / ref_single_rna.norm().clamp(min=1e-12))
        assert rel1 < 1e-6, f"case={(num_experts, d, bd, bk, gather, sc_bytes)} rel1={rel1}"
        prefilled = torch.full_like(ref_single_fp32, 999.0)
        vk.grouped_syrk_triu(
            x0, s0, p0, o0, topk=topk, gather=gather, out=prefilled, accumulate=False, block_d=bd, block_k=bk, allow_tf32=False, max_scratch_bytes=sc_bytes
        )
        assert float((prefilled - ref_single_fp32).norm() / ref_single_fp32.norm().clamp(min=1e-12)) < 1e-6
        for e, cnt in enumerate(raw_counts):
            if cnt == 0:
                assert torch.all(prefilled[e] == 0.0)
    acc = torch.zeros_like(ref_multi_rna)
    for xb, sb, pb, ob in batches:
        vk.grouped_syrk_triu(
            xb, sb, pb, ob, topk=topk, gather=gather, out=acc, accumulate=True, block_d=bd, block_k=bk, allow_tf32=True, max_scratch_bytes=d * 4 * 13
        )
    rel3 = float((acc - ref_multi_rna).norm() / ref_multi_rna.norm().clamp(min=1e-12))
    assert rel3 < 1e-6, f"case={(num_experts, d, bd, bk, gather)} rel3={rel3}"
    sym = unpack_upper_triangle(acc, d)
    assert torch.equal(sym, sym.transpose(-1, -2))

# Verify smem budget rejection on explicit tile override
try:
    vk.grouped_syrk_triu(
        torch.randn((4, 128), dtype=torch.bfloat16),
        torch.ones((4,), dtype=torch.float32),
        torch.arange(4, dtype=torch.int32),
        torch.tensor([0, 4], dtype=torch.int32),
        topk=1,
        gather=False,
        block_d=128,
        block_k=64,
        num_stages=2,
    )
    raise AssertionError("Expected device smem budget ValueError")
except ValueError as exc:
    assert "exceeds device smem budget" in str(exc)
print("TRITON_INTERPRET_SYRK_OK")
"""
        proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
        assert proc.returncode == 0, f"TRITON_INTERPRET failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        assert "TRITON_INTERPRET_SYRK_OK" in proc.stdout


def test_gather_moments_loop_end_to_end_parity_and_host_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cut.fast_bf16 as fast_bf16
    from safetensors.torch import load_file

    # Mini looped MoE config: 4 layers, layers_per_block=2 (boundaries at 0, 2),
    # 3-pass recurrent core on layers 1..2 -> 8 visits total: 0, 1, 2, 1, 2, 1, 2, 3.
    cfg = TextConfig(
        hidden_size=16,
        num_layers=4,
        vocabulary_size=64,
        unpadded_vocabulary_size=64,
        query_heads=2,
        key_value_heads=1,
        head_size=8,
        relative_state_size=4,
        relative_extent=8,
        sliding_window=8,
        log_scaling_floor=8,
        log_scaling_alpha=0.1,
        rms_norm_epsilon=1e-6,
        query_key_clip=1.0,
        relative_clip=1.0,
        key_value_convolution_taps=4,
        final_logit_cap=30.0,
        layers_per_block=2,
        experts=6,
        experts_per_token=2,
        expert_intermediate_size=12,
        gate_cap=7.0,
        up_cap=7.0,
        route_scale=1.0,
        loop_start=1,
        loop_end=3,
        loop_passes=3,
        loop_gate_rank=4,
        sliding_layers=frozenset({0, 1, 3}),
        end_of_sequence_token=0,
    )

    torch.manual_seed(2026)
    weights: dict[str, torch.Tensor] = {
        "embed.weight": torch.randn((cfg.vocabulary_size, cfg.hidden_size), dtype=torch.bfloat16) * 0.2,
        "embed_norm.weight": torch.ones(cfg.hidden_size, dtype=torch.float32),
        "norm.weight": torch.ones(cfg.hidden_size, dtype=torch.float32),
        "attn_res.output_query": torch.randn((1, cfg.hidden_size), dtype=torch.float32) * 0.2,
        "middle_cycle_cross_pass_queries": torch.randn((2 * (cfg.loop_end - cfg.loop_start), cfg.hidden_size)) * 0.2,
        "middle_cycle_cross_pass_kv_queries": torch.randn((2 * (cfg.loop_end - cfg.loop_start), cfg.hidden_size)) * 0.2,
    }
    q_dim = cfg.query_heads * cfg.head_size
    kv_dim = cfg.key_value_heads * cfg.head_size
    rel_dim = cfg.query_heads * cfg.relative_state_size
    for l in range(cfg.num_layers):
        p = f"layers.{l}."
        if l > 0:
            n_q = 1 if cfg.is_sliding(l) else 3
            weights[f"attn_res.attn_queries.{l - 1}"] = torch.randn((n_q, cfg.hidden_size)) * 0.2
        weights[f"attn_res.mlp_queries.{l}"] = torch.randn((1, cfg.hidden_size)) * 0.2
        weights[p + "mlp_norm.weight"] = torch.ones(cfg.hidden_size)
        weights[p + "attn_sconv.weight"] = torch.randn((cfg.hidden_size, 1, 4)) * 0.1
        weights[p + "mlp_sconv.weight"] = torch.randn((cfg.hidden_size, 1, 4)) * 0.1
        weights[p + "mlp.gate.weight"] = torch.randn((cfg.experts, cfg.hidden_size)) * 0.2
        weights[p + "mlp.gate.bias"] = torch.randn(cfg.experts) * 0.05
        if cfg.is_sliding(l):
            weights[p + "attn_norm.weight"] = torch.ones(cfg.hidden_size)
            weights[p + "attn.k_sconv.weight"] = torch.randn((kv_dim, 1, 4)) * 0.1
            weights[p + "attn.v_sconv.weight"] = torch.randn((kv_dim, 1, 4)) * 0.1
        else:
            for w in "qkv":
                weights[p + f"{w}_input_norm.weight"] = torch.ones(cfg.hidden_size)
            for kv in ("k_sconv.", "v_sconv."):
                weights[p + "attn." + kv + "static_w"] = torch.randn((4, kv_dim)) * 0.1
                weights[p + "attn." + kv + "weight_proj"] = torch.randn((cfg.key_value_heads * 4, cfg.hidden_size)) * 0.1
        weights[p + "attn.wq_du.weight"] = torch.randn((q_dim, cfg.hidden_size)) * 0.1
        weights[p + "attn.wk_dv.weight"] = torch.randn((kv_dim, cfg.hidden_size)) * 0.1
        weights[p + "attn.wv_dv.weight"] = torch.randn((kv_dim, cfg.hidden_size)) * 0.1
        weights[p + "attn.wr_du.weight"] = torch.randn((rel_dim, cfg.hidden_size)) * 0.1
        weights[p + "attn.q_l2_clip.scale"] = torch.ones(cfg.head_size)
        weights[p + "attn.rel_l2_clip.scale"] = torch.ones(cfg.relative_state_size)
        weights[p + "attn.rel_logits_proj.proj"] = torch.randn((cfg.relative_state_size, cfg.relative_extent)) * 0.1
        weights[p + "attn.attn_sink_proj.weight"] = torch.randn((cfg.query_heads, cfg.hidden_size)) * 0.1
        weights[p + "attn.gate_attn.weight"] = torch.randn((q_dim, cfg.hidden_size)) * 0.1
        weights[p + "attn.wo_ud.weight"] = torch.randn((cfg.hidden_size, q_dim)) * 0.1
        if cfg.is_loop_layer(l):
            for which in ("attn", "k", "v", "mlp"):
                c = p + f"controllers.{which}."
                weights[c + "down_weight"] = torch.randn((cfg.loop_gate_rank, 2 * cfg.hidden_size)) * 0.1
                weights[c + "forget_weight"] = torch.randn((cfg.hidden_size, cfg.loop_gate_rank)) * 0.1
                weights[c + "gain_weight"] = torch.randn((cfg.hidden_size, cfg.loop_gate_rank)) * 0.1

    expert_layers_data = [
        SimpleNamespace(
            gate_up=torch.randn((cfg.experts, 2 * cfg.expert_intermediate_size, cfg.hidden_size), dtype=torch.bfloat16) * 0.1,
            down=torch.randn((cfg.experts, cfg.hidden_size, cfg.expert_intermediate_size), dtype=torch.bfloat16) * 0.1,
        )
        for _ in range(cfg.num_layers)
    ]

    class _MockExperts:
        def load(self, layer: int) -> None:
            del layer

        def drop(self) -> None:
            pass

        def __getitem__(self, layer: int):
            return expert_layers_data[layer]

    mock_model = SimpleNamespace(
        config=cfg,
        weights=weights,
        expert_layers=_MockExperts(),
        visits=cfg.visit_order(),
        device=torch.device("cpu"),
    )

    # Track exact forward dispatch types to prove list-based eager depth_mix_fp32 is preserved!
    observed_blocks_types: list[type] = []
    observed_prev_b_types: list[type] = []

    orig_loop_messages = fast_bf16.loop_messages_fp32

    def _checked_loop_messages(model, previous_blocks, previous_hidden, loop_layer):
        observed_prev_b_types.append(type(previous_blocks))
        assert isinstance(previous_blocks, list), f"Expected list for prev_b, got {type(previous_blocks)}"
        return orig_loop_messages(model, previous_blocks, previous_hidden, loop_layer)

    def _cpu_run_visit(
        model, fast_w, layer, hidden, blocks, messages, batch, kcfg,
        timings=None, attention_observer=None, moment_observer=None,
    ):
        observed_blocks_types.append(type(blocks))
        assert isinstance(blocks, list), f"Expected list for blocks (eager depth_mix_fp32), got {type(blocks)}"
        eps = cfg.rms_norm_epsilon
        p = f"layers.{layer}."
        if layer == 0:
            mixed = [hidden.float()] * 3
        else:
            dm = fast_bf16.depth_mix_fp32(weights[f"attn_res.attn_queries.{layer - 1}"], blocks + [hidden], cfg.hidden_size, eps)
            mixed = [dm[0], dm[0], dm[0]] if cfg.is_sliding(layer) else [dm[0], dm[1], dm[2]]
        if messages is not None:
            mixed = [
                fast_bf16.message_gate_fp32(model, fast_w, p, which, m_in, msg)
                for which, m_in, msg in zip(("attn", "k", "v"), mixed, messages[:3])
            ]
        normed = [
            fast_bf16.rms_norm_bf16(
                m_in, weights[p + ("attn_norm.weight" if cfg.is_sliding(layer) else f"{w}_input_norm.weight")], eps
            )
            for w, m_in in zip("qkv", mixed)
        ]
        if attention_observer is not None:
            attention_observer("query", normed[0])
            attention_observer("key", normed[1])
            attention_observer("value", normed[2])
        q_proj = torch.nn.functional.linear(normed[0], fast_w.bf16[p + "attn.wq_du.weight"])
        if attention_observer is not None:
            attention_observer("output", q_proj)
        attended = torch.nn.functional.linear(q_proj, fast_w.bf16[p + "attn.wo_ud.weight"])
        if cfg.is_block_boundary(layer):
            blocks.append(hidden)
            residual = attended.float()
        else:
            residual = hidden.float() + attended.float()
        mlp_in = fast_bf16.depth_mix_fp32(weights[f"attn_res.mlp_queries.{layer}"], blocks + [residual], cfg.hidden_size, eps)[0]
        if messages is not None:
            mlp_in = fast_bf16.message_gate_fp32(model, fast_w, p, "mlp", mlp_in, messages[3])
        mlp_normed = fast_bf16.rms_norm_bf16(mlp_in, weights[p + "mlp_norm.weight"], eps)

        scores = torch.sigmoid(torch.nn.functional.linear(mlp_normed.float(), weights[p + "mlp.gate.weight"]))
        chosen = torch.topk(scores + weights[p + "mlp.gate.bias"], cfg.experts_per_token, dim=-1).indices
        rw = scores.gather(1, chosen)
        rw = (rw / (rw.sum(-1, keepdim=True) + 1e-20)) * cfg.route_scale
        flat_chosen = chosen.reshape(-1)
        perm = torch.argsort(flat_chosen, stable=True).to(torch.int32)
        counts = torch.zeros(cfg.experts, dtype=torch.int64)
        counts.scatter_add_(0, flat_chosen.long(), torch.ones_like(flat_chosen, dtype=torch.int64))
        assert torch.equal(counts, torch.bincount(flat_chosen, minlength=cfg.experts))
        offsets = torch.zeros(cfg.experts + 1, dtype=torch.int32)
        torch.cumsum(counts, 0, out=offsets[1:])
        tok_idx = perm.long() // cfg.experts_per_token
        activated = torch.empty((perm.numel(), cfg.expert_intermediate_size), dtype=torch.bfloat16)
        down_out = torch.empty((perm.numel(), cfg.hidden_size), dtype=torch.bfloat16)
        el = model.expert_layers[layer]
        for e in range(cfg.experts):
            s, end = int(offsets[e]), int(offsets[e + 1])
            if s == end:
                continue
            gu = torch.nn.functional.linear(mlp_normed[tok_idx[s:end]], el.gate_up[e])
            g, u = gu[:, : cfg.expert_intermediate_size].float(), gu[:, cfg.expert_intermediate_size :].float()
            act = (torch.tanh(g / cfg.gate_cap) * cfg.gate_cap * torch.sigmoid(g) * torch.tanh(u / cfg.up_cap) * cfg.up_cap).to(torch.bfloat16)
            activated[s:end] = act
            down_out[s:end] = torch.nn.functional.linear(act, el.down[e])
        if moment_observer is not None:
            moment_observer(mlp_normed, activated, perm, offsets, rw)
        out_exp = torch.zeros((mlp_normed.shape[0], cfg.hidden_size), dtype=torch.float32)
        for idx_r in range(perm.numel()):
            p_flat = int(perm[idx_r])
            t_i, sl_i = divmod(p_flat, cfg.experts_per_token)
            out_exp[t_i] += down_out[idx_r].float() * rw[t_i, sl_i]
        return (residual + out_exp).to(torch.bfloat16)

    def _legacy_gather_reference(
        documents: list[list[int]],
        super_batch_tokens: int,
        micro_batch_tokens: int,
        yaqa_w: dict[str, torch.Tensor] | None,
        use_rna_ref: bool = False,
    ) -> tuple[dict[int, dict[str, torch.Tensor]], dict[int, dict[str, torch.Tensor]], torch.Tensor]:
        """Independent untouched legacy gather algorithm on IDENTICAL super-batch and micro-batch partitions."""
        fast_w = fast_bf16.FastWeights(mock_model)
        super_batches: list[list[list[int]]] = [[]]
        sb_t = 0
        for doc in documents:
            if super_batches[-1] and sb_t + len(doc) > super_batch_tokens:
                super_batches.append([])
                sb_t = 0
            super_batches[-1].append(doc)
            sb_t += len(doc)

        ref_moments: dict[int, dict[str, torch.Tensor]] = {}
        ref_attn: dict[int, dict[str, torch.Tensor]] = {}
        ref_final = torch.zeros((cfg.hidden_size, cfg.hidden_size), dtype=torch.float64)
        sb_tok_offset = 0
        table = weights["embed.weight"]
        exp_arange = torch.arange(cfg.experts, dtype=torch.int64)

        for sb_docs in super_batches:
            mbs: list[list[list[int]]] = [[]]
            mb_t = 0
            for doc in sb_docs:
                if mbs[-1] and mb_t + len(doc) > micro_batch_tokens:
                    mbs.append([])
                    mb_t = 0
                mbs[-1].append(doc)
                mb_t += len(doc)
            states = []
            cur_tok = sb_tok_offset
            for mb_docs in mbs:
                batch = fast_bf16.PackedBatch(mb_docs, cfg, torch.device("cpu"), fast_bf16.KernelConfig())
                h0 = fast_bf16.rms_norm_bf16(table[batch.token_ids], weights["embed_norm.weight"], cfg.rms_norm_epsilon)
                states.append(
                    {
                        "batch": batch,
                        "hidden": h0,
                        "blocks": [],
                        "before_loop": None,
                        "previous_pass": None,
                        "tok_start": cur_tok,
                        "tok_end": cur_tok + batch.total_tokens,
                    }
                )
                cur_tok += batch.total_tokens
            sb_tok_offset = cur_tok

            for v_idx, (layer, lp) in enumerate(cfg.visit_order()):
                if layer == cfg.loop_start:
                    for st in states:
                        if lp == 0:
                            st["before_loop"] = (st["hidden"], list(st["blocks"]))
                        else:
                            st["previous_pass"] = (st["blocks"][len(st["before_loop"][1]) + 1 :], st["hidden"])
                        st["hidden"] = st["before_loop"][0]
                        st["blocks"] = list(st["before_loop"][1])
                if layer == cfg.loop_end:
                    for st in states:
                        st["previous_pass"] = None
                h_gu = torch.zeros((cfg.experts, cfg.hidden_size, cfg.hidden_size), dtype=torch.float32)
                h_dn = torch.zeros((cfg.experts, cfg.expert_intermediate_size, cfg.expert_intermediate_size), dtype=torch.float32)
                tok_c = torch.zeros(cfg.experts, dtype=torch.float64)
                ws = torch.zeros(cfg.experts, dtype=torch.float64)
                w2s = torch.zeros(cfg.experts, dtype=torch.float64)
                a_sums: dict[str, torch.Tensor] = {}
                sl_tok = [0, 0]

                def _obs_a(which: str, inp: torch.Tensor):
                    inp_f = inp.float()
                    if which not in a_sums:
                        a_sums[which] = torch.zeros((inp.shape[1], inp.shape[1]), dtype=torch.float32)
                    a_sums[which].addmm_(inp_f.T, inp_f)

                def _obs_m(inp_bf, act_bf, perm, offsets, rw):
                    topk = rw.shape[1]
                    flat_w = rw.reshape(-1)[perm]
                    off_cpu = offsets.tolist()
                    tok_idx = perm.long() // topk
                    if yaqa_w is not None:
                        s0, s1 = sl_tok
                        gu_raw = yaqa_w["gate_up_sqrt_alpha"][v_idx, s0:s1].float()
                        if "chosen_experts" in yaqa_w:
                            y_ch = yaqa_w["chosen_experts"][v_idx, s0:s1]
                            cur_exp = torch.repeat_interleave(
                                torch.arange(cfg.experts, dtype=torch.int16),
                                torch.tensor([off_cpu[e + 1] - off_cpu[e] for e in range(cfg.experts)], dtype=torch.long),
                            )
                            matches = y_ch[tok_idx] == cur_exp[:, None]
                            hit = matches.any(dim=-1)
                            slot_m = matches.float().argmax(dim=-1)
                            gu_scale = torch.where(hit, gu_raw[tok_idx, slot_m], gu_raw.mean(dim=-1)[tok_idx])
                        else:
                            gu_scale = gu_raw.reshape(-1)[perm.long()]
                        dn_scale = yaqa_w["down_sqrt_alpha"][v_idx, s0:s1].float()[tok_idx] * flat_w
                    else:
                        gu_scale = flat_w
                        dn_scale = flat_w
                    counts_e = (offsets[1:] - offsets[:-1]).to(torch.int64)
                    tok_c.add_(counts_e.to(torch.float64))
                    exp_ids = torch.repeat_interleave(exp_arange, counts_e)
                    fwd = flat_w.double()
                    ws.index_add_(0, exp_ids, fwd)
                    w2s.index_add_(0, exp_ids, fwd.square())
                    for e in range(cfg.experts):
                        s, end = off_cpu[e], off_cpu[e + 1]
                        if s == end:
                            continue
                        xs = inp_bf[tok_idx[s:end]].float() * gu_scale[s:end, None]
                        as_ = act_bf[s:end].float() * dn_scale[s:end, None]
                        if use_rna_ref:
                            for arr_name, arr in (("xs", xs), ("as_", as_)):
                                u = arr.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
                                is_sp = (u & 0x7F800000) == 0x7F800000
                                r = torch.where(is_sp, u, (u + 0x1000) & 0xFFFFE000).to(torch.int32).view(torch.float32)
                                if arr_name == "xs":
                                    xs = r
                                else:
                                    as_ = r
                        h_gu[e].addmm_(xs.T, xs)
                        h_dn[e].addmm_(as_.T, as_)

                for st in states:
                    sl_tok[0], sl_tok[1] = st["tok_start"], st["tok_end"]
                    h_in = st["hidden"]
                    blks = list(st["blocks"])
                    msgs = None
                    if cfg.is_loop_layer(layer) and lp > 0:
                        msgs = orig_loop_messages(mock_model, list(st["previous_pass"][0]), st["previous_pass"][1], layer - cfg.loop_start)
                    new_h = _cpu_run_visit(
                        mock_model, fast_w, layer, h_in, blks, msgs, st["batch"], fast_bf16.KernelConfig(),
                        attention_observer=_obs_a, moment_observer=_obs_m,
                    )
                    st["hidden"] = new_h
                    if cfg.is_block_boundary(layer):
                        st["blocks"].append(h_in)

                h_gu_s = 0.5 * (h_gu + h_gu.transpose(-1, -2))
                h_dn_s = 0.5 * (h_dn + h_dn.transpose(-1, -2))
                pm = {
                    "gate_up_triu": fast_bf16.pack_upper_triangle(h_gu_s),
                    "down_triu": fast_bf16.pack_upper_triangle(h_dn_s),
                    "tokens": tok_c,
                    "weight": ws,
                    "weight_squared": w2s,
                }
                if layer not in ref_moments:
                    ref_moments[layer] = pm
                else:
                    for k, v in pm.items():
                        ref_moments[layer][k] = ref_moments[layer][k] + v
                ac = {k: v.double() for k, v in a_sums.items()}
                if layer not in ref_attn:
                    ref_attn[layer] = ac
                else:
                    for k, v in ac.items():
                        ref_attn[layer][k] = ref_attn[layer][k] + v

            for st in states:
                fin = fast_bf16.depth_mix_fp32(
                    weights["attn_res.output_query"], st["blocks"] + [st["hidden"]], cfg.hidden_size, cfg.rms_norm_epsilon
                )[0]
                fin = fast_bf16.rms_norm_bf16(fin, weights["norm.weight"], cfg.rms_norm_epsilon).double()
                ref_final += fin.T @ fin
        return ref_moments, ref_attn, ref_final

    monkeypatch.setattr(fast_bf16, "run_visit", _cpu_run_visit)
    monkeypatch.setattr(fast_bf16, "loop_messages_fp32", _checked_loop_messages)

    docs = [
        [1, 2, 3, 4, 5, 6],
        [7, 8, 9, 10, 11],
        [12, 13, 14, 15, 16, 17, 18],
        [19, 20, 21, 22],
        [23, 24, 25, 26, 27],
    ]
    total_tok = sum(map(len, docs))
    n_visits = len(cfg.visit_order())
    # Construct YAQA weights with deliberate hits AND misses (some chosen_experts = 99) to test mean fallback!
    yaqa_with_chosen = {
        "gate_up_sqrt_alpha": torch.rand((n_visits, total_tok, cfg.experts_per_token), dtype=torch.float32) + 0.5,
        "down_sqrt_alpha": torch.rand((n_visits, total_tok), dtype=torch.float32) + 0.5,
        "chosen_experts": torch.randint(0, cfg.experts + 2, (n_visits, total_tok, cfg.experts_per_token), dtype=torch.int16),
    }
    yaqa_slot_only = {
        "gate_up_sqrt_alpha": yaqa_with_chosen["gate_up_sqrt_alpha"],
        "down_sqrt_alpha": yaqa_with_chosen["down_sqrt_alpha"],
    }

    sb_lim, mb_lim = 12, 7
    test_scenarios = [
        ("in_ram", 200.0, None),
        ("on_disk", 1.0, None),
        ("yaqa_chosen", 200.0, yaqa_with_chosen),
        ("yaqa_slot", 200.0, yaqa_slot_only),
    ]
    import os
    from cut import vllm_kernels as vk_mod

    use_rna_ref = (
        os.environ.get("TRITON_INTERPRET") == "1"
        and type(vk_mod._grouped_syrk_triu_kernel).__name__ == "InterpretedFunction"
    )
    for mode_name, fake_ram_gb, yw in test_scenarios:
        observed_blocks_types.clear()
        observed_prev_b_types.clear()
        ref_m_all, ref_a_all, ref_final = _legacy_gather_reference(docs, sb_lim, mb_lim, yw, use_rna_ref=use_rna_ref)
        monkeypatch.setattr(fast_bf16, "_available_host_ram_gb", lambda _v=fake_ram_gb: _v)
        out_dir = tmp_path / f"test_{mode_name}"
        out_dir.mkdir()
        mf = fast_bf16._gather_moments_loop(
            model=mock_model,
            documents=docs,
            out_directory=out_dir,
            super_batch_tokens=sb_lim,
            micro_batch_tokens=mb_lim,
            kcfg=fast_bf16.KernelConfig(),
            yaqa_w=yw,
            yaqa_weighted=(yw is not None),
            dense_only=False,
            resident=True,
        )
        assert observed_blocks_types and all(t is list for t in observed_blocks_types)
        assert observed_prev_b_types and all(t is list for t in observed_prev_b_types)
        assert mf["in_ram_moments"] is (fake_ram_gb > 10.0)
        assert mf["tokens"] == total_tok and mf["documents"] == len(docs)

        # Forward activations, final moments, attention moments, counts, and weights MUST be bit-exact!
        got_final = load_file(out_dir / "final.safetensors")["final"]
        assert torch.equal(got_final, ref_final), f"{mode_name} final moments differed!"
        for l in range(cfg.num_layers):
            got_m = load_file(out_dir / f"layer{l:02d}.moments.safetensors")
            ref_m = ref_m_all[l]
            for k in ("tokens", "weight", "weight_squared"):
                assert torch.equal(got_m[k], ref_m[k]), f"{mode_name} layer {l} {k} not bit-exact!"
            for k in ("gate_up_triu", "down_triu"):
                rel = float((got_m[k] - ref_m[k]).norm() / ref_m[k].norm().clamp(min=1e-12))
                assert rel < 1e-6, f"{mode_name} layer {l} {k} rel_l2={rel}"
            got_a = load_file(out_dir / f"layer{l:02d}.attention.safetensors")
            for k in ("query", "key", "value", "output"):
                assert torch.equal(got_a[k], ref_a_all[l][k]), f"{mode_name} layer {l} attn {k} not bit-exact!"

    # Host RAM preflight fails closed before gather if RAM is unreadable (0.0) or too small for pageable footprint
    for bad_ram in (0.0, 1e-9):
        monkeypatch.setattr(fast_bf16, "_available_host_ram_gb", lambda _v=bad_ram: _v)
        with pytest.raises(RuntimeError, match="Insufficient or unreadable host RAM"):
            fast_bf16._gather_moments_loop(
                model=mock_model,
                documents=docs,
                out_directory=tmp_path / "oom_dir",
                super_batch_tokens=sb_lim,
                micro_batch_tokens=mb_lim,
                kcfg=fast_bf16.KernelConfig(),
                yaqa_w=None,
                yaqa_weighted=False,
                dense_only=False,
                resident=True,
            )

# SPDX-License-Identifier: FSL-1.1-ALv2
"""CPU unit tests for pinned in-memory T3 teacher sculpting in `heal.standalone_train`."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file

TRELLIS_ROOT = Path(__file__).resolve().parent.parent / "trellis"
if str(TRELLIS_ROOT) not in sys.path:
    sys.path.insert(0, str(TRELLIS_ROOT))

import heal.standalone_train as st  # noqa: E402

REAL_BASIS = (
    Path(__file__).resolve().parent.parent
    / "excision"
    / "results_teacher_sculptor_v1"
    / "teacher_sculptor_basis_L6_L23.pt"
)
LAUNCHER_SH = TRELLIS_ROOT / "heal" / "run_public_t3_qah.sh"


class _DummyLayer(nn.Module):
    def __init__(self, wo: torch.Tensor, *, fp8_wo: object | None = None) -> None:
        super().__init__()
        self.register_buffer("wo_ud", wo.clone(), persistent=False)
        self._fp8_wo = fp8_wo


class _DummyStage:
    def __init__(
        self,
        layer_ids: list[int],
        wo_by_layer: dict[int, torch.Tensor],
        *,
        stage_id: int = 0,
        is_teacher: bool = True,
        hidden_size: int = 2304,
        query_heads: int = 24,
        head_size: int = 128,
        fp8_wo_layer: int | None = None,
    ) -> None:
        self.is_teacher = is_teacher
        self.stage_id = stage_id
        self.layer_ids = list(layer_ids)
        self.config = SimpleNamespace(
            hidden_size=hidden_size,
            query_heads=query_heads,
            head_size=head_size,
        )
        self.layers = nn.ModuleDict(
            {
                str(li): _DummyLayer(
                    wo_by_layer[li],
                    fp8_wo=("dummy_fp8" if fp8_wo_layer == li else None),
                )
                for li in layer_ids
            }
        )


def _bit_exact(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and bool(torch.equal(a.contiguous().reshape(-1).view(torch.uint8), b.contiguous().reshape(-1).view(torch.uint8)))
    )


def _make_synthetic_wo_all24(seed: int = 42, hidden: int = 2304, in_dim: int = 3072) -> dict[int, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return {
        li: (torch.randn((hidden, in_dim), generator=g, dtype=torch.float32) * 0.04).to(torch.bfloat16).contiguous()
        for li in range(24)
    }


def _minimal_config_bytes() -> bytes:
    cfg = {
        "eos_token_id": 2,
        "text_config": {
            "hidden_size": 2304,
            "num_hidden_layers": 24,
            "vocab_size": 200064,
            "unpadded_vocab_size": 200000,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "d_rel": 32,
            "rel_extent": 4,
            "sliding_window_size": 512,
            "log_scaling_n_floor": 128,
            "log_scaling_alpha": 0.1,
            "rms_norm_eps": 1e-6,
            "qk_l2_clip_threshold": 10.0,
            "rel_l2_clip_threshold": 10.0,
            "sconv_kernel_size": 4,
            "final_logit_softcapping": 30.0,
            "n_layers_per_attn_res_block": 3,
            "n_routed_experts": 128,
            "num_experts_per_tok": 8,
            "intermediate_size": 768,
            "mlp_gate_softcap": 15.0,
            "mlp_up_softcap": 15.0,
            "route_scale": 1.0,
            "local_layer_ids": [0, 1, 2, 3, 4],
            "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64},
        },
    }
    return json.dumps(cfg).encode("utf-8")


@pytest.mark.skipif(not REAL_BASIS.is_file(), reason="Pinned T3 basis file not present locally")
def test_pp1_and_pp2_bit_exact_and_reference_parity() -> None:
    wo_init = _make_synthetic_wo_all24(seed=1337, hidden=2304, in_dim=24 * 128)
    raw_bytes = REAL_BASIS.read_bytes()
    assert hashlib.sha256(raw_bytes).hexdigest() == st.TEACHER_SCULPTOR_T3_BASIS_SHA256
    basis_sha, attn_dirs, layer_alphas = st._load_and_verify_t3_basis(REAL_BASIS, hidden_size=2304)
    assert basis_sha == st.TEACHER_SCULPTOR_T3_BASIS_SHA256
    assert sorted(layer_alphas.keys()) == list(range(6, 24))

    t_pp1 = _DummyStage(list(range(24)), wo_init, stage_id=0, is_teacher=True)
    rep_pp1 = st.apply_teacher_sculptor_t3_in_memory(t_pp1, REAL_BASIS, raw_basis_bytes=raw_bytes)
    assert rep_pp1["layers_edited_local"] == list(range(6, 24))
    assert rep_pp1["max_err_fp32"] <= 1e-5
    assert rep_pp1["max_harm_fp32"] <= 1e-5
    assert rep_pp1["max_err_bf16"] <= 5e-3
    assert rep_pp1["max_harm_bf16"] <= 5e-3

    t_s0 = _DummyStage(list(range(0, 12)), wo_init, stage_id=0, is_teacher=True)
    t_s1 = _DummyStage(list(range(12, 24)), wo_init, stage_id=1, is_teacher=True)
    rep_s0 = st.apply_teacher_sculptor_t3_in_memory(t_s0, REAL_BASIS)
    rep_s1 = st.apply_teacher_sculptor_t3_in_memory(t_s1, REAL_BASIS)
    assert rep_s0["layers_edited_local"] == list(range(6, 12))
    assert rep_s1["layers_edited_local"] == list(range(12, 24))

    for li in range(24):
        pp2_wo = t_s0.layers[str(li)].wo_ud if li < 12 else t_s1.layers[str(li)].wo_ud
        assert _bit_exact(t_pp1.layers[str(li)].wo_ud, pp2_wo), f"PP=1 vs PP=2 mismatch at L{li}"
        if li < 6:
            assert _bit_exact(t_pp1.layers[str(li)].wo_ud, wo_init[li]), f"Unedited L{li} drifted"
        else:
            alpha = 0.5 if li < 18 else 1.0
            rec = attn_dirs[li]
            u = torch.stack([rec["u_orth"], rec["u_bias"]], dim=1).float()
            w0 = wo_init[li].float()
            want = (w0 - alpha * (u @ (u.T @ w0))).to(torch.bfloat16).contiguous()
            assert _bit_exact(t_pp1.layers[str(li)].wo_ud, want), f"Reference formula mismatch at L{li}"


@pytest.mark.skipif(not REAL_BASIS.is_file(), reason="Pinned T3 basis file not present locally")
def test_fail_closed_guards_and_pinned_fd_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    wo_init = _make_synthetic_wo_all24(seed=7, hidden=2304, in_dim=24 * 128)

    with pytest.raises(RuntimeError, match="non-teacher"):
        st.apply_teacher_sculptor_t3_in_memory(_DummyStage(list(range(24)), wo_init, is_teacher=False), REAL_BASIS)

    with pytest.raises(RuntimeError, match="_fp8_wo"):
        st.apply_teacher_sculptor_t3_in_memory(
            _DummyStage(list(range(24)), wo_init, is_teacher=True, fp8_wo_layer=10), REAL_BASIS
        )

    bad_dtype = dict(wo_init)
    bad_dtype[6] = wo_init[6].float()
    with pytest.raises(RuntimeError, match="Expected BF16"):
        st.apply_teacher_sculptor_t3_in_memory(_DummyStage(list(range(24)), bad_dtype, is_teacher=True), REAL_BASIS)

    bad_shape = dict(wo_init)
    bad_shape[18] = torch.zeros((2304, 1024), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="Unexpected shape"):
        st.apply_teacher_sculptor_t3_in_memory(_DummyStage(list(range(24)), bad_shape, is_teacher=True), REAL_BASIS)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        bad_basis = td_p / "tampered.pt"
        bad_basis.write_bytes(b"tampered-bytes")
        with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
            st._load_and_verify_t3_basis(bad_basis, hidden_size=2304)

        # Leaf symlink rejected via O_NOFOLLOW
        link_basis = td_p / "link.pt"
        os.symlink(REAL_BASIS, link_basis)
        with pytest.raises(OSError):
            st._load_and_verify_t3_basis(link_basis, hidden_size=2304)

        # Ancestor directory symlink rejected via O_DIRECTORY | O_NOFOLLOW walk
        real_dir = td_p / "real_dir"
        real_dir.mkdir()
        (real_dir / "file.bin").write_bytes(b"abc")
        link_dir = td_p / "link_dir"
        os.symlink(real_dir, link_dir)
        with pytest.raises(OSError):
            st._read_regular_file_bytes_nofollow(link_dir / "file.bin")

        # '..' parent traversal rejected
        with pytest.raises(RuntimeError, match="traversal"):
            st._normalize_nofollow_parts(real_dir / ".." / "tampered.pt")

        # Pinned-fd base authentication: verify wrong hash fails, and valid hash stays inode-bound even after unlink!
        shipped = td_p / "shipped"
        shipped.mkdir()
        cfg_bytes = _minimal_config_bytes()
        (shipped / "config.json").write_bytes(cfg_bytes)
        ckpt_path = shipped / "model-00001-of-00001.safetensors"
        orig_t = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
        save_file({"dummy.weight": orig_t}, str(ckpt_path))
        ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
        cfg_sha = hashlib.sha256(cfg_bytes).hexdigest()

        with pytest.raises(RuntimeError, match="pinned base config.json SHA-256"):
            st._open_and_verify_shipped_base_for_t3(shipped)

        monkeypatch.setattr(st, "TEACHER_SCULPTOR_T3_BASE_CONFIG_SHA256", cfg_sha)
        with pytest.raises(RuntimeError, match="intact base model-00001-of-00001.safetensors SHA-256"):
            st._open_and_verify_shipped_base_for_t3(shipped)

        monkeypatch.setattr(st, "TEACHER_SCULPTOR_T3_BASE_CKPT_SHA256", ckpt_sha)
        v_cfg, ckpt_fd = st._open_and_verify_shipped_base_for_t3(shipped)
        try:
            assert v_cfg.hidden_size == 2304
            assert v_cfg.query_heads == 24
            # Swap the pathname on disk AFTER verification: reading /proc/self/fd/<ckpt_fd> MUST still return original!
            save_file({"dummy.weight": torch.zeros((4, 4), dtype=torch.bfloat16)}, str(ckpt_path))
            with safe_open(f"/proc/self/fd/{ckpt_fd}", framework="pt", device="cpu") as sf:
                got_t = sf.get_tensor("dummy.weight")
            assert _bit_exact(got_t, orig_t)
        finally:
            os.close(ckpt_fd)


def _worker_coordinated_fail(rank: int, world_size: int, init_file: str, q: mp.Queue) -> None:
    dist.init_process_group(backend="gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    try:
        topo = SimpleNamespace(rank=rank, device=torch.device("cpu"))

        def _maybe_fail() -> str:
            if rank == 1:
                raise ValueError("simulated rank-1 failure")
            return "rank0-ok"

        try:
            st._run_coordinated(topo, "test_step", _maybe_fail)  # type: ignore[arg-type]
            q.put((rank, "unexpected_success"))
        except RuntimeError as exc:
            q.put((rank, str(exc)))
    finally:
        dist.destroy_process_group()


def test_coordinated_error_prevents_rank_stranding() -> None:
    with tempfile.TemporaryDirectory() as td:
        init_file = str(Path(td) / "dist_init")
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        procs = [
            ctx.Process(target=_worker_coordinated_fail, args=(r, 2, init_file, q))
            for r in range(2)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=30)
            assert p.exitcode == 0, f"Worker exited with code {p.exitcode}"
        results = dict([q.get(timeout=5), q.get(timeout=5)])
        assert "simulated rank-1 failure" in results[0]
        assert "simulated rank-1 failure" in results[1]


def test_contract_schema_cli_and_launcher() -> None:
    c_off = st.build_teacher_sculptor_contract(None)
    assert c_off == {"enabled": False}

    c_on = st.build_teacher_sculptor_contract(Path("/tmp/any_name_basis.pt"))
    assert c_on["enabled"] is True
    assert c_on["preset"] == "Loop50_Coda100_wo_ud"
    assert c_on["basis_sha256"] == st.TEACHER_SCULPTOR_T3_BASIS_SHA256
    assert c_on["loop_alpha"] == 0.5
    assert c_on["coda_alpha"] == 1.0
    assert c_on["layers_edited"] == list(range(6, 24))
    assert "any_name_basis.pt" not in str(c_on)

    args = st.parse_args(
        [
            "--mode",
            "verify-step0",
            "--shipped-dir",
            "/tmp/shipped",
            "--fit-dir",
            "/tmp/fit",
            "--output-dir",
            "/tmp/out",
            "--teacher-sculptor-basis",
            "/tmp/basis.pt",
        ]
    )
    assert args.teacher_sculptor_basis == Path("/tmp/basis.pt")

    assert LAUNCHER_SH.is_file()
    rc = subprocess.run(["bash", "-n", str(LAUNCHER_SH)], capture_output=True, text=True)
    assert rc.returncode == 0, rc.stderr
    src = LAUNCHER_SH.read_text()
    assert "--teacher-sculptor-basis" in src
    assert 'FIT_TAG="public-v945-bw-kkt"' in src
    assert "verify_stage_contract_and_predecessor" in src
    assert "SMOKE RELOAD PARITY PASSED" in src


def test_modal_dirfd_sync_and_prune_preserves_offload() -> None:
    import heal.modal_public_t3_qah as mpq

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        src = td_p / "src"
        dst = td_p / "dst"
        (src / "resume" / "step-10").mkdir(parents=True)
        (src / "resume" / "step-10" / "meta.json").write_text('{"step": 10}\n')
        (src / "resume" / "step-10" / "offload_stage0.pt").write_bytes(b"big-offload")
        # Pre-existing durable offload blob + superseded stale file on dst
        (dst / "resume" / "step-10").mkdir(parents=True)
        (dst / "resume" / "step-10" / "offload_stage0.pt").write_bytes(b"keep-me-offload")
        (dst / "resume" / "step-5").mkdir(parents=True)
        (dst / "resume" / "step-5" / "meta.json").write_text('{"step": 5}\n')

        n_cp, _, kept = mpq._copy_tree_dirfd_nofollow(src, dst, include_offload_state=False)
        assert n_cp == 1
        assert (dst / "resume" / "step-10" / "meta.json").is_file()
        n_pruned = mpq._prune_tree_dirfd_nofollow(dst, kept, include_offload_state=False)
        assert n_pruned == 1
        # Superseded step-5 pruned, excluded offload_stage0.pt preserved!
        assert not (dst / "resume" / "step-5" / "meta.json").exists()
        assert (dst / "resume" / "step-10" / "offload_stage0.pt").read_bytes() == b"keep-me-offload"

        # Symlink target inside dst rejected
        os.symlink(src / "resume" / "step-10" / "meta.json", dst / "bad_link")
        with pytest.raises(RuntimeError, match="symlink"):
            mpq._prune_tree_dirfd_nofollow(dst, kept, include_offload_state=False)

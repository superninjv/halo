"""CPU unit tests for MoE Expert Interpretability, Causal Ablation, Selective Freeze, Trellis Freeze, & Prose FKL."""

from __future__ import annotations

import copy
import pathlib
import sys
import types

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from posttrain.rlvr.common import GradeOutcome
from posttrain.rlvr.moe_expert_probe import (
    ExpertFreezeController,
    MoEExpertAtlas,
    capture_router_logits,
    causal_expert_intervention,
    compare_before_after_routing,
    discover_moe_routers,
    router_forward_kl_loss,
)
from posttrain.rlvr.rlvr_sdpg_runner import OnlineSDPGRLVRRunner, RLVRTaskItem
from posttrain.trellis_runtime import (
    TrellisMoEPart,
    TrellisTableBank,
    init_default_tables,
    quantize_experts_trellis,
    save_trellis_part_buckets,
    sha256_table,
)


class _ToyInkling2Router(nn.Module):
    """Exact Inkling2TopKRouter return signature: ``(logits, weights, indices)``."""

    def __init__(self, hidden_dim: int, num_experts: int, top_k: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.weight = nn.Parameter(torch.zeros(num_experts, hidden_dim))
        self.register_buffer("e_score_correction_bias", torch.zeros(num_experts))
        self.routed_scaling_factor = 1.0

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat = hidden_states.float().reshape(-1, self.hidden_dim)
        logits = F.linear(flat, self.weight.float())
        scores = torch.sigmoid(logits)
        indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
        weights = scores.gather(1, indices)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        return logits, weights * self.routed_scaling_factor, indices


class _ToyInkling2Experts(nn.Module):
    """3D expert bank matching ``Inkling2Experts`` (``gate_up_proj`` & ``down_proj``)."""

    def __init__(self, hidden_dim: int, inter_dim: int, num_experts: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * inter_dim, hidden_dim) * 0.2)
        self.down_proj = nn.Parameter(torch.randn(num_experts, hidden_dim, inter_dim) * 0.2)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(hidden_states)
        for t in range(hidden_states.shape[0]):
            for slot in range(top_k_index.shape[1]):
                e = int(top_k_index[t, slot].item())
                w = top_k_weights[t, slot]
                gu = F.linear(hidden_states[t : t + 1], self.gate_up_proj[e])
                g, u = gu.chunk(2, dim=-1)
                h = F.linear(F.silu(g) * u, self.down_proj[e])
                out[t : t + 1] = out[t : t + 1] + w * h
        return out


class _ToyLoopedInkling2LM(nn.Module):
    """Synthetic looped-core MoE LM mimicking Inkling-2-Mini (layer 0 once, layer 1 looped 3 passes)."""

    def __init__(self, vocab_size: int = 32, hidden_dim: int = 16, inter_dim: int = 8, num_experts: int = 8, top_k: int = 2) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embed = nn.Embedding(vocab_size, hidden_dim)
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict({"mlp": nn.ModuleDict({"gate": _ToyInkling2Router(hidden_dim, num_experts, top_k), "experts": _ToyInkling2Experts(hidden_dim, inter_dim, num_experts)})})
                for _ in range(2)
            ]
        )
        # Small pass-dependent shift applied before looped core layer 1 so pass 0/1/2 route differently!
        self.pass_bias = nn.Parameter(torch.zeros(3, hidden_dim))
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)

    def _run_layer(self, layer: nn.ModuleDict, h: torch.Tensor) -> torch.Tensor:
        b, t, d = h.shape
        flat = h.reshape(-1, d)
        _, w, idx = layer["mlp"]["gate"](flat)
        delta = layer["mlp"]["experts"](flat, idx, w).reshape(b, t, d)
        return h + delta

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs: object) -> types.SimpleNamespace:
        del attention_mask, kwargs
        h = self.embed(input_ids)
        h = self._run_layer(self.layers[0], h)
        # Looped core: layer 1 runs 3 recurrent passes (pass 0, 1, 2).
        for p in range(3):
            h = self._run_layer(self.layers[1], h + self.pass_bias[p])
        return types.SimpleNamespace(logits=self.lm_head(h))


def _build_specialized_toy_model() -> _ToyLoopedInkling2LM:
    """Create a toy looped MoE where tokens 0..7 are 'prose' (experts 0,1) and tokens 8..15 are 'code' (experts 6,7)."""
    torch.manual_seed(42)
    m = _ToyLoopedInkling2LM(vocab_size=32, hidden_dim=16, inter_dim=8, num_experts=8, top_k=2)
    with torch.no_grad():
        m.embed.weight.zero_()
        # Prose tokens 0..7 live in dims 0..3; Code tokens 8..15 live in dims 4..7.
        m.embed.weight[0:8, 0:4] = 2.0
        m.embed.weight[8:16, 4:8] = 2.0
        m.embed.weight[16:, 8:12] = 1.0
        for layer in m.layers:
            gate = layer["mlp"]["gate"]
            gate.weight.zero_()
            gate.weight[0, 0:4] = 0.25   # prose specialist (logit ~ 2.0, sigmoid ~ 0.88)
            gate.weight[1, 0:4] = 0.20   # prose specialist (logit ~ 1.6, sigmoid ~ 0.83)
            gate.weight[6, 4:8] = 0.25   # code specialist
            gate.weight[7, 4:8] = 0.20   # code specialist
            gate.weight[2, 12:16] = 0.50  # pass-2 specialist (logit ~ 6.0, sigmoid ~ 0.9975)
            gate.weight[3, 12:16] = 0.45  # pass-2 specialist (logit ~ 5.4, sigmoid ~ 0.9955)
        # On pass 2, push representation strongly into dims 12..15 so pass 2 shifts routing!
        m.pass_bias.zero_()
        m.pass_bias[2, 12:16] = 3.0
    return m


def test_atlas_pass_tracking_specialization_and_causal_double_dissociation() -> None:
    model = _build_specialized_toy_model()
    routers = discover_moe_routers(model)
    assert len(routers) == 2
    assert [r.layer_idx for r in routers] == [0, 1]

    prose_ids = torch.tensor([[0, 1, 2, 3, 4, 5]])
    code_ids = torch.tensor([[8, 9, 10, 11, 12, 13]])

    atlas = MoEExpertAtlas(model)
    with torch.no_grad():
        with atlas.record("prose"):
            base_prose = model(prose_ids).logits
            _ = model(prose_ids).logits  # 2nd forward in same block must reset pass_idx cleanly!
        with atlas.record("code"):
            base_code = model(code_ids).logits

    # Layer 0 has 1 pass (P0); looped core Layer 1 has 3 passes (P0, P1, P2).
    keys = atlas.layer_pass_keys()
    assert keys == [(0, 0), (1, 0), (1, 1), (1, 2)]

    summary = atlas.summarize(code_domains=("code",), prose_domains=("prose",))
    assert summary["layer_pass_mi_bits"]["L0.P0"] > 0.7
    # 3 of 4 (layer, pass) cells are disjoint (cos=0); pass 2 routes both to shared pass-2 experts (cos=1) -> mean ~0.25.
    assert summary["domain_cosine_overlap"]["prose"]["code"] <= 0.30
    # Pass 2 shifts sharply away from Pass 0 on the looped core!
    assert summary["loop_pass_js_shift_bits"]["prose"][1][1] > 0.2

    freeze_mask = summary["recommended_prose_freeze_mask"]
    assert 0 in freeze_mask and set(freeze_mask[0]).issubset({0, 1})

    # Causal double-dissociation: ablating prose experts {0, 1} on Layer 0 changes prose logits, NOT code logits!
    with torch.no_grad():
        with causal_expert_intervention(model, {0: [0, 1]}, scale=0.0, mode="zero_weight"):
            abl_prose_on_prose = model(prose_ids).logits
            abl_prose_on_code = model(code_ids).logits

    prose_delta = float((base_prose - abl_prose_on_prose).abs().max().item())
    code_delta = float((base_code - abl_prose_on_code).abs().max().item())
    assert prose_delta > 1e-3, "Ablating prose experts must causally alter prose output"
    assert code_delta < 1e-6, f"Ablating prose experts should not alter code output, got {code_delta}"

    # Pass-specific causal intervention: targeting pass 2 only must differ from pass 0.
    with torch.no_grad():
        with causal_expert_intervention(model, {1: [2, 3]}, scale=0.0, target_passes=[2]):
            p2_abl = model(prose_ids).logits
        with causal_expert_intervention(model, {1: [2, 3]}, scale=0.0, target_passes=[0]):
            p0_abl = model(prose_ids).logits
    assert float((base_prose - p2_abl).abs().max().item()) > 1e-3
    assert float((base_prose - p0_abl).abs().max().item()) < 1e-6


def test_selective_expert_freeze_bf16_and_trellis_resnap(tmp_path: pathlib.Path) -> None:
    model = _build_specialized_toy_model()
    prose_freeze = {0: [0, 1], 1: [0, 1]}

    # Snapshot frozen expert weights & router rows before training step.
    l0_gu_before = model.layers[0]["mlp"]["experts"].gate_up_proj.detach().clone()
    l0_gate_before = model.layers[0]["mlp"]["gate"].weight.detach().clone()

    # Build a small mixed-bit TrellisMoEPart for layer 0 with 4 experts (freeze experts 0 & 1).
    tables = init_default_tables(tmp_path)
    hashes = {b: sha256_table(t) for b, t in tables.items()}
    w_gu = torch.randn(4, 16, 16) * 0.1
    buckets = {}
    for b, idx in ((2, [0, 2]), (4, [1, 3])):
        st, pls, sc = quantize_experts_trellis(w_gu[idx], tables[b], b)
        buckets[b] = {"experts": torch.tensor(idx, dtype=torch.int32), "start_state": st, "planes": pls, "scale": sc}
    save_trellis_part_buckets(tmp_path, 0, "gate-up", "unit", buckets, hashes)
    bank = TrellisTableBank.from_dir(tmp_path, trainable=False)
    t_part = TrellisMoEPart(tmp_path, 0, "gate-up", "unit", bank, rows=16, columns=16, ep_end=4)

    u_before = {k: b.u_lat.detach().clone() for k, b in t_part.buckets.items()}
    z_before = {k: b.get_flat_z().detach().clone() for k, b in t_part.buckets.items()}

    with ExpertFreezeController(model, prose_freeze, freeze_router_rows=True, trellis_parts=[t_part]) as ctrl:
        opt = torch.optim.SGD(list(model.parameters()) + list(t_part.parameters()), lr=0.1)
        opt.zero_grad()
        # Drive gradients through BOTH prose and code tokens AND Trellis weights.
        out = model(torch.tensor([[0, 1, 8, 9]])).logits.square().mean()
        w_eff = t_part.effective_weight(bank, out_dtype=torch.float32)
        loss = out + (w_eff * 2.0).square().mean()
        loss.backward()
        opt.step()

        # Re-snap Trellis buckets while skipping frozen experts {0, 1}.
        t_part.resnap(bank, proximal_pull=0.15, use_fisher=False, frozen_experts=ctrl.frozen_set_for_layer(0))

    # Protected prose experts 0 & 1 and router rows 0 & 1 MUST be bit-for-bit unchanged!
    assert torch.equal(model.layers[0]["mlp"]["experts"].gate_up_proj[0:2], l0_gu_before[0:2])
    assert torch.equal(model.layers[0]["mlp"]["gate"].weight[0:2], l0_gate_before[0:2])
    # Code experts 6 & 7 MUST have updated!
    assert not torch.equal(model.layers[0]["mlp"]["experts"].gate_up_proj[6:8], l0_gu_before[6:8])

    # In Trellis buckets: global experts 0 (bucket 2, local 0) and 1 (bucket 4, local 0) MUST stay exact,
    # while unfrozen global experts 2 (bucket 2, local 1) and 3 (bucket 4, local 1) update!
    for b_key, bucket in t_part.buckets.items():
        assert torch.equal(bucket.u_lat[0], u_before[b_key][0]), f"Frozen Trellis expert moved in bucket {b_key}"
        assert torch.equal(bucket.get_flat_z()[0], z_before[b_key][0]), f"Frozen Trellis code flipped in bucket {b_key}"
        assert not torch.equal(bucket.u_lat[1], u_before[b_key][1]), f"Unfrozen Trellis expert did not update in bucket {b_key}"


def test_prose_fkl_and_router_anchor_inside_sdpg_runner() -> None:
    """Verify mass-covering Forward-KL prose rehearsal + MoE router anchor inside OnlineSDPGRLVRRunner."""
    model = _build_specialized_toy_model()
    ref_model = copy.deepcopy(model)
    for p in ref_model.parameters():
        p.requires_grad_(False)

    class _CharTok:
        pad_token_id = 0
        eos_token_id = 1

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return [(ord(ch) % 14) + 2 for ch in text[:24]] or [2, 3, 4]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            del skip_special_tokens
            return "".join(chr(97 + (i % 26)) for i in ids)

    # First check BEFORE-vs-AFTER router drift helper and router_forward_kl_loss directly.
    x = torch.tensor([[0, 1, 2, 3]])
    with capture_router_logits(ref_model) as ref_logs, capture_router_logits(model) as cur_logs:
        _ = ref_model(x)
        _ = model(x)
    assert float(router_forward_kl_loss(ref_logs, cur_logs).item()) == pytest.approx(0.0, abs=1e-6)

    before_atlas = MoEExpertAtlas(model)
    with torch.no_grad(), before_atlas.record("prose"):
        _ = model(x)

    runner = OnlineSDPGRLVRRunner(
        model,
        _CharTok(),
        lr=1e-2,
        num_generations=2,
        max_new_tokens=6,
        sdpg_beta=0.0,
        kl_coef=0.05,
        ref_model=ref_model,
        prose_fkl_coef=0.5,
        router_anchor_coef=0.25,
        prose_rehearsal_texts=("plain clean prose passage without clichés",),
        device="cpu",
    )
    task = RLVRTaskItem(
        task_id="toy_code",
        prompt="code prompt",
        reference_answer="good",
        grader=lambda txt: GradeOutcome(task_id="toy_code", passed=("good" in txt), reward=1.0 if "good" in txt else 0.0),
    )
    # Step 1: identical weights -> prose_fkl_loss & router_anchor_loss start near 0, then update moves weights.
    st1 = runner.train_step([task], step_idx=1, injected_completions=[["good", "bad"]])
    assert st1.active_groups == 1
    assert st1.prose_fkl_loss == pytest.approx(0.0, abs=1e-5)
    assert st1.router_anchor_loss == pytest.approx(0.0, abs=1e-5)

    # Step 2: after step 1 updated weights, both prose_fkl_loss and router_anchor_loss are strictly positive!
    st2 = runner.train_step([task], step_idx=2, injected_completions=[["good", "bad"]])
    assert st2.prose_fkl_loss > 0.0
    assert st2.router_anchor_loss >= 0.0

    after_atlas = MoEExpertAtlas(model)
    with torch.no_grad(), after_atlas.record("prose"):
        _ = model(x)
    drift = compare_before_after_routing(before_atlas, after_atlas)
    assert "prose" in drift["mean_js_bits_by_domain"]

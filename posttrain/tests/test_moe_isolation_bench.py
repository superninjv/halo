"""CPU unit tests for the 100%-public MoE Expert-Isolation Interpretability Benchmark."""

from __future__ import annotations

import pathlib
import sys

import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from posttrain.rlvr.moe_expert_probe import ExpertFreezeController
from posttrain.rlvr.moe_isolation_bench import (
    PUBLIC_PROSE_PASSAGES,
    build_public_probe_documents,
    measure_expert_weight_drift,
    run_moe_atlas_and_ablation,
    snapshot_3d_expert_weights,
)
from posttrain.tests.test_moe_expert_probe import _build_specialized_toy_model


class _SimpleTok:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [(ord(c) % 28) + 2 for c in text[:64]]


def test_public_probe_documents_and_4pass_ablation_benchmark() -> None:
    # 1. Verify public probe builder produces prose, math_prose, and all 5 code languages.
    pub_docs = build_public_probe_documents(_SimpleTok(), max_tokens=48)
    doms = {d["domain"] for d in pub_docs}
    assert {"prose_public", "math_prose", "code_c", "code_cpp", "code_rust", "code_go", "code_python"} <= doms
    assert len(PUBLIC_PROSE_PASSAGES) >= 6

    # 2. Run full 4-pass Causal Double-Dissociation Benchmark on specialized toy looped MoE.
    model = _build_specialized_toy_model()
    toy_docs = [
        {"domain": "prose_public", "label": "p0", "ids": [0, 1, 2, 3, 4, 5, 6, 7] * 3},
        {"domain": "prose_public", "label": "p1", "ids": [7, 6, 5, 4, 3, 2, 1, 0] * 3},
        {"domain": "code_c", "label": "c0", "ids": [8, 9, 10, 11, 12, 13, 14, 15] * 3},
        {"domain": "code_rust", "label": "r0", "ids": [15, 14, 13, 12, 11, 10, 9, 8] * 3},
    ]
    report = run_moe_atlas_and_ablation(model, toy_docs, device="cpu", ablation_fraction=0.25)
    assert report["num_routers"] == 2
    assert report["k_per_layer"] == 2
    ca = report["causal_ablation"]
    assert "delta_ablate_prose" in ca and "delta_ablate_code" in ca and "delta_ablate_random" in ca
    # Ablating prose experts must perturb prose NLL far more than code NLL (0.0 on code!).
    assert abs(ca["delta_ablate_prose"]["prose_public"]) > abs(ca["delta_ablate_prose"]["code_5lang_all"])

    # 3. Verify exact 0.0 weight drift measurement on frozen experts vs positive drift on unfrozen experts.
    frozen = {0: [0, 1], 1: [0, 1]}
    snap = snapshot_3d_expert_weights(model)
    with ExpertFreezeController(model, frozen, freeze_router_rows=True):
        opt = torch.optim.SGD(model.parameters(), lr=0.2)
        opt.zero_grad()
        loss = model(torch.tensor([[0, 1, 8, 9]])).logits.square().mean()
        loss.backward()
        opt.step()
    drift = measure_expert_weight_drift(snap, model, frozen)
    assert drift["strictly_zero_frozen_drift"] is True
    assert drift["frozen_max_l2_drift"] == 0.0
    assert drift["unfrozen_mean_l2_drift"] > 0.0

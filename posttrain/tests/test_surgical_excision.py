"""Unit tests for surgical MoE expert excision and selective-expert gradient masking."""

import pytest
import torch
import torch.nn as nn

from posttrain.excision.surgical_excision import (
    DEFAULT_MASK_PATH,
    ExcisionPlan,
    apply_surgical_excision,
    install_selective_expert_grad_masks,
)


class _DummyMoELayer(nn.Module):
    def __init__(self, num_experts: int = 128, hidden: int = 8, inter: int = 16):
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(hidden, num_experts, bias=False)
        self.mlp.experts = nn.Module()
        self.mlp.experts.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * inter, hidden))
        self.mlp.experts.down_proj = nn.Parameter(torch.randn(num_experts, hidden, inter))


class _DummyInkling(nn.Module):
    def __init__(self, num_layers: int = 24):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_DummyMoELayer() for _ in range(num_layers)])


def test_excision_mask_v2_excludes_false_positives_and_real_harm():
    plan = ExcisionPlan.from_json(DEFAULT_MASK_PATH)
    assert len(plan.excise_experts) == 60
    assert len(plan.excise_experts) <= plan.safety_ceiling
    assert set(plan.excise_experts).isdisjoint(plan.protected_experts)
    for fp in ((11, 24), (11, 124), (23, 54), (8, 111)):
        assert fp not in plan.excise_experts
    for rh in ((9, 104), (10, 32), (10, 70), (13, 62), (23, 54), (8, 111)):
        assert rh not in plan.excise_experts
    assert len(plan.frontend_to_scipaper_donors) == 32


@pytest.mark.parametrize("mode", ["transplant", "rand_init_small", "zero"])
def test_apply_surgical_excision_preserves_routers_and_non_target_experts(mode):
    torch.manual_seed(0)
    plan = ExcisionPlan.from_json(DEFAULT_MASK_PATH)
    model = _DummyInkling(num_layers=24)
    routers_before = [layer.mlp.gate.weight.detach().clone() for layer in model.model.layers]
    protected_before = {
        (l, e): (
            model.model.layers[l].mlp.experts.gate_up_proj.detach()[e].clone(),
            model.model.layers[l].mlp.experts.down_proj.detach()[e].clone(),
        )
        for l, e in plan.protected_experts
    }

    stats = apply_surgical_excision(model, plan, mode=mode, rand_scale=0.1, seed=7)
    assert stats["experts_excised"] == 60
    assert stats["layers_touched"] > 0

    for before, layer in zip(routers_before, model.model.layers, strict=True):
        torch.testing.assert_close(layer.mlp.gate.weight, before, atol=0.0, rtol=0.0)

    for (l, e), (gu_b, dn_b) in protected_before.items():
        torch.testing.assert_close(model.model.layers[l].mlp.experts.gate_up_proj[e], gu_b, atol=0.0, rtol=0.0)
        torch.testing.assert_close(model.model.layers[l].mlp.experts.down_proj[e], dn_b, atol=0.0, rtol=0.0)

    l0, e0 = plan.excise_experts[0]
    if mode == "transplant":
        donor = plan.clean_donor_by_layer[l0]
        torch.testing.assert_close(
            model.model.layers[l0].mlp.experts.gate_up_proj[e0],
            model.model.layers[l0].mlp.experts.gate_up_proj[donor],
            atol=0.0,
            rtol=0.0,
        )
    elif mode == "zero":
        assert torch.count_nonzero(model.model.layers[l0].mlp.experts.gate_up_proj[e0]) == 0


def test_selective_expert_grad_masks_zero_frozen_and_keep_trainable():
    torch.manual_seed(1)
    plan = ExcisionPlan.from_json(DEFAULT_MASK_PATH)
    model = _DummyInkling(num_layers=24)
    handles = install_selective_expert_grad_masks(model, trainable_experts=plan.excise_experts)
    try:
        loss = sum(
            layer.mlp.experts.gate_up_proj.pow(2).sum() + layer.mlp.experts.down_proj.pow(2).sum()
            for layer in model.model.layers
        )
        loss.backward()
        excised_set = set(plan.excise_experts)
        for l, layer in enumerate(model.model.layers):
            gu_g = layer.mlp.experts.gate_up_proj.grad
            dn_g = layer.mlp.experts.down_proj.grad
            assert gu_g is not None and dn_g is not None
            for e in range(128):
                if (l, e) in excised_set:
                    assert gu_g[e].abs().sum().item() > 0.0
                    assert dn_g[e].abs().sum().item() > 0.0
                else:
                    assert gu_g[e].abs().sum().item() == 0.0
                    assert dn_g[e].abs().sum().item() == 0.0
    finally:
        for h in handles:
            h.remove()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

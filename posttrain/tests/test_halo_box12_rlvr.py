"""CPU contracts for native Box-12 routing, delayed teacher credit and public grading."""

from __future__ import annotations

import copy
import inspect
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (_REPO_ROOT, _REPO_ROOT / "posttrain", _REPO_ROOT / "posttrain" / "trellis"):
    _s = str(_extra)
    if _s not in sys.path:
        sys.path.insert(0, _s)

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from heal import standalone_model as model  # noqa: E402
from heal.box12_actor_sync import sync_stage_to_sglang_trellis  # noqa: E402
from heal.distill import capped_log_probs  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from torch import nn  # noqa: E402

from posttrain.rootless_bwrap_sandbox import RootlessBwrapSandbox  # noqa: E402
from scripts import run_box12_halo_rlvr as run  # noqa: E402

_TASKS_DIR = os.environ.get("SYNRL_TASKS_DIR")
if _TASKS_DIR:
    _td = Path(_TASKS_DIR).expanduser().resolve()
    for _cand in (_td / "envs", _td.parent / "envs"):
        if _cand.is_dir() and str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
            break

tasks = pytest.importorskip("rlvr.halo_public_tasks")


def _router_fixture():
    generator = torch.Generator().manual_seed(701)
    x, gu, down, weight, bias = [
        torch.randn(shape, generator=generator) * 0.3 for shape in ((29, 8), (7, 12, 8), (7, 8, 6), (7, 8), (7,))
    ]
    return x.requires_grad_(), gu, down, weight.requires_grad_(), bias.requires_grad_()


def test_router_gradient():
    x, gu, down, w, b = _router_fixture()
    topk, experts, scale = 3, len(w), 1.5
    scores = torch.sigmoid(x @ w.T)
    chosen = (scores.detach() + b.detach()).topk(topk, dim=-1).indices
    rw = scores.gather(1, chosen)
    rw = rw / (rw.sum(-1, keepdim=True) + model.ROUTER_WEIGHT_SUM_EPSILON) * scale
    routed = model._route_moe_chunk(x, w, b, topk, experts, scale)[-1]
    torch.testing.assert_close(routed, rw, atol=0, rtol=0)
    coeff = torch.arange(topk, dtype=torch.float)

    def gradient(y):
        return torch.autograd.grad(y, w, retain_graph=True)[0]

    torch.testing.assert_close(gradient((routed * coeff).sum()), gradient((rw * coeff).sum()), rtol=0, atol=1e-6)
    # Evaluate every expert independently; no sorting, grouping, inverse permutation or combine kernel.
    outputs = []
    for up, dn in zip(gu, down, strict=True):
        mixed = F.linear(x, up).bfloat16().float()
        gate, value = mixed[:, 0::2], mixed[:, 1::2]
        act = ((gate / 3.0).tanh() * 3.0 * gate.sigmoid() * ((value / 4.0).tanh() * 4.0)).bfloat16()
        outputs.append(F.linear(act.float(), dn).bfloat16().float())
    selected = torch.stack(outputs, dim=1)[torch.arange(len(x))[:, None], chosen]
    expected = (selected * rw[..., None]).sum(1).bfloat16()
    args = (x, gu, down, w, b, topk, experts, scale, 3.0, 4.0)
    direct = gradient(expected.float().square().sum())
    assert direct.abs().max() > 0
    for out in (model._run_moe_chunk(*args), model._ChunkedMoEFn.apply(*args, 8)):
        diff = (gradient(out.float().square().sum()) - direct).abs().max().item()
        assert diff < 1e-4, diff
        assert torch.autograd.grad(out.sum(), b, allow_unused=True)[0] is None
    frozen = model._route_moe_chunk(x, w.detach(), b.detach(), topk, experts, scale)[-1]
    assert frozen.requires_grad and torch.equal(frozen, rw)
    assert model._route_moe_chunk(x.detach(), w.detach(), b.detach(), topk, experts, scale)[-1].requires_grad is False
    for cls in (model.StandaloneInklingLayer, model.StandaloneInklingStage):
        assert all(
            inspect.signature(cls).parameters[k].default is False for k in ("train_router", "train_router_bias")
        )


def _stage():
    # Real export code, omitting unrelated frozen experts/tables in the CPU fixture.
    stage = model.StandaloneInklingStage.__new__(model.StandaloneInklingStage)
    nn.Module.__init__(stage)
    stage.is_first = stage.is_last = True
    stage.config = SimpleNamespace(loop_start=0, loop_end=0, hidden_size=2304, is_loop_layer=lambda i: False)
    stage.cross_pass_queries = stage.cross_pass_kv_queries = stage.dense_file = stage.kv_quant_cfg = None
    stage.loop_slice = (0, 0)
    stage.table_bank = nn.Module()
    stage.table_bank.bits_tuple = ()
    stage.table_bank.save_tables = lambda directory: None
    stage.layers = nn.ModuleDict()
    stage.layer_ids = [9, 10]
    for i in stage.layer_ids:
        layer = nn.Module()
        layer.trellis_gate_up = layer.trellis_down = None
        layer.gate_weight = nn.Parameter(torch.full((128, 2304), 0.12345))
        layer.gate_bias = nn.Parameter(torch.full((128,), 0.031))
        for p in (layer.gate_weight, layer.gate_bias):
            model.apply_router_mask(p, i, ((9, 104), (10, 32), (10, 70)))
        stage.layers[str(i)] = layer
    return stage


def test_lock_export_sync(tmp_path):
    stage = _stage()
    groups = stage.build_param_groups(lr_router=0.002)
    assert len(groups) == 1 and groups[0]["lr"] == 0.002 and groups[0]["weight_decay"] == 0
    optimizer = torch.optim.AdamW(groups)
    snapshot = {n: p.detach().clone() for n, p in stage.named_parameters()}
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        sum(p.square().sum() for p in stage.parameters()).backward()
        optimizer.step()
        for name, p in stage.named_parameters():
            layer = int(name.split(".")[1])
            locked = torch.tensor([(layer, i) in {(9, 104), (10, 32), (10, 70)} for i in range(128)])
            assert torch.equal(p[locked], snapshot[name][locked])
            assert not p.grad[locked].count_nonzero() and (p.grad[~locked] != 0).all()
            assert torch.all(p[~locked] != snapshot[name][~locked])
    raw = stage.collect_raw_overrides()
    for i in stage.layer_ids:
        assert raw[f"layers.{i}.mlp.gate.weight"].shape == (128, 2304)
        assert raw[f"layers.{i}.mlp.gate.bias"].shape == (128,)
    folder = tmp_path / "output"
    stage.export_box12(folder, dense_output_name="dense.safetensors")
    run._check_export(stage, folder, "dense.safetensors")
    fresh = load_file(folder / "dense.safetensors")
    arena = {"raw." + key: torch.empty_like(value) for key, value in raw.items()}
    actor = SimpleNamespace(arena=SimpleNamespace(device=torch.device("cpu"), view=arena.__getitem__))
    sync_stage_to_sglang_trellis(stage, actor, verify_complete=True)
    for k, v in raw.items():
        assert fresh[k + ".raw"].dtype == torch.float32
        assert torch.equal(v, fresh[k + ".raw"]) and torch.equal(v, arena["raw." + k])
    stage.unmapped = nn.Parameter(torch.ones(1))
    with pytest.raises(RuntimeError, match="unmapped"):
        sync_stage_to_sglang_trellis(stage, actor, verify_complete=True)


def test_reply_mass():
    lengths = [1024] + [120] * 7
    mass = run.reply_weights([0] + [1] * 7, lengths).double().abs() * torch.tensor(lengths)
    assert (mass[0] / mass.sum()).item() == pytest.approx(0.5)
    old = mass * torch.tensor(lengths)
    assert (old[0] / old.sum()).item() == pytest.approx(1024 / (1024 + 120))


@pytest.mark.parametrize("beta", [0.0, 0.3])
def test_cutoff_and_packed_gradients(beta, monkeypatch):
    monkeypatch.setattr(run, "PACK", 8)
    monkeypatch.setattr(run, "CHUNK", 2)
    gen = torch.Generator().manual_seed(34)
    stage = SimpleNamespace(
        unembed_weight=torch.randn(11, 5, generator=gen), config=SimpleNamespace(final_logit_cap=3.0)
    )
    state = nn.Parameter(torch.randn(11, 5, generator=gen))
    seqs = [[0, 1, 2, 3, 4, 5, 6, 7, 8], [1, 4, 3], [2, 1], [8, 7, 2, 1]]
    scores = [0, 0, 1, 0]
    calls = []

    def forward(_stage, prefix, rows):
        if not torch.is_grad_enabled():
            calls.extend(rows)
        return torch.cat([state[seq] + prefix[0] * 0.03 for seq in rows])

    def lp(h):
        return capped_log_probs(h, stage.unembed_weight, 3.0)

    student = [lp(forward(stage, [1], [s])) for s in seqs]
    old = [
        a.gather(1, torch.tensor(s)[:, None]).detach().flatten().tolist() for a, s in zip(student, seqs, strict=True)
    ]
    adv = (torch.tensor(scores).float() - 0.25) / (torch.tensor(scores).float().std() + 1e-4)
    loss = 0.0
    for i, (a, s) in enumerate(zip(student, seqs, strict=True)):
        ratio = (a.gather(1, torch.tensor(s)[:, None]).flatten() - torch.tensor(old[i])).exp()
        loss = loss - adv[i] * ratio.mean() / len(scores)
        if beta and i in (1, 3):
            teacher = lp(forward(stage, [2], [s])).detach()
            loss = loss + beta * (a.exp() * (a - teacher)).sum(-1).mean() / 2
    expected = torch.autograd.grad(loss, state)[0]
    stats = run.backward_group(
        stage, [1], [2], seqs, old, scores, beta, finish_reasons=["length", "eos", "eos", "eos"], forward=forward
    )
    assert stats["target_tokens"] == (7 if beta else 0)
    assert calls == ([seqs[1], seqs[3]] if beta else [])
    torch.testing.assert_close(state.grad, expected, atol=1e-6, rtol=1e-5)
    stats = run.backward_group(
        stage, [1], None, seqs[:2], old[:2], [0, 1], beta, finish_reasons=["length", "eos"], forward=forward
    )
    assert not stats["target_tokens"]


def test_manifest_and_cpu_grading(tmp_path):
    needed = ("RSIE_BENCH_ROOT", "HUNCH_C_ROOT", "REDSTONE_BENCH_ROOT")
    if not all(os.getenv(name) for name in needed):
        pytest.skip("public checkouts not configured: " + ", ".join(needed))
    first, second = tmp_path / "first", tmp_path / "second"
    assert run.write_manifests(first, 137) == run.write_manifests(second, 137)
    catalog = run.load_manifests(first)
    train, evaluation = catalog["train"], catalog["eval"]
    assert evaluation == run.load_eval_manifest(first / "eval.jsonl")
    for key in ("id", "problem_id", "prompt"):
        assert {row[key] for row in train}.isdisjoint({row[key] for row in evaluation})
        modified = copy.deepcopy(evaluation[0])
        modified[key] = train[0][key]
        with pytest.raises(ValueError):
            tasks.validate_split(train, [modified])
    chosen = {}
    for row in train + evaluation:
        domain = row["domain"]
        key = (domain, row["meta"]["language"]) if domain in ("algos_multilang", "interface_tasks") else domain
        chosen.setdefault(key, row)
    assert len({row["meta"]["language"] for row in train if row["domain"] == "algos_multilang"}) == 5
    probe = RootlessBwrapSandbox().run("import os;print(os.path.exists('/etc/passwd'))")
    assert probe.returncode == 0 and probe.stdout.strip() == "False"
    with run._pool(2) as pool:
        jobs = [(row["id"], pool.submit(run._grade, row, tasks.control_answer(row))) for row in chosen.values()]
        for name, job in jobs:
            result = job.result()
            assert result["passed"], (name, result)
    with (first / "eval.jsonl").open("a") as f:
        f.write(json.dumps(train[0]) + "\n")
    with pytest.raises(ValueError, match="changed eval"):
        run.load_eval_manifest(first / "eval.jsonl")

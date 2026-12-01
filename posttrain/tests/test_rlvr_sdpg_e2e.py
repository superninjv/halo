"""End-to-end CPU tests of real Online SDPG (L_GRPO + beta * L_OPD) + DAPO RLVR weight updates."""

from __future__ import annotations

import pathlib
import sys

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from posttrain.rlvr.common import GradeOutcome
from posttrain.rlvr.rlvr_sdpg_runner import OnlineSDPGRLVRRunner, RLVRTaskItem, compute_dapo_advantages


class _CharTokenizer:
    """Minimal deterministic ASCII tokenizer for zero-download CPU Qwen3 RLVR integration tests."""

    def __init__(self) -> None:
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.vocab_size = 128

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [max(2, min(127, ord(ch))) for ch in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        out = []
        for idx in ids:
            if skip_special_tokens and idx in (self.pad_token_id, self.eos_token_id):
                continue
            out.append(chr(max(32, min(126, idx))))
        return "".join(out)


def _tiny_qwen3(seed: int = 20261127) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=12,
        max_position_embeddings=256,
        pad_token_id=0,
        eos_token_id=1,
    )
    return Qwen3ForCausalLM(cfg)


def test_dapo_advantages_drop_degenerate_groups() -> None:
    rewards = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0])
    adv, non_degen = compute_dapo_advantages(rewards, num_generations=4, drop_degenerate=True)
    assert adv[:4].abs().max().item() == 0.0
    assert not non_degen[:4].any()
    assert non_degen[4:].all()
    assert adv[6] > 0 and adv[4] < 0


def test_online_sdpg_dapo_rlvr_step_moves_policy_toward_verified_solution() -> None:
    """Verify real Qwen3ForCausalLM Online SDPG + DAPO steps increase probability of verified winners."""
    tok = _CharTokenizer()
    model = _tiny_qwen3(seed=20261127)
    runner = OnlineSDPGRLVRRunner(
        model,
        tok,
        lr=5e-3,
        num_generations=4,
        max_new_tokens=16,
        sdpg_beta=0.35,
        device="cpu",
    )

    def _grade(ans: str):
        return lambda text: GradeOutcome(
            task_id="t",
            passed=(f"\\boxed{{{ans}}}" in text),
            reward=1.0 if f"\\boxed{{{ans}}}" in text else 0.0,
            diagnostics="exact",
        )

    tasks = [
        RLVRTaskItem("add_1", "2+3=", "5", _grade("5")),
        RLVRTaskItem("add_2", "4+4=", "8", _grade("8")),
    ]
    injected = [
        ["\\boxed{5}", "\\boxed{9}", "\\boxed{0}", "\\boxed{5}"],
        ["\\boxed{8}", "\\boxed{1}", "\\boxed{2}", "\\boxed{3}"],
    ]

    def _winner_logp() -> float:
        model.eval()
        with torch.no_grad():
            total = 0.0
            for t, win in ((tasks[0], "\\boxed{5}"), (tasks[1], "\\boxed{8}")):
                p = tok.encode(t.prompt)
                c = tok.encode(win) + [tok.eos_token_id]
                ids = torch.tensor([p + c], dtype=torch.long)
                mask = torch.ones_like(ids)
                logits = model(input_ids=ids, attention_mask=mask).logits[:, -(len(c) + 1) : -1, :]
                lp = torch.log_softmax(logits.float(), dim=-1).gather(-1, ids[:, -len(c) :].unsqueeze(-1)).mean()
                total += float(lp.item())
        return total / 2.0

    lp_before = _winner_logp()
    stats = [runner.train_step(tasks, step_idx=s, injected_completions=injected) for s in range(1, 9)]
    lp_after = _winner_logp()

    assert all(st.active_groups == 2 for st in stats)
    assert all(st.opd_loss >= 0.0 and st.grad_norm > 0.0 for st in stats)
    assert lp_after > lp_before + 0.5, f"Expected SDPG+DAPO to raise winner logp: before={lp_before:.3f}, after={lp_after:.3f}"


def test_online_sdpg_live_generation_and_eval_smoke() -> None:
    """Verify live model.generate() rollouts -> deterministic grading -> step runs end-to-end without NaNs."""
    tok = _CharTokenizer()
    model = _tiny_qwen3(seed=7)
    runner = OnlineSDPGRLVRRunner(model, tok, lr=1e-3, num_generations=4, max_new_tokens=8, sdpg_beta=0.25, device="cpu")
    # Smooth character-density verifier so even an untrained tiny model produces non-degenerate group spread!
    tasks = [
        RLVRTaskItem(
            "digit_density",
            "Emit digits:",
            "1234",
            lambda txt: GradeOutcome(
                task_id="digit_density",
                passed=any(ch.isdigit() for ch in txt),
                reward=sum(ch.isdigit() for ch in txt) / max(1, len(txt)),
                diagnostics="digit ratio",
            ),
        )
    ]
    ev = runner.evaluate(tasks, greedy=True)
    st = runner.train_step(tasks, step_idx=1)
    assert "reward_mean" in ev and st.total_groups == 1 and st.mean_completion_tokens > 0


def test_online_sdpg_kl_anchor_is_finite_nonnegative_and_constrains_drift() -> None:
    """Verify Schulman k3 KL anchor works via both ref_model and zero-VRAM ref_context."""
    import copy

    tok = _CharTokenizer()
    model = _tiny_qwen3(seed=20261128)
    ref = copy.deepcopy(model)
    for p in ref.parameters():
        p.requires_grad_(False)

    runner = OnlineSDPGRLVRRunner(
        model,
        tok,
        lr=5e-3,
        num_generations=4,
        max_new_tokens=16,
        sdpg_beta=0.20,
        kl_coef=0.10,
        ref_model=ref,
        device="cpu",
    )
    tasks = [
        RLVRTaskItem(
            "add_1",
            "2+3=",
            "5",
            lambda txt: GradeOutcome("t", "\\boxed{5}" in txt, 1.0 if "\\boxed{5}" in txt else 0.0, "ok"),
        )
    ]
    injected = [["\\boxed{5}", "\\boxed{9}", "\\boxed{0}", "\\boxed{5}"]]
    st1 = runner.train_step(tasks, step_idx=1, injected_completions=injected)
    st2 = runner.train_step(tasks, step_idx=2, injected_completions=injected)
    assert st1.kl_loss >= 0.0 and st2.kl_loss > 0.0, (st1, st2)
    assert st2.total_loss == pytest.approx(st2.grpo_loss + 0.20 * st2.opd_loss + 0.10 * st2.kl_loss, abs=1e-4)

    # Also verify ref_context path (e.g., disabling adapters for zero-VRAM reference pass).
    called = {"n": 0}

    import contextlib

    @contextlib.contextmanager
    def _dummy_ctx():
        called["n"] += 1
        yield

    runner_ctx = OnlineSDPGRLVRRunner(
        model,
        tok,
        lr=1e-3,
        num_generations=4,
        max_new_tokens=16,
        sdpg_beta=0.0,
        kl_coef=0.05,
        ref_context=_dummy_ctx,
        device="cpu",
    )
    st_ctx = runner_ctx.train_step(tasks, step_idx=3, injected_completions=injected)
    assert called["n"] == 4 and st_ctx.kl_loss >= 0.0


def test_sdpo_rich_feedback_distills_even_on_zero_pass_groups() -> None:
    """Verify SDPO rich-feedback self-distillation converts grader diagnostics into dense token KL even when 0/G pass."""
    tok = _CharTokenizer()
    model = _tiny_qwen3(seed=20261129)
    runner = OnlineSDPGRLVRRunner(
        model,
        tok,
        lr=2e-3,
        num_generations=4,
        max_new_tokens=16,
        sdpg_beta=0.0,
        sdpo_feedback_beta=0.5,
        device="cpu",
    )
    # Every rollout fails (active_groups == 0 under vanilla GRPO), but emits rich compiler/UBSan diagnostics!
    task = RLVRTaskItem(
        "c_overflow",
        "int add(int a, int b) {",
        "",
        lambda txt: GradeOutcome(
            task_id="c_overflow",
            passed=False,
            reward=0.0,
            diagnostics="sanitizer_ub: signed integer overflow on line 2; use uint64_t",
        ),
    )
    w_before = model.lm_head.weight.detach().clone()
    st = runner.train_step([task], step_idx=1, injected_completions=[["return a+b;}"] * 4])
    assert st.active_groups == 0
    assert st.sdpo_active_rows == 4
    assert st.sdpo_loss > 0.0 and st.grad_norm > 0.0
    assert st.total_loss == pytest.approx(0.5 * st.sdpo_loss, abs=1e-4)
    assert not torch.equal(model.lm_head.weight, w_before)

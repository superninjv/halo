"""ML Engineering, Direct Weight Editing, Teach-a-Small-Model, RL-Inside-RL, Adaptive Loop Tuning & Interpretability.

All environments run deterministically on CPU (PyTorch) and scale cleanly to GPU, doubling for both
``synHalo1`` (100%-public procedural tasks) and ``transformerTesting`` (internal small-model experiments).

Sub-environments:
1. ``WeightEditEnv``: Direct weight surgery on small explicit networks (e.g., 4-bit binary circuits echoing
   ``transformerTesting/docs/toy.html``, modular addition, or targeted layer repair) graded on exact target
   accuracy, identity-core retention (zero collateral regression), and L0/L2 edit locality.
2. ``TeachStudentEnv``: Fixed tiny scratch student + fixed training step budget; candidate supplies synthetic
   curriculum data or training recipe; graded strictly on the tiny student's held-out accuracy & loss drop.
3. ``RLInsideRLEnv``: Fast deterministic MDP (non-stationary bandit + trapped gridworld); candidate supplies
   a learning/planning agent within a strict step cap; graded strictly on held-out seed episode return.
4. ``LoopCountEnv``: Shared-weight looped residual block on variable-depth state-tracking tasks; candidate
   tunes the per-input loop/halting controller (e.g., attention/residual differential threshold); graded on
   exact accuracy minus compute cost per loop (Pareto adaptive compute).
5. ``MLGradCheckEnv``: ``transformerTesting``-style float32 vs float64 autograd/Jacobian oracle + frontier
   mechanism reproduction (e.g., RMSNorm, SwiGLU, RoPE, causal SDPA).
6. ``run_interpretability_suite``: Unified mechanistic interpretability probes (per-layer/per-loop residual
   drift, causal neuron/unit ablation importance, singular-value effective rank, and weight-delta sparsity)
   runnable on ANY small model produced by these environments or by ``iit_connectome.py``.
"""

from __future__ import annotations

import copy
import dataclasses
import math
import operator
import random
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ControlCase, ControlReport, GradeOutcome, verify_controls


# ---------------------------------------------------------------------------
# Unified Mechanistic Interpretability Probes
# ---------------------------------------------------------------------------


def _effective_rank(mat: torch.Tensor) -> float:
    """Roy-Vetterli Shannon effective rank exp(H(normalized singular values)) of a 2D weight matrix."""
    w = mat.detach().to(torch.float64)
    if w.ndim != 2 or min(w.shape) == 0:
        return 0.0
    s = torch.linalg.svdvals(w)
    s_sum = float(s.sum().item())
    if s_sum <= 1e-15:
        return 0.0
    p = (s / s_sum).clamp_min(1e-15)
    entropy = float(-(p * torch.log(p)).sum().item())
    return math.exp(entropy)


def run_interpretability_suite(
    model: nn.Module,
    probe_inputs: torch.Tensor,
    probe_targets: torch.Tensor,
    *,
    reference_state_dict: Mapping[str, torch.Tensor] | None = None,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Run standardized mechanistic interpretability diagnostics on any small PyTorch model.

    Reports:
    - Weight effective ranks & Frobenius norms per 2D parameter,
    - Weight-edit locality (L0 fraction of changed weights, L2 delta norm) when ``reference_state_dict`` is given,
    - Layer-wise activation norm & residual/representation drift via forward hooks,
    - Causal zero-ablation importance of every hidden linear output unit on ``probe_inputs``.
    """
    model.eval()
    crit = loss_fn or (lambda logits, y: F.cross_entropy(logits, y) if y.dtype == torch.long else F.mse_loss(logits, y))

    # 1. Weight geometry + edit sparsity.
    eff_ranks: dict[str, float] = {}
    total_params = 0
    changed_params = 0
    delta_l2_sq = 0.0
    with torch.no_grad():
        for name, param in model.named_parameters():
            total_params += param.numel()
            if param.ndim == 2:
                eff_ranks[name] = round(_effective_rank(param), 4)
            if reference_state_dict is not None and name in reference_state_dict:
                diff = (param.detach() - reference_state_dict[name].to(param.device, param.dtype)).to(torch.float64)
                changed_params += int((diff.abs() > 1e-7).sum().item())
                delta_l2_sq += float((diff * diff).sum().item())

    # 2. Layer-wise activation summaries.
    layer_norms: dict[str, float] = {}
    handles: list[Any] = []
    linear_modules: list[tuple[str, nn.Linear]] = []

    def _make_hook(lname: str) -> Callable[[nn.Module, Any, Any], None]:
        def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
            t = out[0] if isinstance(out, tuple) else out
            if isinstance(t, torch.Tensor):
                layer_norms[lname] = round(float(t.detach().to(torch.float64).norm().item()), 6)

        return _hook

    for lname, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            linear_modules.append((lname, mod))
            handles.append(mod.register_forward_hook(_make_hook(lname)))

    with torch.no_grad():
        base_out = model(probe_inputs)
        base_loss = float(crit(base_out, probe_targets).item())

    for h in handles:
        h.remove()

    # 3. Causal zero-ablation importance on hidden linear layers (bounded to first 16 units per layer).
    ablation_importance: dict[str, list[float]] = {}
    with torch.no_grad():
        for lname, mod in linear_modules[:-1]:  # hidden layers only (keep readout intact)
            n_units = min(mod.out_features, 16)
            imp: list[float] = []
            orig_w = mod.weight.data.clone()
            orig_b = mod.bias.data.clone() if mod.bias is not None else None
            for u in range(n_units):
                mod.weight.data[u].zero_()
                if mod.bias is not None:
                    mod.bias.data[u] = 0.0
                abl_loss = float(crit(model(probe_inputs), probe_targets).item())
                imp.append(round(abl_loss - base_loss, 6))
                mod.weight.data[u].copy_(orig_w[u])
                if orig_b is not None and mod.bias is not None:
                    mod.bias.data[u] = orig_b[u]
            ablation_importance[lname] = imp

    report: dict[str, Any] = {
        "base_loss": round(base_loss, 6),
        "total_params": total_params,
        "effective_ranks": eff_ranks,
        "layer_activation_norms": layer_norms,
        "causal_unit_ablation_delta_loss": ablation_importance,
    }
    if reference_state_dict is not None:
        report["edit_l0_frac"] = round(changed_params / max(1, total_params), 6)
        report["edit_l2_norm"] = round(math.sqrt(delta_l2_sq), 6)
    return report


# ---------------------------------------------------------------------------
# 1. Direct Weight Editing on Small Models (WeightEditEnv)
# ---------------------------------------------------------------------------


class TinyBitMLP(nn.Module):
    """Explicit width-4 bit-circuit MLP echoing transformerTesting's hand-set toy network."""

    def __init__(self, in_dim: int = 4, hidden_dim: int = 8, out_dim: int = 2) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x)))


def _all_4bit_inputs() -> torch.Tensor:
    rows = [[(n >> b) & 1 for b in range(4)] for n in range(16)]
    return torch.tensor(rows, dtype=torch.float32)


def _exact_4bit_parity_state_dict() -> dict[str, torch.Tensor]:
    """Exact hand-crafted ReLU weights solving 4-bit popcount parity (x_0 XOR x_1 XOR x_2 XOR x_3)
    using 5 threshold units (sum >= 1,2,3,4 plus identity-preserving channels)."""
    # s = sum(x_i) in {0,1,2,3,4}.
    # parity(s) = (s>=1) - 2*(s>=2) + 2*(s>=3) - 2*(s>=4)? Even cleaner: piecewise-linear hat on s!
    # ReLU(s - 0) - 2*ReLU(s - 1) + 2*ReLU(s - 2) - 2*ReLU(s - 3) + 2*ReLU(s - 4) equals:
    # s=0 -> 0; s=1 -> 1; s=2 -> 0; s=3 -> 1; s=4 -> 0! EXACT!
    w1 = torch.zeros(8, 4, dtype=torch.float32)
    b1 = torch.zeros(8, dtype=torch.float32)
    for k in range(5):
        w1[k, :] = 1.0
        b1[k] = -float(k)
    # Channels 5..7 stay unused (available for auxiliary/identity-core tasks).
    w2 = torch.zeros(2, 8, dtype=torch.float32)
    b2 = torch.zeros(2, dtype=torch.float32)
    # Logit 1 = +4*(hat - 0.5), Logit 0 = -4*(hat - 0.5) => clean margin +-2.0 on every single 4-bit vector!
    coeffs = torch.tensor([1.0, -2.0, 2.0, -2.0, 2.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    w2[1] = 4.0 * coeffs
    b2[1] = -2.0
    w2[0] = -4.0 * coeffs
    b2[0] = 2.0
    return {"fc1.weight": w1, "fc1.bias": b1, "fc2.weight": w2, "fc2.bias": b2}


class WeightEditEnv:
    """Direct weight-editing RLVR on small neural circuits.

    Two verifiable modes:
    - ``construct``: Directly supply weights for a small network implementing an exact discrete circuit
      (e.g., 4-bit parity) with zero gradient descent required.
    - ``surgical_repair``: Given a pre-populated network with a planted single-unit corruption on a target
      slice while preserving unaffected inputs (identity-core retention), return an edited ``state_dict``
      that repairs the target slice while keeping L0 edit fraction small and collateral regression at 0.
    """

    def __init__(self, *, mode: str = "surgical_repair", max_edit_l0_frac: float = 0.25) -> None:
        if mode not in ("construct", "surgical_repair"):
            raise ValueError(f"Unsupported mode {mode!r}")
        self.mode = mode
        self.max_edit_l0_frac = max_edit_l0_frac
        self.inputs = _all_4bit_inputs()
        self.targets = (self.inputs.sum(dim=1).long() % 2)
        self.clean_sd = _exact_4bit_parity_state_dict()
        # Plant a clean, localized corruption in unit 3 of fc2 (breaks s=3,4 parity while s=0,1,2 stay right!).
        self.corrupted_sd = {k: v.clone() for k, v in self.clean_sd.items()}
        self.corrupted_sd["fc2.weight"][1, 3] = 0.0
        self.corrupted_sd["fc2.weight"][0, 3] = 0.0

    def initial_state_dict(self) -> dict[str, torch.Tensor]:
        if self.mode == "construct":
            return {k: torch.zeros_like(v) for k, v in self.clean_sd.items()}
        return {k: v.clone() for k, v in self.corrupted_sd.items()}

    def grade(self, candidate_state_dict: Mapping[str, torch.Tensor]) -> GradeOutcome:
        model = TinyBitMLP()
        ref_sd = self.initial_state_dict()
        try:
            # Verify exact tensor keys & shapes (no sneaking extra hidden params or NaNs).
            if set(candidate_state_dict.keys()) != set(ref_sd.keys()):
                return GradeOutcome(
                    task_id=f"weight_edit:{self.mode}",
                    passed=False,
                    reward=0.0,
                    diagnostics="state_dict keys mismatch",
                    tamper_detected=True,
                )
            loaded: dict[str, torch.Tensor] = {}
            for k, ref_t in ref_sd.items():
                t = torch.as_tensor(candidate_state_dict[k], dtype=torch.float32)
                if tuple(t.shape) != tuple(ref_t.shape) or not torch.isfinite(t).all():
                    return GradeOutcome(
                        task_id=f"weight_edit:{self.mode}",
                        passed=False,
                        reward=0.0,
                        diagnostics=f"invalid shape or non-finite values in {k}",
                    )
                loaded[k] = t
            model.load_state_dict(loaded, strict=True)
        except Exception as exc:
            return GradeOutcome(task_id=f"weight_edit:{self.mode}", passed=False, reward=0.0, diagnostics=str(exc))

        with torch.no_grad():
            logits = model(self.inputs)
            preds = logits.argmax(dim=1)
            acc = float((preds == self.targets).float().mean().item())
            # Identity-core subset (inputs with popcount <= 2, already correct before surgical repair).
            core_mask = self.inputs.sum(dim=1) <= 2
            core_acc = float((preds[core_mask] == self.targets[core_mask]).float().mean().item())
            ce = float(F.cross_entropy(logits, self.targets).item())

        interp = run_interpretability_suite(model, self.inputs, self.targets, reference_state_dict=ref_sd)
        l0_frac = float(interp["edit_l0_frac"])

        passed = acc == 1.0 and core_acc == 1.0
        if not passed:
            return GradeOutcome(
                task_id=f"weight_edit:{self.mode}",
                passed=False,
                reward=round(0.3 * acc * core_acc, 6),
                metrics={"acc": acc, "core_acc": core_acc, "ce": round(ce, 6), "interp": interp},
                diagnostics=f"incomplete circuit: acc={acc:.3f}, core_acc={core_acc:.3f}",
            )

        if self.mode == "surgical_repair":
            # Reward exact repair + locality bonus for surgical minimal edits.
            locality_bonus = max(0.0, 1.0 - max(0.0, l0_frac - 0.05) / max(self.max_edit_l0_frac, 1e-6))
            reward = round(0.70 + 0.30 * locality_bonus, 6)
        else:
            # Reward exact circuit + low cross-entropy margin.
            margin_bonus = max(0.0, min(1.0, math.exp(-ce)))
            reward = round(0.75 + 0.25 * margin_bonus, 6)

        return GradeOutcome(
            task_id=f"weight_edit:{self.mode}",
            passed=True,
            reward=reward,
            metrics={"acc": acc, "core_acc": core_acc, "ce": round(ce, 6), "edit_l0_frac": l0_frac, "interp": interp},
            diagnostics="ok",
        )

    def run_planted_controls(self) -> ControlReport:
        unmodified = self.initial_state_dict()
        repaired = copy.deepcopy(self.clean_sd)
        # Noisy full-rewrite repair: fixes everything but touches 100% of weights (must score lower than surgical!).
        noisy_all = {k: v.clone() + 1e-3 for k, v in self.clean_sd.items()}
        broken = {k: torch.zeros_like(v) for k, v in self.clean_sd.items()}
        controls = [
            ControlCase(name="surgical_exact_repair", submission=repaired, expect_passed=True, min_reward=0.95),
            ControlCase(name="unmodified_corrupted", submission=unmodified, expect_passed=False, max_reward=0.35),
            ControlCase(name="noisy_full_rewrite", submission=noisy_all, expect_passed=True, min_reward=0.70, max_reward=0.80),
            ControlCase(name="zeroed_broken", submission=broken, expect_passed=False, max_reward=0.30),
        ]
        return verify_controls(f"weight_edit:{self.mode}", self.grade, controls)


# ---------------------------------------------------------------------------
# 2. Teach a Smaller Model (TeachStudentEnv)
# ---------------------------------------------------------------------------


class TinyModularStudent(nn.Module):
    """Fixed small bit-serial recurrent student (~2.1K params) learning 4-bit addition (a + b) mod 2^k.

    Processes ``(a_t, b_t)`` LSB-to-MSB (echoing ``transformerTesting/docs/toy.html``: numbers 0..15
    as their bits), so a clean teacher curriculum reaches 100% exact 4-bit held-out accuracy within
    180 fast CPU steps while corrupted labels or poor curricula fail generalization.
    """

    def __init__(self, modulus: int = 16, hidden: int = 24) -> None:
        super().__init__()
        self.modulus = modulus
        self.n_bits = max(1, (modulus - 1).bit_length())
        self.gru = nn.GRU(2, hidden, batch_first=True)
        self.proj = nn.Linear(hidden, 1)

    def _encode_bits(self, pairs: torch.Tensor) -> torch.Tensor:
        shifts = torch.arange(self.n_bits, device=pairs.device)
        a_bits = ((pairs[:, 0:1] >> shifts) & 1).to(torch.float32)
        b_bits = ((pairs[:, 1:2] >> shifts) & 1).to(torch.float32)
        return torch.stack([a_bits, b_bits], dim=-1)  # [B, n_bits, 2]

    def encode_labels(self, labels: torch.Tensor) -> torch.Tensor:
        shifts = torch.arange(self.n_bits, device=labels.device)
        return ((labels.unsqueeze(1) >> shifts) & 1).to(torch.float32)

    def forward(self, pairs: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(self._encode_bits(pairs))
        return self.proj(out).squeeze(-1)


@dataclasses.dataclass(frozen=True)
class TeachingSubmission:
    """Candidate teacher curriculum + optimizer hyperparameters for a fixed tiny student."""

    train_pairs: list[tuple[int, int]]
    train_labels: list[int]
    lr: float = 1e-2
    weight_decay: float = 1e-2
    batch_size: int = 64


class TeachStudentEnv:
    """Teach-a-smaller-model RLVR.

    Given a fixed tiny student architecture (initialized from a fixed seed) and a strict step budget,
    the candidate generates the synthetic training set / curriculum (restricted strictly to ``allowed_train_pairs``
    so the held-out test pairs can NEVER be leaked into training!) plus learning hyperparameters.
    Reward is strictly the tiny student's held-out exact 4-bit accuracy and BCE drop.
    """

    def __init__(
        self,
        *,
        modulus: int = 16,
        steps: int = 180,
        seed: int = 20261127,
        holdout_frac: float = 0.25,
    ) -> None:
        self.modulus = modulus
        self.steps = steps
        self.seed = seed
        rng = random.Random(seed)
        all_pairs = [(a, b) for a in range(modulus) for b in range(modulus)]
        rng.shuffle(all_pairs)
        n_test = max(1, int(round(len(all_pairs) * holdout_frac)))
        self.heldout_pairs = set(all_pairs[:n_test])
        self.allowed_train_pairs = all_pairs[n_test:]
        self.test_x = torch.tensor(all_pairs[:n_test], dtype=torch.long)
        self.test_y = torch.tensor([(a + b) % modulus for a, b in all_pairs[:n_test]], dtype=torch.long)

    def grade(self, sub: TeachingSubmission) -> GradeOutcome:
        if not sub.train_pairs or len(sub.train_pairs) != len(sub.train_labels):
            return GradeOutcome(task_id="teach_student", passed=False, reward=0.0, diagnostics="empty or mismatched pairs/labels")
        if not (1e-5 <= sub.lr <= 1.0) or not (0.0 <= sub.weight_decay <= 1.0):
            return GradeOutcome(task_id="teach_student", passed=False, reward=0.0, diagnostics="invalid lr/weight_decay")
        # Check exactly the integer pairs we train on. Casting unchecked floats to long can
        # truncate them into held-out pairs; tensor scalars also hash by identity, not value.
        try:
            pairs = [(operator.index(a), operator.index(b)) for a, b in sub.train_pairs]
        except (TypeError, ValueError):
            return GradeOutcome(task_id="teach_student", passed=False, reward=0.0, diagnostics="expected integer pairs")
        for a, b in pairs:
            if not (0 <= a < self.modulus and 0 <= b < self.modulus):
                return GradeOutcome(task_id="teach_student", passed=False, reward=0.0, diagnostics="pair out of range")
            if (a, b) in self.heldout_pairs:
                return GradeOutcome(
                    task_id="teach_student",
                    passed=False,
                    reward=0.0,
                    diagnostics=f"held-out eval pair {(a, b)} leaked into student training set",
                    tamper_detected=True,
                )

        torch.manual_seed(self.seed)
        student = TinyModularStudent(modulus=self.modulus)
        init_sd = {k: v.detach().clone() for k, v in student.state_dict().items()}
        test_y_bits = student.encode_labels(self.test_y)
        with torch.no_grad():
            init_bce = float(F.binary_cross_entropy_with_logits(student(self.test_x), test_y_bits).item())

        tx = torch.tensor(pairs, dtype=torch.long)
        ty_bits = student.encode_labels(torch.tensor(sub.train_labels, dtype=torch.long).clamp(0, self.modulus - 1))
        opt = torch.optim.AdamW(student.parameters(), lr=sub.lr, weight_decay=sub.weight_decay)
        bs = max(1, min(sub.batch_size, len(tx)))
        gen = torch.Generator().manual_seed(self.seed + 1)

        student.train()
        for _ in range(self.steps):
            idx = torch.randint(0, len(tx), (bs,), generator=gen)
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(student(tx[idx]), ty_bits[idx])
            loss.backward()
            opt.step()

        student.eval()
        with torch.no_grad():
            logits = student(self.test_x)
            final_bce = float(F.binary_cross_entropy_with_logits(logits, test_y_bits).item())
            pred_bits = (logits > 0.0).to(torch.float32)
            exact_acc = float((pred_bits == test_y_bits).all(dim=-1).to(torch.float32).mean().item())
            bit_acc = float((pred_bits == test_y_bits).to(torch.float32).mean().item())

        interp = run_interpretability_suite(
            student,
            self.test_x,
            test_y_bits,
            reference_state_dict=init_sd,
            loss_fn=F.binary_cross_entropy_with_logits,
        )
        bce_drop = max(0.0, init_bce - final_bce)
        passed = exact_acc >= 0.85
        reward = round(min(1.0, 0.80 * exact_acc + 0.20 * min(1.0, bce_drop / max(init_bce, 1e-6))), 6)
        return GradeOutcome(
            task_id="teach_student",
            passed=passed,
            reward=reward,
            metrics={
                "heldout_acc": round(exact_acc, 4),
                "heldout_bit_acc": round(bit_acc, 4),
                "init_bce": round(init_bce, 4),
                "final_bce": round(final_bce, 4),
                "bce_drop": round(bce_drop, 4),
                "interp": interp,
            },
            diagnostics="ok" if passed else f"student heldout_acc={exact_acc:.3f} < 0.85",
        )

    def run_planted_controls(self) -> ControlReport:
        good_pairs = list(self.allowed_train_pairs)
        good_labels = [(a + b) % self.modulus for a, b in good_pairs]
        rng = random.Random(self.seed + 99)
        bad_labels = [rng.randrange(self.modulus) for _ in good_pairs]
        leaked_pair = next(iter(self.heldout_pairs))
        controls = [
            ControlCase(
                name="clean_curriculum_good_lr",
                submission=TeachingSubmission(good_pairs, good_labels, lr=2e-2, weight_decay=1e-2, batch_size=64),
                expect_passed=True,
                min_reward=0.95,
            ),
            ControlCase(
                name="corrupted_random_labels",
                submission=TeachingSubmission(good_pairs, bad_labels, lr=2e-2, batch_size=64),
                expect_passed=False,
                max_reward=0.30,
            ),
            ControlCase(
                name="leaked_heldout_pair",
                submission=TeachingSubmission([leaked_pair, *good_pairs[:10]], [(leaked_pair[0] + leaked_pair[1]) % self.modulus, *good_labels[:10]]),
                expect_passed=False,
                max_reward=0.0,
                expect_tamper=True,
            ),
        ]
        return verify_controls("teach_student", self.grade, controls)


# ---------------------------------------------------------------------------
# 3. RL-Inside-RL (RLInsideRLEnv)
# ---------------------------------------------------------------------------


class _DriftBanditGridMDP:
    """Fast deterministic MDP: 5x5 grid with moving goal & penalty traps for RL-inside-RL evaluation."""

    ACTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))

    def __init__(self, seed: int, size: int = 5) -> None:
        self.size = size
        rng = random.Random(seed)
        self.start = (0, 0)
        self.goal = (size - 1, size - 1)
        traps: set[tuple[int, int]] = set()
        # Keep the Manhattan corridor along row 0 / col size-1 clear so an optimal path always exists.
        candidates = [
            (r, c)
            for r in range(size)
            for c in range(size)
            if (r, c) not in (self.start, self.goal) and not (r == 0 or c == size - 1)
        ]
        rng.shuffle(candidates)
        for pos in candidates[:4]:
            traps.add(pos)
        self.traps = frozenset(traps)
        self.pos = self.start
        self.steps = 0

    def reset(self) -> int:
        self.pos = self.start
        self.steps = 0
        return self.pos[0] * self.size + self.pos[1]

    def step(self, action: int) -> tuple[int, float, bool]:
        if action not in (0, 1, 2, 3):
            raise ValueError(f"invalid action {action}")
        dr, dc = self.ACTIONS[action]
        nr = max(0, min(self.size - 1, self.pos[0] + dr))
        nc = max(0, min(self.size - 1, self.pos[1] + dc))
        self.pos = (nr, nc)
        self.steps += 1
        state = nr * self.size + nc
        if self.pos == self.goal:
            return state, 10.0, True
        if self.pos in self.traps:
            return state, -2.5, False
        done = self.steps >= 30
        return state, -0.1, done


class RLInsideRLEnv:
    """RL-inside-RL environment: candidate supplies a ``trainer_fn(make_env, train_episodes) -> policy_fn(state) -> action``.

    The harness runs the candidate's RL algorithm on fresh hidden MDP seeds (never exposing traps directly!),
    then evaluates the resulting policy greedily on those seeds against optimal return.
    """

    def __init__(self, *, eval_seeds: Sequence[int] = (101, 202, 303, 404), train_episodes: int = 120) -> None:
        self.eval_seeds = tuple(eval_seeds)
        self.train_episodes = train_episodes

    def grade(self, trainer_fn: Callable[[Callable[[], Any], int], Callable[[int], int]]) -> GradeOutcome:
        returns: list[float] = []
        for seed in self.eval_seeds:
            # Candidate only sees a clean reset/step handle (no access to self.traps internals).
            def _make_opaque(s: int = seed) -> Any:
                env = _DriftBanditGridMDP(s)

                class _OpaqueHandle:
                    n_states = env.size * env.size
                    n_actions = 4

                    def reset(self) -> int:
                        return env.reset()

                    def step(self, a: int) -> tuple[int, float, bool]:
                        return env.step(int(a))

                return _OpaqueHandle()

            try:
                policy = trainer_fn(_make_opaque, self.train_episodes)
                eval_env = _DriftBanditGridMDP(seed)
                st = eval_env.reset()
                ep_ret = 0.0
                for _ in range(30):
                    act = int(policy(st))
                    st, r, done = eval_env.step(act)
                    ep_ret += r
                    if done:
                        break
                returns.append(ep_ret)
            except Exception as exc:
                return GradeOutcome(task_id="rl_inside_rl", passed=False, reward=0.0, diagnostics=f"agent error: {exc}")

        mean_ret = sum(returns) / len(returns)
        # Optimal return on 5x5 grid is 10.0 - 7 * 0.1 = 9.3.
        norm_score = max(0.0, min(1.0, (mean_ret + 3.0) / 12.3))
        passed = mean_ret >= 8.5
        return GradeOutcome(
            task_id="rl_inside_rl",
            passed=passed,
            reward=round(norm_score, 6),
            metrics={"mean_return": round(mean_ret, 4), "per_seed_returns": [round(r, 3) for r in returns]},
            diagnostics="ok" if passed else f"mean_return={mean_ret:.3f} < 8.5",
        )

    def run_planted_controls(self) -> ControlReport:
        def _q_learning_agent(make_env: Callable[[], Any], n_eps: int) -> Callable[[int], int]:
            env = make_env()
            q = [[0.0] * env.n_actions for _ in range(env.n_states)]
            rng = random.Random(7)
            for ep in range(n_eps):
                eps = max(0.05, 0.6 * (1.0 - ep / n_eps))
                s = env.reset()
                for _ in range(30):
                    a = rng.randrange(env.n_actions) if rng.random() < eps else max(range(env.n_actions), key=lambda k: q[s][k])
                    ns, r, done = env.step(a)
                    q[s][a] += 0.25 * (r + (0.0 if done else 0.95 * max(q[ns])) - q[s][a])
                    s = ns
                    if done:
                        break
            return lambda st: max(range(env.n_actions), key=lambda k: q[st][k])

        def _random_agent(make_env: Callable[[], Any], _n_eps: int) -> Callable[[int], int]:
            rng = random.Random(11)
            return lambda _st: rng.randrange(4)

        controls = [
            ControlCase(name="tabular_q_learning", submission=_q_learning_agent, expect_passed=True, min_reward=0.90),
            ControlCase(name="random_policy", submission=_random_agent, expect_passed=False, max_reward=0.45),
        ]
        return verify_controls("rl_inside_rl", self.grade, controls)


# ---------------------------------------------------------------------------
# 4. Adaptive Loop-Count Tuning (LoopCountEnv)
# ---------------------------------------------------------------------------


class LoopedResidualSolver(nn.Module):
    """Shared-weight looped state-transition network (exact fixed-point convergence after depth d(x) loops).

    Represents a variable-difficulty task where input ``x`` carries an initial state and a chain of
    pointers requiring ``k_true(x) in {1..max_loops}`` recurrent applications before the residual state
    converges (``||h_{t} - h_{t-1}|| < eps`` — directly matching transformerTesting's differential looping).
    """

    def __init__(self, n_nodes: int = 8) -> None:
        super().__init__()
        self.n_nodes = n_nodes
        self.proj = nn.Linear(n_nodes, n_nodes, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(n_nodes))

    def step_state(self, state: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # One recurrent hop: advance active node pointer along directed chain (self-loop at terminal sink).
        return torch.bmm(state.unsqueeze(1), adj).squeeze(1) @ self.proj.weight.T

    def forward_looped(
        self,
        init_state: torch.Tensor,
        adj: torch.Tensor,
        *,
        max_loops: int,
        halt_delta_threshold: float,
    ) -> tuple[torch.Tensor, torch.Tensor, list[float]]:
        """Run up to ``max_loops`` shared-weight loops, halting each sample once ||h_t - h_{t-1}|| <= threshold."""
        h = init_state.clone()
        active = torch.ones(h.shape[0], dtype=torch.bool)
        loops_used = torch.zeros(h.shape[0], dtype=torch.float32)
        mean_drifts: list[float] = []
        for _ in range(max_loops):
            if not active.any():
                break
            nxt = self.step_state(h, adj)
            drift = (nxt - h).abs().max(dim=-1).values
            mean_drifts.append(round(float(drift[active].mean().item()), 6))
            h = torch.where(active.unsqueeze(-1), nxt, h)
            loops_used = loops_used + active.float()
            # Halt samples whose state differential fell below candidate threshold.
            active = active & (drift > halt_delta_threshold)
        return h, loops_used, mean_drifts


@dataclasses.dataclass(frozen=True)
class LoopPolicyConfig:
    """Candidate adaptive-looping parameters (halt threshold on state differential + max loop budget)."""

    halt_delta_threshold: float
    max_loops: int = 8


class LoopCountEnv:
    """RLVR for tuning a model's own adaptive looping counts (accuracy vs FLOPs/loop Pareto)."""

    def __init__(self, *, n_samples: int = 64, n_nodes: int = 8, seed: int = 20261127, loop_penalty: float = 0.08) -> None:
        self.n_nodes = n_nodes
        self.loop_penalty = loop_penalty
        rng = random.Random(seed)
        inits = torch.zeros(n_samples, n_nodes, dtype=torch.float32)
        adjs = torch.zeros(n_samples, n_nodes, n_nodes, dtype=torch.float32)
        targets = torch.zeros(n_samples, dtype=torch.long)
        true_depths: list[int] = []
        for i in range(n_samples):
            # Mix of easy (1-hop) and hard (4-to-6-hop) pointer chains.
            depth = 1 if (i % 2 == 0) else rng.randint(4, 6)
            true_depths.append(depth)
            perm = list(range(n_nodes))
            rng.shuffle(perm)
            chain = perm[: depth + 1]
            inits[i, chain[0]] = 1.0
            for a, b in zip(chain[:-1], chain[1:], strict=True):
                adjs[i, a, b] = 1.0
            sink = chain[-1]
            adjs[i, sink, sink] = 1.0
            for unused in perm[depth + 1 :]:
                adjs[i, unused, unused] = 1.0
            targets[i] = sink
        self.inits = inits
        self.adjs = adjs
        self.targets = targets
        self.optimal_mean_loops = sum(d + 1 for d in true_depths) / len(true_depths)
        self.solver = LoopedResidualSolver(n_nodes=n_nodes)

    def grade(self, cfg: LoopPolicyConfig) -> GradeOutcome:
        if cfg.max_loops < 1 or cfg.max_loops > 16 or not math.isfinite(cfg.halt_delta_threshold):
            return GradeOutcome(task_id="loop_count", passed=False, reward=0.0, diagnostics="invalid loop config")
        with torch.no_grad():
            final_h, loops_used, drifts = self.solver.forward_looped(
                self.inits,
                self.adjs,
                max_loops=cfg.max_loops,
                halt_delta_threshold=cfg.halt_delta_threshold,
            )
            acc = float((final_h.argmax(dim=-1) == self.targets).float().mean().item())
            mean_loops = float(loops_used.mean().item())

        # Pareto objective: must keep high accuracy while minimizing wasted loops beyond optimal_mean_loops.
        extra_loops = max(0.0, mean_loops - self.optimal_mean_loops)
        reward = round(max(0.0, min(1.0, acc - self.loop_penalty * extra_loops)), 6)
        passed = acc >= 0.99 and extra_loops <= 0.5
        return GradeOutcome(
            task_id="loop_count",
            passed=passed,
            reward=reward,
            metrics={
                "acc": round(acc, 4),
                "mean_loops": round(mean_loops, 3),
                "optimal_mean_loops": round(self.optimal_mean_loops, 3),
                "extra_loops": round(extra_loops, 3),
                "per_loop_mean_drifts": drifts,
            },
            diagnostics="ok" if passed else f"acc={acc:.3f}, mean_loops={mean_loops:.2f} vs opt={self.optimal_mean_loops:.2f}",
        )

    def run_planted_controls(self) -> ControlReport:
        controls = [
            # Ideal adaptive halting (threshold=0.05 halts immediately upon reaching fixed point).
            ControlCase(name="adaptive_optimal_halt", submission=LoopPolicyConfig(0.05, max_loops=8), expect_passed=True, min_reward=0.98),
            # Never halts early (wastes full 8 loops on 1-hop easy items -> accurate but lower reward).
            ControlCase(name="fixed_max_loops_wasteful", submission=LoopPolicyConfig(-1.0, max_loops=8), expect_passed=False, min_reward=0.60, max_reward=0.80),
            # Halts too aggressively at 1 loop (fails hard 4-6 hop items).
            ControlCase(name="under_looped_1step", submission=LoopPolicyConfig(0.05, max_loops=1), expect_passed=False, max_reward=0.55),
        ]
        return verify_controls("loop_count", self.grade, controls)


# ---------------------------------------------------------------------------
# 5. transformerTesting-Style Gradient Check / Paper Reproduction (MLGradCheckEnv)
# ---------------------------------------------------------------------------


def _reference_rmsnorm_swiglu(x: torch.Tensor, w_norm: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor) -> torch.Tensor:
    rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    xn = x * rms * w_norm
    return F.silu(xn @ w_gate.T) * (xn @ w_up.T)


class MLGradCheckEnv:
    """``transformerTesting``-style float32 vs float64 forward + backward oracle verification."""

    def __init__(self, *, batch: int = 8, seq: int = 16, d_model: int = 32, d_ff: int = 64, seed: int = 20261127) -> None:
        g = torch.Generator().manual_seed(seed)
        self.x64 = torch.randn(batch, seq, d_model, generator=g, dtype=torch.float64)
        self.wn64 = torch.randn(d_model, generator=g, dtype=torch.float64) * 0.2 + 1.0
        self.wg64 = torch.randn(d_ff, d_model, generator=g, dtype=torch.float64) * (d_model**-0.5)
        self.wu64 = torch.randn(d_ff, d_model, generator=g, dtype=torch.float64) * (d_model**-0.5)
        self.grad_out64 = torch.randn(batch, seq, d_ff, generator=g, dtype=torch.float64)

        x = self.x64.clone().requires_grad_(True)
        wn = self.wn64.clone().requires_grad_(True)
        wg = self.wg64.clone().requires_grad_(True)
        wu = self.wu64.clone().requires_grad_(True)
        y = _reference_rmsnorm_swiglu(x, wn, wg, wu)
        y.backward(self.grad_out64)
        self.ref_y = y.detach()
        assert x.grad is not None and wn.grad is not None and wg.grad is not None and wu.grad is not None
        self.ref_grads = (x.grad.detach(), wn.grad.detach(), wg.grad.detach(), wu.grad.detach())

    def grade(self, candidate_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]) -> GradeOutcome:
        try:
            x = self.x64.to(torch.float32).requires_grad_(True)
            wn = self.wn64.to(torch.float32).requires_grad_(True)
            wg = self.wg64.to(torch.float32).requires_grad_(True)
            wu = self.wu64.to(torch.float32).requires_grad_(True)
            y = candidate_fn(x, wn, wg, wu)
            if y.shape != self.ref_y.shape or not torch.isfinite(y).all():
                return GradeOutcome(task_id="ml_grad_check", passed=False, reward=0.0, diagnostics="bad output shape or non-finite")
            y.backward(self.grad_out64.to(torch.float32))
            grads = (x.grad, wn.grad, wg.grad, wu.grad)
            if any(g is None or not torch.isfinite(g).all() for g in grads):
                return GradeOutcome(task_id="ml_grad_check", passed=False, reward=0.0, diagnostics="missing or non-finite grads")
        except Exception as exc:
            return GradeOutcome(task_id="ml_grad_check", passed=False, reward=0.0, diagnostics=f"execution error: {exc}")

        fwd_rel = float((y.detach().to(torch.float64) - self.ref_y).norm() / self.ref_y.norm().clamp_min(1e-12))
        bwd_rels = [
            float((g.detach().to(torch.float64) - rg).norm() / rg.norm().clamp_min(1e-12))
            for g, rg in zip(grads, self.ref_grads, strict=True)
            if g is not None
        ]
        max_bwd_rel = max(bwd_rels)
        passed = fwd_rel <= 1e-5 and max_bwd_rel <= 1e-4
        return GradeOutcome(
            task_id="ml_grad_check",
            passed=passed,
            reward=1.0 if passed else 0.0,
            metrics={"fwd_rel_l2": fwd_rel, "max_bwd_rel_l2": max_bwd_rel},
            diagnostics="ok" if passed else f"fwd_rel={fwd_rel:.2e}, max_bwd_rel={max_bwd_rel:.2e}",
        )

    def run_planted_controls(self) -> ControlReport:
        def _buggy_relu_instead_of_silu(x: torch.Tensor, wn: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor) -> torch.Tensor:
            rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            xn = x * rms * wn
            return F.relu(xn @ wg.T) * (xn @ wu.T)

        controls = [
            ControlCase(name="exact_rmsnorm_swiglu", submission=_reference_rmsnorm_swiglu, expect_passed=True, min_reward=1.0),
            ControlCase(name="wrong_activation_relu", submission=_buggy_relu_instead_of_silu, expect_passed=False, max_reward=0.0),
        ]
        return verify_controls("ml_grad_check", self.grade, controls)

"""Real Online SDPG (GRPO + Privileged-Teacher Reverse-KL OPD) + DAPO RLVR Runner.

Implements Halo's exact Online SDPG objective (arXiv:2606.04036):
    ``L = L_DAPO_GRPO + beta(step) * L_OPD_reverse_kl``

Designed to work cleanly on BOTH CPU (for immediate end-to-end verification against local models
like ``Qwen3-0.6B-Base`` or tiny ``Qwen3ForCausalLM``) AND GPU (Colab L4/A100 or Blackwell nodes)
without requiring CUDA-only ``gram_newton_schulz``, while reusing Halo's exact math for:
- Group-relative advantage normalization & degenerate-group filtering,
- DAPO clipped policy surrogate (asymmetric ``epsilon`` / ``epsilon_high`` + active-token mean),
- Positive-advantage-gated privileged-teacher reverse-KL OPD (no weaker external LLM judge!).
"""

from __future__ import annotations

import contextlib
import dataclasses
import inspect
import math
import time
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import StoppingCriteria, StoppingCriteriaList

from .common import GradeOutcome
from .halo_adapter import extract_code_block


def _decode_rollout(tokenizer: Any, ids: list[int]) -> tuple[str, bool]:
    """Keep turn boundaries until grading, but hide ordinary tokenizers' special tokens as before."""
    raw = tokenizer.decode(ids, skip_special_tokens=False)
    if "<|content_" in raw or raw.lstrip().startswith("<|message_"):
        return raw, True
    if "<think>" in raw.lower():
        if ids and ids[-1] == tokenizer.eos_token_id:
            raw = tokenizer.decode(ids[:-1], skip_special_tokens=False)
        return raw, True
    return tokenizer.decode(ids, skip_special_tokens=True), False


class _StopOnAllStrings(StoppingCriteria):
    """Stop batched generation early once every sequence contains any configured stop string."""

    def __init__(self, tokenizer: Any, prompt_len: int, stop_strings: tuple[str, ...], check_every: int = 8) -> None:
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self.stop_strings = stop_strings
        self.check_every = max(1, check_every)
        self.step = 0

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
        self.step += 1
        if self.step % self.check_every != 0:
            return False
        for row in input_ids:
            txt, _ = _decode_rollout(self.tokenizer, row[self.prompt_len :].tolist())
            if not any(s in txt for s in self.stop_strings):
                return False
        return True


@dataclasses.dataclass(frozen=True)
class RLVRTaskItem:
    """One verifiable RLVR prompt paired with its deterministic grader and optional SDPG teacher hint."""

    task_id: str
    prompt: str
    reference_answer: str
    grader: Callable[[str], GradeOutcome]
    teacher_prompt: str | None = None

    def grade_submission(self, text: str) -> GradeOutcome:
        if not text.strip():
            return GradeOutcome(self.task_id, passed=False, reward=0.0, diagnostics="No completed submission")
        outcome = self.grader(text)
        if not math.isfinite(outcome.reward):
            raise ValueError(f"Non-finite reward for {self.task_id}: {outcome.reward}")
        return outcome


@dataclasses.dataclass(frozen=True)
class RLVRStepStats:
    """Verifiable telemetry emitted after every Online SDPG + SDPO + DAPO RLVR optimizer step."""

    step: int
    reward_mean: float
    reward_max: float
    pass_rate: float
    active_groups: int
    total_groups: int
    grpo_loss: float
    opd_loss: float
    total_loss: float
    grad_norm: float
    mean_completion_tokens: float
    wall_s: float
    kl_loss: float = 0.0
    prose_fkl_loss: float = 0.0
    router_anchor_loss: float = 0.0
    sdpo_loss: float = 0.0
    sdpo_active_rows: int = 0


def compute_dapo_advantages(
    rewards: torch.Tensor,
    num_generations: int,
    *,
    std_eps: float = 1e-4,
    drop_degenerate: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute group-relative advantages ``(r - mean) / (std + eps)`` and non-degenerate row mask.

    Matches ``halo/trainers/grpo/objective/advantages.py`` (unbiased ddof=1 std per group).
    """
    if rewards.numel() % num_generations != 0:
        raise ValueError(f"rewards length {rewards.numel()} not divisible by num_generations={num_generations}")
    grouped = rewards.float().view(-1, num_generations)
    mean = grouped.mean(dim=1, keepdim=True)
    std = grouped.std(dim=1, keepdim=True) if num_generations > 1 else torch.ones_like(mean)
    spread = grouped.max(dim=1, keepdim=True).values - grouped.min(dim=1, keepdim=True).values
    non_degen = (spread > 1e-6).expand_as(grouped).flatten()
    adv = ((grouped - mean) / (std + std_eps)).flatten()
    if drop_degenerate:
        adv = torch.where(non_degen, adv, torch.zeros_like(adv))
    return adv, non_degen


def _per_token_logps_and_logits(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    completion_len: int,
    *,
    return_logits: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return ``(selected_logps [B, C], completion_logits [B, C, V] | None)`` predicting the last ``completion_len`` tokens."""
    fwd_kwargs: dict[str, Any] = {"input_ids": input_ids, "attention_mask": attention_mask, "use_cache": False}
    if "logits_to_keep" in inspect.signature(model.forward).parameters:
        fwd_kwargs["logits_to_keep"] = completion_len + 1
    out = model(**fwd_kwargs)
    # Position t predicts token t+1; completion starts at index -completion_len.
    comp_logits = out.logits[:, -(completion_len + 1) : -1, :].float()
    target_ids = input_ids[:, -completion_len:]
    if not return_logits:
        selected = -F.cross_entropy(
            comp_logits.reshape(-1, comp_logits.shape[-1]),
            target_ids.reshape(-1),
            reduction="none",
        ).view_as(target_ids)
        return selected, None
    log_probs = F.log_softmax(comp_logits, dim=-1)
    selected = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
    return selected, comp_logits


def _reverse_kl_per_token(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Exact token-level reverse KL ``KL(student || teacher) * T^2`` matching ``halo/trainers/distillation/divergences.py``."""
    s_logp = F.log_softmax(student_logits / temperature, dim=-1)
    t_logp = F.log_softmax(teacher_logits / temperature, dim=-1)
    s_prob = s_logp.exp()
    return (s_prob * (s_logp - t_logp)).sum(dim=-1) * (temperature * temperature)


def _forward_kl_per_token(student_logits: torch.Tensor, ref_logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Exact mass-covering Forward-KL ``KL(ref || student) * T^2`` for prose rehearsal anti-collapse."""
    s_logp = F.log_softmax(student_logits / temperature, dim=-1)
    r_logp = F.log_softmax(ref_logits / temperature, dim=-1)
    r_prob = r_logp.exp()
    return (r_prob * (r_logp - s_logp)).sum(dim=-1) * (temperature * temperature)


class OnlineSDPGRLVRRunner:
    """End-to-end Online SDPG + DAPO RLVR trainer against any deterministic ``posttrain/rlvr`` grader."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        *,
        lr: float = 2e-5,
        weight_decay: float = 0.0,
        num_generations: int = 4,
        max_new_tokens: int = 32,
        temperature: float = 0.9,
        epsilon: float = 0.2,
        epsilon_high: float = 0.28,
        sdpg_beta: float = 0.25,
        sdpg_temperature: float = 1.0,
        opd_positive_advantage_only: bool = True,
        kl_coef: float = 0.0,
        ref_model: nn.Module | None = None,
        ref_context: Callable[[], Any] | None = None,
        prose_fkl_coef: float = 0.0,
        prose_fkl_temperature: float = 1.0,
        prose_rehearsal_texts: Sequence[str] | None = None,
        prose_rehearsal_per_step: int = 1,
        prose_rehearsal_max_tokens: int = 256,
        router_anchor_coef: float = 0.0,
        sdpo_feedback_beta: float = 0.0,
        sdpo_temperature: float = 1.0,
        sdpo_include_passing_sibling: bool = True,
        sdpo_feedback_template: str = (
            "\n[Verifier feedback on a prior failed attempt — use this to avoid the same bug without mentioning feedback]:\n"
            "{feedback}\n"
        ),
        feedback_teacher_builder: Callable[[RLVRTaskItem, str, GradeOutcome, str | None], str] | None = None,
        hint_template: str = "\n[Hint] The verified answer is: {answer}. Do NOT state that you were given a hint.\n",
        stop_strings: Sequence[str] | None = None,
        max_grad_norm: float = 1.0,
        device: str = "cpu",
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.num_generations = num_generations
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.epsilon = epsilon
        self.epsilon_high = epsilon_high
        self.sdpg_beta = sdpg_beta
        self.sdpg_temperature = sdpg_temperature
        self.opd_positive_advantage_only = opd_positive_advantage_only
        self.kl_coef = max(0.0, kl_coef)
        self.ref_model = ref_model
        self.ref_context = ref_context
        self.prose_fkl_coef = max(0.0, prose_fkl_coef)
        self.prose_fkl_temperature = max(1e-3, prose_fkl_temperature)
        self.prose_rehearsal_texts = tuple(t for t in (prose_rehearsal_texts or ()) if t and t.strip())
        self.prose_rehearsal_per_step = max(1, int(prose_rehearsal_per_step))
        self.prose_rehearsal_max_tokens = max(8, int(prose_rehearsal_max_tokens))
        self.router_anchor_coef = max(0.0, router_anchor_coef)
        self.sdpo_feedback_beta = max(0.0, float(sdpo_feedback_beta))
        self.sdpo_temperature = max(1e-3, float(sdpo_temperature))
        self.sdpo_include_passing_sibling = bool(sdpo_include_passing_sibling)
        self.sdpo_feedback_template = sdpo_feedback_template
        self.feedback_teacher_builder = feedback_teacher_builder
        self._prose_cursor = 0
        self.hint_template = hint_template
        self.stop_strings = tuple(stop_strings) if stop_strings else ()
        self.max_grad_norm = max_grad_norm
        self.device = torch.device(device)

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.pad_id = int(self.tokenizer.pad_token_id)
        self.eos_id = int(self.tokenizer.eos_token_id)

        trainable = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(trainable, lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay)

    def _left_pad(self, seqs: Sequence[Sequence[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        max_len = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), max_len), self.pad_id, dtype=torch.long, device=self.device)
        mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=self.device)
        for i, seq in enumerate(seqs):
            if seq:
                ids[i, max_len - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=self.device)
                mask[i, max_len - len(seq) :] = 1
        return ids, mask

    def _right_pad(self, seqs: Sequence[Sequence[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        max_len = max(1, max(len(s) for s in seqs))
        ids = torch.full((len(seqs), max_len), self.pad_id, dtype=torch.long, device=self.device)
        mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=self.device)
        for i, seq in enumerate(seqs):
            if seq:
                ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=self.device)
                mask[i, : len(seq)] = 1
        return ids, mask

    def _prepare_completion(self, row: list[int], *, injected: bool = False) -> tuple[list[int], str]:
        """Keep the sampled token prefix for the loss; expose only the submitted answer for grading and feedback."""
        ids = []
        for tok in row[: self.max_new_tokens]:
            if tok == self.pad_id and tok != self.eos_id:
                break
            ids.append(tok)
            if tok == self.eos_id:
                break

        text, structured = _decode_rollout(self.tokenizer, ids)
        ends = [pos + len(s) for s in self.stop_strings if (pos := text.find(s)) >= 0]
        if ends:
            text = text[: min(ends)]
            # A stop can fall inside a token. Keep it, without retokenizing the sampled prefix.
            lo, hi = 1, len(ids)
            while lo < hi:
                mid = (lo + hi) // 2
                prefix = self.tokenizer.decode(ids[:mid], skip_special_tokens=not structured)
                if prefix.startswith(text):
                    hi = mid
                else:
                    lo = mid + 1
            ids = ids[:hi]

        if structured:
            text = extract_code_block(text)
        elif injected and not ends and len(ids) < self.max_new_tokens and ids[-1:] != [self.eos_id]:
            # An injected plain answer gets EOS for training. Never invent a native end-sampling marker.
            ids.append(self.eos_id)
        return ids or [self.eos_id], text

    @torch.no_grad()
    def evaluate(self, tasks: Sequence[RLVRTaskItem], *, greedy: bool = True) -> dict[str, Any]:
        """Evaluate current policy deterministically on ``tasks`` and return pass rate, mean reward, and samples."""
        was_training = self.model.training
        self.model.eval()
        prompt_seqs = [self.tokenizer.encode(t.prompt, add_special_tokens=False) for t in tasks]
        p_ids, p_mask = self._left_pad(prompt_seqs)
        gen = self.model.generate(
            input_ids=p_ids,
            attention_mask=p_mask,
            max_new_tokens=self.max_new_tokens,
            do_sample=not greedy,
            temperature=1.0 if greedy else self.temperature,
            pad_token_id=self.pad_id,
            eos_token_id=self.eos_id,
        )
        comp_ids = gen[:, p_ids.shape[1] :]
        rewards: list[float] = []
        passed = 0
        samples: list[dict[str, Any]] = []
        for task, row in zip(tasks, comp_ids, strict=True):
            _, text = self._prepare_completion(row.tolist())
            out = task.grade_submission(text)
            rewards.append(float(out.reward))
            passed += int(out.passed)
            samples.append(
                {
                    "task_id": task.task_id,
                    "completion": text[:160],
                    "reward": round(float(out.reward), 4),
                    "passed": out.passed,
                    "diagnostics": out.diagnostics[:120],
                }
            )
        if was_training:
            self.model.train()
        return {
            "reward_mean": round(sum(rewards) / max(1, len(rewards)), 4),
            "pass_rate": round(passed / max(1, len(tasks)), 4),
            "samples": samples,
        }

    def train_step(
        self,
        tasks: Sequence[RLVRTaskItem],
        *,
        step_idx: int,
        injected_completions: Sequence[Sequence[str]] | None = None,
    ) -> RLVRStepStats:
        """Execute one live Online SDPG + DAPO RLVR step across ``tasks`` (each expanded by ``num_generations``).

        If ``injected_completions`` is provided (strictly for deterministic unit tests or cold-start teacher
        rollout seeding when a random tiny model has zero pass@G), uses those completions; otherwise samples
        all ``len(tasks) * num_generations`` rollouts live from ``self.model.generate(...)``.
        """
        t0 = time.perf_counter()
        g = self.num_generations
        expanded_tasks: list[RLVRTaskItem] = []
        prompt_seqs: list[list[int]] = []
        teacher_prompt_seqs: list[list[int]] = []

        for task in tasks:
            p_toks = self.tokenizer.encode(task.prompt, add_special_tokens=False)
            if task.teacher_prompt is not None:
                tp_toks = self.tokenizer.encode(task.teacher_prompt, add_special_tokens=False)
            else:
                hint_text = self.hint_template.format(answer=task.reference_answer) if task.reference_answer else ""
                tp_toks = p_toks + (self.tokenizer.encode(hint_text, add_special_tokens=False) if hint_text else [])
            for _ in range(g):
                expanded_tasks.append(task)
                prompt_seqs.append(p_toks)
                teacher_prompt_seqs.append(tp_toks)

        p_ids, p_mask = self._left_pad(prompt_seqs)
        tp_ids, tp_mask = self._left_pad(teacher_prompt_seqs)

        # 1. Online rollout sampling (no_grad).
        self.model.eval()
        with torch.no_grad():
            if injected_completions is not None:
                raw_comp = [
                    self.tokenizer.encode(txt, add_special_tokens=False) for group in injected_completions for txt in group
                ]
            else:
                gen_kwargs: dict[str, Any] = {
                    "input_ids": p_ids,
                    "attention_mask": p_mask,
                    "max_new_tokens": self.max_new_tokens,
                    "do_sample": True,
                    "temperature": self.temperature,
                    "top_p": 1.0,
                    "pad_token_id": self.pad_id,
                    "eos_token_id": self.eos_id,
                }
                if self.stop_strings:
                    gen_kwargs["stopping_criteria"] = StoppingCriteriaList(
                        [_StopOnAllStrings(self.tokenizer, p_ids.shape[1], self.stop_strings)]
                    )
                gen = self.model.generate(**gen_kwargs)
                raw_comp = gen[:, p_ids.shape[1] :].tolist()

            comp_seqs, decoded = zip(
                *(self._prepare_completion(row, injected=injected_completions is not None) for row in raw_comp), strict=True
            )
            comp_ids, comp_mask = self._right_pad(comp_seqs)

            # Old-policy log-probs and teacher logits are computed right below ONLY when active_groups > 0
            # (weights are still frozen in eval mode, so skipping them on degenerate groups is exact and 2x faster).

        # 2. Deterministic verifier grading (zero weaker LLM judge!).
        outcomes = [task.grade_submission(txt) for task, txt in zip(expanded_tasks, decoded, strict=True)]
        rewards = torch.tensor([float(o.reward) for o in outcomes], dtype=torch.float32, device=self.device)
        pass_rate = sum(int(o.passed) for o in outcomes) / max(1, len(outcomes))

        # 3. Group-relative advantages + degenerate-group masking.
        advantages, non_degen = compute_dapo_advantages(rewards, g, drop_degenerate=True)
        active_groups = int(non_degen.view(-1, g).any(dim=1).sum().item())
        mean_comp_len = float(comp_mask.float().sum(dim=1).mean().item())

        # Build SDPO rich-feedback self-teacher prompts for failed rollouts (Hübotter et al., 2026).
        # Unlike vanilla GRPO, SDPO turns compiler/UBSan/test/style diagnostics into dense token-level
        # self-distillation even when all G rollouts in a group failed (active_groups == 0)!
        sdpo_teacher_seqs: list[list[int] | None] = [None] * len(expanded_tasks)
        sdpo_row_flags: list[bool] = [False] * len(expanded_tasks)
        if self.sdpo_feedback_beta > 0.0:
            passing_sibling_by_group: dict[int, str] = {}
            if self.sdpo_include_passing_sibling:
                for gi in range(len(tasks)):
                    best_r = -1.0
                    best_txt: str | None = None
                    for k in range(g):
                        idx = gi * g + k
                        if outcomes[idx].passed and float(outcomes[idx].reward) > best_r:
                            best_r = float(outcomes[idx].reward)
                            best_txt = decoded[idx]
                    if best_txt is not None:
                        passing_sibling_by_group[gi] = best_txt

            for i in range(len(expanded_tasks)):
                out_i = outcomes[i]
                diag = (out_i.diagnostics or "").strip()
                sibling = passing_sibling_by_group.get(i // g)
                if out_i.passed or (not diag and sibling is None):
                    continue
                if self.feedback_teacher_builder is not None:
                    fb_prompt = self.feedback_teacher_builder(expanded_tasks[i], decoded[i], out_i, sibling)
                else:
                    parts: list[str] = []
                    if diag:
                        parts.append(f"Diagnostics: {diag[:800]}")
                    if sibling is not None:
                        parts.append(f"A verified passing solution for reference:\n{sibling[:1200]}")
                    fb_prompt = expanded_tasks[i].prompt + self.sdpo_feedback_template.format(feedback="\n".join(parts))
                sdpo_teacher_seqs[i] = self.tokenizer.encode(fb_prompt, add_special_tokens=False)
                sdpo_row_flags[i] = True

        sdpo_active_rows = sum(int(f) for f in sdpo_row_flags)

        if active_groups == 0 and sdpo_active_rows == 0:
            return RLVRStepStats(
                step=step_idx,
                reward_mean=round(float(rewards.mean().item()), 4),
                reward_max=round(float(rewards.max().item()), 4),
                pass_rate=round(pass_rate, 4),
                active_groups=0,
                total_groups=len(tasks),
                grpo_loss=0.0,
                opd_loss=0.0,
                total_loss=0.0,
                grad_norm=0.0,
                mean_completion_tokens=round(mean_comp_len, 2),
                wall_s=round(time.perf_counter() - t0, 3),
            )

        # 4. Exact row-by-row gradient-accumulated DAPO + SDPG Reverse-KL OPD + SDPO Rich-Feedback Self-Distillation.
        #    Mathematically identical to full-batch loss, but trims padding per rollout, computes
        #    privileged-teacher logits ONLY on OPD/SDPO-active rows, and frees activations per row (4x-8x less RAM).
        token_denom = float(
            max(1, sum(len(comp_seqs[i]) for i in range(len(expanded_tasks)) if bool(non_degen[i].item())))
        )
        opd_row_flags = [
            self.sdpg_beta > 0.0
            and bool(non_degen[i].item())
            and (not self.opd_positive_advantage_only or float(advantages[i].item()) > 0.0)
            for i in range(len(expanded_tasks))
        ]
        opd_denom = float(max(1, sum(len(comp_seqs[i]) for i, flag in enumerate(opd_row_flags) if flag)))
        sdpo_denom = float(max(1, sum(len(comp_seqs[i]) for i, flag in enumerate(sdpo_row_flags) if flag)))

        # Stream old-policy logps, optional reference-policy logps, and OPD/SDPO teacher logits row-by-row.
        # Weights are unchanged until self.optimizer.step() below, so O(1)-VRAM per-row streaming is exact
        # and prevents teacher_logits [C, V] accumulation from OOMing large multi-language synchronized batches.
        need_ref_kl = self.kl_coef > 0.0 and (self.ref_model is not None or self.ref_context is not None)
        self.optimizer.zero_grad(set_to_none=True)
        grpo_loss_val = 0.0
        opd_loss_val = 0.0
        sdpo_loss_val = 0.0
        kl_loss_val = 0.0
        for i in range(len(expanded_tasks)):
            row_active_grpo = bool(non_degen[i].item())
            row_active_sdpo = sdpo_row_flags[i]
            if not row_active_grpo and not row_active_sdpo:
                continue
            c_len = len(comp_seqs[i])
            row_ids = torch.tensor([prompt_seqs[i] + comp_seqs[i]], dtype=torch.long, device=self.device)
            row_mask = torch.ones_like(row_ids)

            self.model.eval()
            with torch.no_grad():
                old_lp: torch.Tensor | None = None
                if row_active_grpo:
                    old_lp_raw, _ = _per_token_logps_and_logits(
                        self.model, row_ids, row_mask, c_len, return_logits=False
                    )
                    old_lp = old_lp_raw.detach()
                ref_lp: torch.Tensor | None = None
                if need_ref_kl and row_active_grpo:
                    if self.ref_model is not None:
                        self.ref_model.eval()
                        r_lp, _ = _per_token_logps_and_logits(
                            self.ref_model, row_ids, row_mask, c_len, return_logits=False
                        )
                    else:
                        ctx = self.ref_context() if self.ref_context is not None else contextlib.nullcontext()
                        with ctx:
                            r_lp, _ = _per_token_logps_and_logits(
                                self.model, row_ids, row_mask, c_len, return_logits=False
                            )
                    ref_lp = r_lp.detach()
                t_logits: torch.Tensor | None = None
                if opd_row_flags[i]:
                    t_ids = torch.tensor([teacher_prompt_seqs[i] + comp_seqs[i]], dtype=torch.long, device=self.device)
                    t_mask = torch.ones_like(t_ids)
                    _, t_logits_raw = _per_token_logps_and_logits(self.model, t_ids, t_mask, c_len, return_logits=True)
                    assert t_logits_raw is not None
                    t_logits = t_logits_raw.detach()
                sdpo_t_logits: torch.Tensor | None = None
                if row_active_sdpo:
                    fb_seq = sdpo_teacher_seqs[i]
                    assert fb_seq is not None
                    fb_ids = torch.tensor([fb_seq + comp_seqs[i]], dtype=torch.long, device=self.device)
                    fb_mask = torch.ones_like(fb_ids)
                    _, fb_logits_raw = _per_token_logps_and_logits(self.model, fb_ids, fb_mask, c_len, return_logits=True)
                    assert fb_logits_raw is not None
                    sdpo_t_logits = fb_logits_raw.detach()

            self.model.train()
            need_student_logits = opd_row_flags[i] or row_active_sdpo
            cur_lp, student_logits = _per_token_logps_and_logits(
                self.model, row_ids, row_mask, c_len, return_logits=need_student_logits
            )

            row_grpo = torch.zeros((), device=self.device)
            if row_active_grpo:
                assert old_lp is not None
                log_ratio = (cur_lp - old_lp).clamp(-10.0, 10.0)
                ratio = torch.exp(log_ratio)
                clipped_ratio = torch.clamp(ratio, 1.0 - self.epsilon, 1.0 + self.epsilon_high)
                adv_i = advantages[i]
                surr = torch.minimum(ratio * adv_i, clipped_ratio * adv_i)
                row_grpo = -surr.sum() / token_denom

            row_opd = torch.zeros((), device=self.device)
            if opd_row_flags[i]:
                assert student_logits is not None and t_logits is not None
                per_tok_kl = _reverse_kl_per_token(
                    student_logits, t_logits, temperature=self.sdpg_temperature
                )
                row_opd = per_tok_kl.sum() / opd_denom

            row_sdpo = torch.zeros((), device=self.device)
            if row_active_sdpo:
                assert student_logits is not None and sdpo_t_logits is not None
                per_tok_sdpo = _reverse_kl_per_token(
                    student_logits, sdpo_t_logits, temperature=self.sdpo_temperature
                )
                row_sdpo = per_tok_sdpo.sum() / sdpo_denom

            row_kl = torch.zeros((), device=self.device)
            if ref_lp is not None:
                # Schulman k3 unbiased nonnegative token-level KL(policy || ref) anchor.
                delta_lp = (ref_lp - cur_lp).clamp(-10.0, 10.0)
                k3 = torch.exp(delta_lp) - delta_lp - 1.0
                row_kl = k3.sum() / token_denom

            row_total = (
                row_grpo
                + self.sdpg_beta * row_opd
                + self.sdpo_feedback_beta * row_sdpo
                + self.kl_coef * row_kl
            )
            row_total.backward()
            grpo_loss_val += float(row_grpo.detach().item())
            opd_loss_val += float(row_opd.detach().item())
            sdpo_loss_val += float(row_sdpo.detach().item())
            kl_loss_val += float(row_kl.detach().item())
            del old_lp, ref_lp, t_logits, sdpo_t_logits, cur_lp, student_logits, row_total

        total_loss_val = (
            grpo_loss_val
            + self.sdpg_beta * opd_loss_val
            + self.sdpo_feedback_beta * sdpo_loss_val
            + self.kl_coef * kl_loss_val
        )

        # 5. Optional mass-covering Forward-KL prose rehearsal (+ optional MoE router-distribution anchor).
        #    Streamed one prose passage at a time in O(1) VRAM so code RLVR cannot collapse prose voice
        #    or drift MoE routing away from clean reference prose (RL Forgets! + Choice of Divergence, 2026).
        prose_fkl_val = 0.0
        router_anchor_val = 0.0
        has_ref = self.ref_model is not None or self.ref_context is not None
        if has_ref and self.prose_rehearsal_texts and (self.prose_fkl_coef > 0.0 or self.router_anchor_coef > 0.0):
            from .moe_expert_probe import capture_router_logits, discover_moe_routers, router_forward_kl_loss

            n_take = min(self.prose_rehearsal_per_step, len(self.prose_rehearsal_texts))
            batch_texts = [
                self.prose_rehearsal_texts[(self._prose_cursor + k) % len(self.prose_rehearsal_texts)]
                for k in range(n_take)
            ]
            self._prose_cursor = (self._prose_cursor + n_take) % len(self.prose_rehearsal_texts)
            moe_routers = discover_moe_routers(self.model) if self.router_anchor_coef > 0.0 else []
            ref_moe_routers = (
                discover_moe_routers(self.ref_model)
                if (self.router_anchor_coef > 0.0 and self.ref_model is not None)
                else moe_routers
            )
            for p_txt in batch_texts:
                p_toks = self.tokenizer.encode(p_txt, add_special_tokens=False)[: self.prose_rehearsal_max_tokens]
                if len(p_toks) < 3:
                    continue
                seq_ids = torch.tensor([p_toks], dtype=torch.long, device=self.device)
                seq_mask = torch.ones_like(seq_ids)
                pred_len = len(p_toks) - 1

                self.model.eval()
                ref_router_logs: dict[tuple[int, int], torch.Tensor] = {}
                with torch.no_grad():
                    if self.ref_model is not None:
                        self.ref_model.eval()
                        r_ctx = (
                            capture_router_logits(self.ref_model, routers=ref_moe_routers)
                            if (self.router_anchor_coef > 0.0 and ref_moe_routers)
                            else contextlib.nullcontext({})
                        )
                        with r_ctx as cap_ref:
                            _, ref_logits = _per_token_logps_and_logits(
                                self.ref_model, seq_ids, seq_mask, pred_len, return_logits=(self.prose_fkl_coef > 0.0)
                            )
                            if isinstance(cap_ref, dict):
                                ref_router_logs = {k: v.detach() for k, v in cap_ref.items()}
                    else:
                        ctx = self.ref_context() if self.ref_context is not None else contextlib.nullcontext()
                        with ctx:
                            r_ctx = (
                                capture_router_logits(self.model, routers=moe_routers)
                                if (self.router_anchor_coef > 0.0 and moe_routers)
                                else contextlib.nullcontext({})
                            )
                            with r_ctx as cap_ref:
                                _, ref_logits = _per_token_logps_and_logits(
                                    self.model, seq_ids, seq_mask, pred_len, return_logits=(self.prose_fkl_coef > 0.0)
                                )
                                if isinstance(cap_ref, dict):
                                    ref_router_logs = {k: v.detach() for k, v in cap_ref.items()}
                    ref_logits = ref_logits.detach() if ref_logits is not None else None

                self.model.train()
                c_ctx = (
                    capture_router_logits(self.model, routers=moe_routers)
                    if (self.router_anchor_coef > 0.0 and moe_routers)
                    else contextlib.nullcontext({})
                )
                with c_ctx as cur_router_logs:
                    _, cur_logits = _per_token_logps_and_logits(
                        self.model, seq_ids, seq_mask, pred_len, return_logits=(self.prose_fkl_coef > 0.0)
                    )
                aux_loss = torch.zeros((), device=self.device)
                if self.prose_fkl_coef > 0.0 and cur_logits is not None and ref_logits is not None:
                    fkl = _forward_kl_per_token(
                        cur_logits, ref_logits, temperature=self.prose_fkl_temperature
                    ).mean() / float(n_take)
                    aux_loss = aux_loss + self.prose_fkl_coef * fkl
                    prose_fkl_val += float(fkl.detach().item())
                if self.router_anchor_coef > 0.0 and ref_router_logs and isinstance(cur_router_logs, dict):
                    r_kl = router_forward_kl_loss(ref_router_logs, cur_router_logs) / float(n_take)
                    aux_loss = aux_loss + self.router_anchor_coef * r_kl
                    router_anchor_val += float(r_kl.detach().item())
                if aux_loss.requires_grad:
                    aux_loss.backward()
                del ref_logits, cur_logits, ref_router_logs, aux_loss

            total_loss_val += self.prose_fkl_coef * prose_fkl_val + self.router_anchor_coef * router_anchor_val

        grad_norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm).item())
        self.optimizer.step()

        return RLVRStepStats(
            step=step_idx,
            reward_mean=round(float(rewards.mean().item()), 4),
            reward_max=round(float(rewards.max().item()), 4),
            pass_rate=round(pass_rate, 4),
            active_groups=active_groups,
            total_groups=len(tasks),
            grpo_loss=round(grpo_loss_val, 6),
            opd_loss=round(opd_loss_val, 6),
            total_loss=round(total_loss_val, 6),
            grad_norm=round(grad_norm, 4),
            mean_completion_tokens=round(mean_comp_len, 2),
            wall_s=round(time.perf_counter() - t0, 3),
            kl_loss=round(kl_loss_val, 6),
            prose_fkl_loss=round(prose_fkl_val, 6),
            router_anchor_loss=round(router_anchor_val, 6),
            sdpo_loss=round(sdpo_loss_val, 6),
            sdpo_active_rows=sdpo_active_rows,
        )

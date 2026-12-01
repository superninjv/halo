#!/usr/bin/env python3
"""Live Online SDPG (GRPO + Privileged-Teacher Reverse-KL OPD) + DAPO RLVR smoke launcher.

Runs real online generation -> deterministic ``posttrain/rlvr`` verification -> DAPO advantage
normalization -> privileged-teacher reverse-KL OPD -> optimizer step on either:
  - A local pretrained model on CPU/GPU (e.g., ``/mnt/nvme-corpus/models/Qwen3-0.6B-Base`` with LoRA), or
  - Any HuggingFace causal LM on Colab L4/A100/Blackwell (``--device cuda --bf16``).

Zero weaker LLM reward models; zero writes to local GPU when ``CUDA_VISIBLE_DEVICES=""``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import re
import sys

import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from posttrain.rlvr.common import GradeOutcome
from posttrain.rlvr.rlvr_sdpg_runner import OnlineSDPGRLVRRunner, RLVRTaskItem
from posttrain.rlvr.slci_public import PublicNumericForwardEnv, generate_public_numeric_item

_INT_RE = re.compile(r"-?\d+")
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")


def _make_boxed_grader(task_id: str, expected: str):
    """Strict exact \\boxed{} grader (zero partial-credit reward hacking on echoed operands)."""

    def _grade(completion: str) -> GradeOutcome:
        boxed = _BOXED_RE.findall(completion)
        if boxed and boxed[-1].strip() == expected:
            return GradeOutcome(task_id=task_id, passed=True, reward=1.0, diagnostics="exact boxed match")
        return GradeOutcome(task_id=task_id, passed=False, reward=0.0, diagnostics=f"expected \\boxed{{{expected}}}")

    return _grade


def _make_numeric_forward_grader(item):
    env = PublicNumericForwardEnv()

    def _grade(completion: str) -> GradeOutcome:
        m = re.search(r"\[[^\]]+\]", completion)
        if not m:
            return GradeOutcome(task_id=item.item_id, passed=False, reward=0.0, diagnostics="no json list")
        try:
            vals = [float(x) for x in json.loads(m.group(0))]
        except Exception as exc:
            return GradeOutcome(task_id=item.item_id, passed=False, reward=0.0, diagnostics=f"parse err: {exc}")
        return env.grade(item, vals, tool_calls_used=0)

    return _grade


def build_smoke_rlvr_tasks() -> tuple[list[RLVRTaskItem], list[RLVRTaskItem]]:
    """Return disjoint ``(train_tasks, heldout_eval_tasks)`` so we measure true generalization, not memorization."""
    train_specs = [
        ("train_1", "Compute 17 * 6. Put only the final answer in \\boxed{}. Answer:", "102"),
        ("train_2", "Compute 29 + 45. Put only the final answer in \\boxed{}. Answer:", "74"),
        ("train_3", "Compute 144 / 12. Put only the final answer in \\boxed{}. Answer:", "12"),
        ("train_4", "Compute 13 * 13. Put only the final answer in \\boxed{}. Answer:", "169"),
    ]
    heldout_specs = [
        ("heldout_1", "Compute 19 * 7. Put only the final answer in \\boxed{}. Answer:", "133"),
        ("heldout_2", "Compute 38 + 57. Put only the final answer in \\boxed{}. Answer:", "95"),
        ("heldout_3", "Compute 156 / 12. Put only the final answer in \\boxed{}. Answer:", "13"),
        ("heldout_4", "Compute 14 * 14. Put only the final answer in \\boxed{}. Answer:", "196"),
    ]
    train_tasks = [RLVRTaskItem(tid, p, ans, _make_boxed_grader(tid, ans)) for tid, p, ans in train_specs]
    heldout_tasks = [RLVRTaskItem(tid, p, ans, _make_boxed_grader(tid, ans)) for tid, p, ans in heldout_specs]

    # Append deterministic PublicNumericForwardEnv verifier task when --max-tasks > 4.
    num_item = generate_public_numeric_item("causal_sdpa", seed=20261127)
    ref_json = json.dumps([round(x, 4) for x in num_item.expected_vector])
    train_tasks.append(
        RLVRTaskItem(
            num_item.item_id,
            num_item.prompt + "\nOutput ONLY the JSON float array:",
            ref_json,
            _make_numeric_forward_grader(num_item),
        )
    )
    return train_tasks, heldout_tasks


def main() -> int:
    ap = argparse.ArgumentParser(description="Run live Online SDPG + DAPO RLVR smoke on a real causal LM")
    ap.add_argument("--model", default="/mnt/nvme-corpus/models/Qwen3-0.6B-Base", help="HF model path or repo ID")
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--use-lora", action="store_true", default=True)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--num-generations", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--sdpg-beta", type=float, default=0.25)
    ap.add_argument("--max-tasks", type=int, default=4)
    args = ap.parse_args()

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if args.bf16 else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, trust_remote_code=True)
    if args.use_lora:
        lora_cfg = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
        model = get_peft_model(model, lora_cfg)
    model.to(args.device)

    train_all, heldout_tasks = build_smoke_rlvr_tasks()
    tasks = train_all[: args.max_tasks]
    runner = OnlineSDPGRLVRRunner(
        model,
        tok,
        lr=args.lr,
        num_generations=args.num_generations,
        max_new_tokens=args.max_new_tokens,
        sdpg_beta=args.sdpg_beta,
        device=args.device,
    )

    train_before = runner.evaluate(tasks, greedy=True)
    heldout_before = runner.evaluate(heldout_tasks, greedy=True)
    history = []
    for step in range(1, args.steps + 1):
        st = runner.train_step(tasks, step_idx=step)
        history.append(dataclasses.asdict(st))
    train_after = runner.evaluate(tasks, greedy=True)
    heldout_after = runner.evaluate(heldout_tasks, greedy=True)

    print(
        json.dumps(
            {
                "model": args.model,
                "device": args.device,
                "use_lora": args.use_lora,
                "sdpg_beta": args.sdpg_beta,
                "train_eval_before": train_before,
                "heldout_eval_before": heldout_before,
                "steps": history,
                "train_eval_after": train_after,
                "heldout_eval_after": heldout_after,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

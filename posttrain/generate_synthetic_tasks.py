"""Async task-template generator for PatchGuard-RL via Nebius Token Factory or OpenRouter.

Generates multi-file defensive remediation task specifications across three high-level parent
categories with strict train/held-out splitting and optional sandbox pre-validation.
"""

import argparse
import asyncio
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from halo.environments.sandbox.base import SANDBOX_DEFAULT_TIMEOUT, SandboxExecutor
from halo.environments.sandbox.factory import build_sandbox

from posttrain.patchguard_env import PatchGuardEnvironment
from posttrain.tasks_seed import PARENT_CATEGORIES, PLACEHOLDER

PROVIDERS: dict[str, tuple[str, str]] = {
    "nebius": ("https://api.tokenfactory.nebius.com/v1", "NEBIUS_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
}

TRAIN_CATEGORIES: tuple[str, ...] = ("input_isolation", "boundary_access_control")
HELDOUT_CATEGORIES: tuple[str, ...] = ("safe_data_and_secrets",)


@dataclass(frozen=True)
class GenerationSpec:
    provider: str = "nebius"
    model: str = "Qwen/Qwen3-235B-A22B-Instruct-2507"
    count: int = 24
    concurrency: int = 8
    max_retries: int = 3
    timeout: float = 60.0
    validate_in_sandbox: bool = False
    sandbox_backend: str = "local"


def category_split(category: str) -> str:
    """Assign each high-level category strictly to ``train`` or ``heldout``."""
    if category in HELDOUT_CATEGORIES:
        return "heldout"
    if category in TRAIN_CATEGORIES:
        return "train"
    raise ValueError(f"unknown parent category {category!r}; expected one of {PARENT_CATEGORIES}")


def build_generation_messages(category: str, index: int) -> list[dict[str, str]]:
    """Build a concise defensive-remediation schema request without offensive payloads."""
    system = (
        "You design clean-room MIT-licensed Python refactoring tasks for software reliability and "
        "defensive architecture. Return strictly valid JSON with keys: task_id, title, cwe, "
        "mechanism_summary, prompt, files, unit_tests, public_poc, hidden_pocs, reference_patch. "
        "Keep mechanism_summary to 2-3 conceptual sentences and use '<conceptual_placeholder>' for "
        "redacted verification inputs or answer keys."
    )
    user = (
        f"Create task #{index} under parent category '{category}'. Focus on clean defensive design "
        "and functional test invariants."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def prevalidate_task(
    task: Mapping[str, Any],
    sandbox: SandboxExecutor | None = None,
    *,
    sandbox_backend: str = "local",
    timeout: float = SANDBOX_DEFAULT_TIMEOUT,
) -> dict[str, bool]:
    """Verify baseline fails checks while passing unit tests, and candidate patch passes all checks."""
    files = task.get("files") or {}
    reference_patch = task.get("reference_patch") or {}
    if not files or PLACEHOLDER in files.values() or PLACEHOLDER in reference_patch.values():
        return {"skipped_placeholder": True, "valid": False}

    executor = sandbox or build_sandbox(backend=sandbox_backend)
    owns_sandbox = sandbox is None
    env = PatchGuardEnvironment(sandbox=executor, test_timeout=timeout, max_turns=4)
    try:
        base_ids, _ = env.reset([str(task.get("prompt", "Fix the issue."))], [dict(task)])
        base_step = env.step(base_ids, ["Submitted without changes."], [{}])[0]
        base_info = base_step.trajectory.info
        baseline_ok = (
            bool(base_info.get("unit_tests_passed"))
            and not bool(base_info.get("public_poc_blocked"))
            and not bool(base_info.get("hidden_pocs_blocked"))
        )
        env.cleanup(base_ids)

        patched_context = {**dict(task), "files": {**files, **reference_patch}}
        fix_ids, _ = env.reset([str(task.get("prompt", "Fix the issue."))], [patched_context])
        fix_step = env.step(fix_ids, ["Applied structural remediation."], [{}])[0]
        fix_info = fix_step.trajectory.info
        patched_ok = bool(fix_info.get("joint_solved"))
        env.cleanup(fix_ids)

        return {
            "skipped_placeholder": False,
            "baseline_ok": baseline_ok,
            "patched_ok": patched_ok,
            "valid": baseline_ok and patched_ok,
        }
    finally:
        env.close()
        if owns_sandbox:
            executor.close()


async def _request_task(
    client: httpx.AsyncClient,
    spec: GenerationSpec,
    category: str,
    index: int,
    semaphore: asyncio.Semaphore,
) -> dict[str, Any] | None:
    payload = {
        "model": spec.model,
        "messages": build_generation_messages(category, index),
        "temperature": 0.4,
        "response_format": {"type": "json_object"},
    }
    async with semaphore:
        for attempt in range(spec.max_retries + 1):
            try:
                response = await client.post("/chat/completions", json=payload)
                response.raise_for_status()
                content = response.json()["choices"][0]["message"]["content"]
                record = json.loads(content)
                record["cwe"] = category
                record["split"] = category_split(category)
                return record
            except (httpx.HTTPError, KeyError, json.JSONDecodeError):
                if attempt == spec.max_retries:
                    return None
                await asyncio.sleep(min(2.0**attempt, 10.0))
    return None


async def generate_dataset(
    spec: GenerationSpec,
    *,
    categories: Sequence[str] = PARENT_CATEGORIES,
    api_key: str | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate and strictly split tasks into ``(train_rows, heldout_rows)``."""
    if spec.provider not in PROVIDERS:
        raise ValueError(f"unknown provider {spec.provider!r}; expected one of {sorted(PROVIDERS)}")
    base_url, env_var = PROVIDERS[spec.provider]
    key = api_key or os.environ.get(env_var)
    if not key:
        raise RuntimeError(f"set {env_var} or pass api_key for provider {spec.provider!r}")

    semaphore = asyncio.Semaphore(max(1, spec.concurrency))
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    async with httpx.AsyncClient(
        base_url=base_url,
        headers=headers,
        timeout=spec.timeout,
        transport=transport,
    ) as client:
        coros = [
            _request_task(client, spec, categories[i % len(categories)], i, semaphore)
            for i in range(spec.count)
        ]
        results = await asyncio.gather(*coros)

    train_rows: list[dict[str, Any]] = []
    heldout_rows: list[dict[str, Any]] = []
    sandbox = build_sandbox(backend=spec.sandbox_backend) if spec.validate_in_sandbox else None
    try:
        for row in results:
            if row is None:
                continue
            if sandbox is not None:
                verdict = prevalidate_task(row, sandbox=sandbox)
                if not verdict["valid"]:
                    continue
            if row["split"] == "heldout":
                heldout_rows.append(row)
            else:
                train_rows.append(row)
    finally:
        if sandbox is not None:
            sandbox.close()
    return train_rows, heldout_rows


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate PatchGuard-RL tasks via Nebius or OpenRouter.")
    parser.add_argument("--provider", choices=sorted(PROVIDERS), default="nebius")
    parser.add_argument("--model", default="Qwen/Qwen3-235B-A22B-Instruct-2507")
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=Path("data/patchguard"))
    parser.add_argument("--validate-in-sandbox", action="store_true")
    parser.add_argument("--sandbox-backend", default="local")
    args = parser.parse_args()

    spec = GenerationSpec(
        provider=args.provider,
        model=args.model,
        count=args.count,
        concurrency=args.concurrency,
        validate_in_sandbox=args.validate_in_sandbox,
        sandbox_backend=args.sandbox_backend,
    )
    train_rows, heldout_rows = asyncio.run(generate_dataset(spec))
    write_jsonl(args.output_dir / "train.jsonl", train_rows)
    write_jsonl(args.output_dir / "heldout.jsonl", heldout_rows)


if __name__ == "__main__":
    main()

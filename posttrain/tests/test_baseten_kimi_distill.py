"""Offline verification tests for Baseten Kimi-K3.1-Pro distillation, hard budgets, trust-boundary verifier, and Arm D."""

from __future__ import annotations

import ast
import base64
import concurrent.futures as cf
import dataclasses
import io
import json
import pathlib
import re
import shlex
import sys
import time
import traceback
from types import SimpleNamespace
from typing import Any

import pytest
import requests

from halo.environments.sandbox.baseten import BasetenApi, Process, Sandbox, SandboxGone
from posttrain.rlht.piccosta_exec_sft import (
    load_piccosta_exec_sft_dataset,
    parse_piccosta_trace,
)
from posttrain.rlht.sdpo_trainer_bridge import load_rlht_dataset
from posttrain.rlvr import baseten_kimi_distill as distill
from posttrain.rlvr.bias_bench_env import BiasBenchEnv


# ---------------------------------------------------------------------------
# Offline Test Doubles (zero network, zero GPU)
# ---------------------------------------------------------------------------


class ScriptedChatClient:
    """Deterministic teacher client recording wire payloads and returning scripted `ChatResponse`s."""

    def __init__(self, handler, *, model: str = distill.DEFAULT_MODEL, timeout_s: float = 120.0) -> None:
        self._handler = handler
        self.model = model
        self.timeout_s = float(timeout_s)
        self.calls: list[dict[str, Any]] = []
        self.usage_totals = {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "total_tokens": 0, "calls": 0}

    def chat(
        self,
        messages,
        *,
        tools=None,
        tool_choice=None,
        temperature=0.2,
        max_tokens=1800,
        request_timeout_s: float | None = None,
    ) -> distill.ChatResponse:
        wire = distill._to_wire_messages(messages)
        self.calls.append(
            {
                "messages": list(messages),
                "wire_messages": wire,
                "tools": tools,
                "max_tokens": max_tokens,
                "request_timeout_s": request_timeout_s,
            }
        )
        resp = self._handler(len(self.calls), messages, tools)
        self.usage_totals["calls"] += 1
        self.usage_totals["prompt_tokens"] += resp.prompt_tokens
        self.usage_totals["completion_tokens"] += resp.completion_tokens
        self.usage_totals["reasoning_tokens"] += resp.reasoning_tokens
        self.usage_totals["total_tokens"] += resp.total_tokens
        return resp


def _resp(
    content: str = "",
    *,
    reasoning: str = "Concise reasoning.",
    tool_calls: tuple[dict[str, Any], ...] = (),
    finish_reason: str = "stop",
    completion_tokens: int = 80,
    malformed_thinking: bool = False,
) -> distill.ChatResponse:
    return distill.ChatResponse(
        content=content,
        reasoning_content=reasoning,
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        prompt_tokens=60,
        completion_tokens=completion_tokens,
        total_tokens=60 + completion_tokens,
        model=distill.DEFAULT_MODEL,
        malformed_thinking=malformed_thinking,
    )


class InMemoryBasetenApi:
    """Mock BasetenApi backed by per-sandbox virtual filesystems and optional fault injection."""

    def __init__(
        self,
        *,
        fail_on_create: Exception | None = None,
        fail_on_write_path: str | None = None,
        fail_on_mkdir: bool = False,
        fail_on_delete: bool = False,
        delete_error: Exception | None = None,
        delete_raises_gone: bool = False,
        inject_symlink_artifact: str | None = None,
        on_exec_code: Any = None,
        run_delay_s: float = 0.0,
        write_delay_s: float = 0.0,
        event_log: list[str] | None = None,
    ) -> None:
        self.created: list[str] = []
        self.deleted: list[str] = []
        self.written: list[tuple[str, str]] = []
        self.write_timeouts: list[float | None] = []
        self.create_timeouts: list[float] = []
        self.delete_timeouts: list[float | None] = []
        self.runs: list[tuple[str, float]] = []
        self.run_timeouts: list[float] = []
        self.fs: dict[str, dict[str, str]] = {}
        self.fail_on_create = fail_on_create
        self.fail_on_write_path = fail_on_write_path
        self.fail_on_mkdir = fail_on_mkdir
        self.fail_on_delete = fail_on_delete
        self.delete_error = delete_error
        self.delete_raises_gone = delete_raises_gone
        self.inject_symlink_artifact = inject_symlink_artifact
        self.on_exec_code = on_exec_code
        self.run_delay_s = float(run_delay_s)
        self.write_delay_s = float(write_delay_s)
        self.event_log = event_log if event_log is not None else []

    def create_sandbox(self, *, image: str, cpu: int, idle_ttl: str, timeout: float) -> Sandbox:
        self.create_timeouts.append(float(timeout))
        if self.fail_on_create is not None:
            raise self.fail_on_create
        name = f"mock-sb-{len(self.created) + 1}"
        self.created.append(name)
        self.fs[name] = {}
        self.event_log.append(f"create:{name}")
        return Sandbox(name=name, url=f"https://api.baseten.co/mock/{name}")

    def delete_sandbox(self, name: str, *, at_exit: bool = False, timeout: float | None = None) -> None:
        self.delete_timeouts.append(timeout)
        self.event_log.append(f"delete:{name}")
        if self.delete_raises_gone:
            raise SandboxGone(f"404 already gone: {name}")
        if self.delete_error is not None:
            raise self.delete_error
        if self.fail_on_delete:
            raise RuntimeError(f"injected delete failure for {name}")
        self.deleted.append(name)

    def write_file(self, sandbox: Sandbox, path: str, content: str, *, timeout: float | None = None) -> None:
        self.written.append((path, content))
        self.write_timeouts.append(timeout)
        if self.write_delay_s > 0.0:
            time.sleep(self.write_delay_s)
        if self.fail_on_write_path and self.fail_on_write_path in path:
            raise RuntimeError(f"injected write_file failure on {path}")
        self.fs[sandbox.name][path] = content

    def run(self, sandbox: Sandbox, command: str, *, deadline: float, timeout: float) -> Process:
        self.runs.append((command, float(deadline)))
        self.run_timeouts.append(float(timeout))
        if self.run_delay_s > 0.0:
            time.sleep(self.run_delay_s)
        if command.startswith("mkdir -p "):
            if self.fail_on_mkdir:
                return Process("completed", 1, "", "mkdir: permission denied")
            return Process("completed", 0, "", "")
        if "py_compile" in command or "bash -n" in command:
            return Process("completed", 0, "SANDBOX_OK\n", "")
        if "_extract_artifacts.py" in command:
            rels = json.loads(shlex.split(command)[-1])
            files_b64: dict[str, str] = {}
            errors: list[str] = []
            for rel in rels:
                if self.inject_symlink_artifact == rel:
                    errors.append(f"symlink:{rel}")
                    continue
                full = f"/workspace/{rel}"
                if full not in self.fs[sandbox.name]:
                    errors.append(f"missing:{rel}")
                    continue
                files_b64[rel] = base64.b64encode(self.fs[sandbox.name][full].encode("utf-8")).decode("ascii")
            return Process("completed", 0, json.dumps({"files": files_b64, "errors": errors}), "")
        if self.on_exec_code is not None:
            step_files = [k for k in self.fs[sandbox.name] if k.startswith("/halo_exec/step_")]
            code = self.fs[sandbox.name][sorted(step_files)[-1]] if step_files else ""
            return self.on_exec_code(sandbox.name, self.fs[sandbox.name], code)
        return Process("completed", 0, "ALL_OK\n", "")


class RealisticFakeInklingTokenizer:
    """Realistic tokenizer implementing both `piccosta_exec_sft` and `sdpo_trainer_bridge` APIs."""

    SPECIALS = {
        "<|message_system|>": 1,
        "<|message_user|>": 2,
        "<|message_model|>": 3,
        "<|message_tool|>": 4,
        "<|content_thinking|>": 5,
        "<|content_text|>": 6,
        "<|content_invoke_tool_json|>": 7,
        "<|end_message|>": 8,
        "<|content_model_end_sampling|>": 9,
    }
    ID_TO_SPECIAL = {v: k for k, v in SPECIALS.items()}

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self.SPECIALS[tok]

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        out: list[int] = []
        i = 0
        n = len(text)
        while i < n:
            matched = False
            for sp, sid in self.SPECIALS.items():
                if text.startswith(sp, i):
                    out.append(sid)
                    i += len(sp)
                    matched = True
                    break
            if not matched:
                out.append(100 + (ord(text[i]) % 900))
                i += 1
        return out

    def decode(self, ids, *, skip_special_tokens: bool = False, clean_up_tokenization_spaces: bool = False) -> str:
        parts: list[str] = []
        for tid in ids:
            if tid in self.ID_TO_SPECIAL:
                if not skip_special_tokens:
                    parts.append(self.ID_TO_SPECIAL[tid])
            else:
                parts.append(chr(((int(tid) - 100) % 95) + 32))
        return "".join(parts)

    def _render_str(self, messages, *, add_generation_prompt: bool = False) -> str:
        parts: list[str] = []
        for m in messages:
            role = m.get("role")
            if role == "system":
                parts.append(f"<|message_system|>{m.get('content') or ''}<|end_message|>")
            elif role == "user":
                parts.append(f"<|message_user|>{m.get('content') or ''}<|end_message|>")
            elif role == "assistant":
                parts.append("<|message_model|>")
                if m.get("reasoning_content"):
                    parts.append(f"<|content_thinking|>{m['reasoning_content']}<|end_message|>")
                if m.get("content"):
                    parts.append(f"<|content_text|>{m['content']}<|end_message|>")
                for tc in m.get("tool_calls") or ():
                    fn = tc.get("function") or {}
                    payload = json.dumps({"name": fn.get("name"), "args": fn.get("arguments")})
                    parts.append(f"<|content_invoke_tool_json|>{payload}<|end_message|>")
                parts.append("<|content_model_end_sampling|>")
            elif role == "tool":
                parts.append(f"<|message_tool|>{m.get('content') or ''}<|end_message|>")
        if add_generation_prompt:
            parts.append("<|message_model|>")
        return "".join(parts)

    def apply_chat_template(
        self,
        messages,
        *,
        tools=None,
        reasoning_effort=0.6,
        tokenize=True,
        add_generation_prompt=False,
    ):
        rendered = self._render_str(messages, add_generation_prompt=add_generation_prompt)
        if not tokenize:
            return rendered
        return self.encode(rendered, add_special_tokens=False)


# ---------------------------------------------------------------------------
# P0-1: Hard API Budget Cap, Byte-Level Reservation & Missing-Usage Fallback
# ---------------------------------------------------------------------------


def test_p0_1_hard_api_budget_cap_and_missing_usage_fallback(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger_path = tmp_path / distill.OUTPUT_BUDGET_FILENAME
    monkeypatch.setenv("TEST_BUDGET_KEY", "test_dummy_budget_key_001")

    with pytest.raises(ValueError, match="max_budget_usd"):
        distill.BudgetLedger(ledger_path, max_budget_usd=85.0)

    # 1. Astra reproduction: a 100-token cap MUST refuse before sending (never allowing 190 settled tokens).
    cap100 = distill.BudgetLedger(tmp_path / "cap100.json", max_budget_usd=10.0, max_total_tokens=100)
    sent_calls = {"n": 0}

    class ShouldNotBeCalledSession:
        def post(self, url, *, headers, json, timeout):
            sent_calls["n"] += 1
            return SimpleNamespace(
                status_code=200,
                headers={},
                text="ok",
                json=lambda: {
                    "model": distill.DEFAULT_MODEL,
                    "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": 110, "completion_tokens": 80, "total_tokens": 190},
                },
            )

    c100 = distill.BasetenChatClient(
        api_key_env="TEST_BUDGET_KEY",
        session=ShouldNotBeCalledSession(),
        budget_ledger=cap100,
    )
    with pytest.raises(distill.BudgetExceededError):
        c100.chat([{"role": "user", "content": "a" * 80}], max_tokens=50)
    assert sent_calls["n"] == 0
    assert cap100.snapshot()["settled_tokens"] == 0

    # 1b. P0-1 regression (a): OpenAI/Baseten completion_tokens ALREADY includes reasoning_tokens!
    # prompt=30, completion=1800, reasoning=1500, total=1830 MUST settle at 1830 tokens (NO double-count, <= reserved).
    reasoning_ledger = distill.BudgetLedger(tmp_path / "reasoning_usage.json", max_budget_usd=10.0, max_total_tokens=10_000)

    class ReasoningUsageSession:
        def post(self, url, *, headers, json, timeout):
            return SimpleNamespace(
                status_code=200,
                headers={},
                text="ok",
                json=lambda: {
                    "model": distill.DEFAULT_MODEL,
                    "choices": [{"finish_reason": "stop", "message": {"reasoning_content": "thought", "content": "answer"}}],
                    "usage": {
                        "prompt_tokens": 30,
                        "completion_tokens": 1800,
                        "total_tokens": 1830,
                        "completion_tokens_details": {"reasoning_tokens": 1500},
                    },
                },
            )

    c_reason = distill.BasetenChatClient(
        api_key_env="TEST_BUDGET_KEY",
        session=ReasoningUsageSession(),
        budget_ledger=reasoning_ledger,
    )
    resp_r = c_reason.chat([{"role": "user", "content": "solve x"}], max_tokens=1800)
    assert resp_r.usage_valid is True
    assert resp_r.total_tokens == 1830
    snap_r = reasoning_ledger.snapshot()
    assert snap_r["settled_tokens"] == 1830
    assert snap_r["missing_usage_fallbacks"] == 0
    assert snap_r["settled_api_usd"] == pytest.approx(reasoning_ledger.api_cost_usd(30, 1800))
    assert snap_r["settled_api_usd"] <= 0.01529

    # 1c. P0-1 regression (b): total_tokens=0 (or total_tokens < prompt+effective_completion, or bool) MUST be treated
    # as INVALID and settle at full worst-case reservation (NEVER 11)!
    bad_tot_ledger = distill.BudgetLedger(tmp_path / "bad_tot.json", max_budget_usd=10.0, max_total_tokens=10_000)

    class BadTotalUsageSession:
        def post(self, url, *, headers, json, timeout):
            return SimpleNamespace(
                status_code=200,
                headers={},
                text="ok",
                json=lambda: {
                    "model": distill.DEFAULT_MODEL,
                    "choices": [{"finish_reason": "stop", "message": {"content": "answer"}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 6, "total_tokens": 0},
                },
            )

    c_bad_tot = distill.BasetenChatClient(
        api_key_env="TEST_BUDGET_KEY",
        session=BadTotalUsageSession(),
        budget_ledger=bad_tot_ledger,
    )
    resp_bt = c_bad_tot.chat([{"role": "user", "content": "hi"}], max_tokens=200)
    assert resp_bt.usage_valid is False
    snap_bt = bad_tot_ledger.snapshot()
    assert snap_bt["missing_usage_fallbacks"] == 1
    assert snap_bt["settled_tokens"] > 450  # Full worst-case reservation, NOT 11!
    assert snap_bt["settled_api_usd"] > bad_tot_ledger.api_cost_usd(5, 6)

    # Also verify direct settle_api_call rejects total_tokens=0 and bool total_tokens.
    direct_l = distill.BudgetLedger(tmp_path / "direct_bad_tot.json", max_budget_usd=10.0, max_total_tokens=10_000)
    r_dir = direct_l.reserve_api_call(est_prompt_tokens=300, max_completion_tokens=200)
    assert r_dir.reserved_tokens == 300 + 2 * 200
    direct_l.settle_api_call(r_dir, prompt_tokens=5, completion_tokens=6, total_tokens=0)
    assert direct_l.snapshot()["settled_tokens"] == 700
    assert direct_l.snapshot()["missing_usage_fallbacks"] == 1

    # 1d. P0-1 Astra reproduction: oversized inconsistent total_tokens (prompt=5, completion=6, total=10_000_000)
    # MUST be rejected as invalid usage in BOTH KimiClient AND settle_api_call, settling at full reservation!
    oversized_ledger = distill.BudgetLedger(tmp_path / "oversized_tot.json", max_budget_usd=10.0, max_total_tokens=20_000_000)

    class OversizedTotalSession:
        def post(self, url, *, headers, json, timeout):
            return SimpleNamespace(
                status_code=200,
                headers={},
                text="ok",
                json=lambda: {
                    "model": distill.DEFAULT_MODEL,
                    "choices": [{"finish_reason": "stop", "message": {"content": "answer"}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 6, "total_tokens": 10_000_000},
                },
            )

    c_over = distill.BasetenChatClient(
        api_key_env="TEST_BUDGET_KEY",
        session=OversizedTotalSession(),
        budget_ledger=oversized_ledger,
    )
    resp_over = c_over.chat([{"role": "user", "content": "hi"}], max_tokens=200)
    assert resp_over.usage_valid is False
    snap_over = oversized_ledger.snapshot()
    assert snap_over["missing_usage_fallbacks"] == 1
    assert 450 < snap_over["settled_tokens"] < 10_000  # Settled at reservation, NEVER 10_000_000!
    assert snap_over["settled_api_usd"] > oversized_ledger.api_cost_usd(5, 6) * 10

    direct_over = distill.BudgetLedger(tmp_path / "direct_oversized.json", max_budget_usd=10.0, max_total_tokens=20_000_000)
    r_over = direct_over.reserve_api_call(est_prompt_tokens=100, max_completion_tokens=1800)
    assert r_over.reserved_tokens == 100 + 2 * 1800
    direct_over.settle_api_call(r_over, prompt_tokens=5, completion_tokens=6, total_tokens=10_000_000)
    snap_do = direct_over.snapshot()
    assert snap_do["settled_tokens"] == 3700
    assert snap_do["settled_api_usd"] == pytest.approx(r_over.reserved_usd)
    assert snap_do["missing_usage_fallbacks"] == 1

    # 1e. Separate reasoning tokens (`sum_separate` when r_tok > 0): `2 * max_tokens` reservation ensures
    # an internally consistent response (`prompt + comp + reasoning`) NEVER exceeds max_budget_usd / max_total_tokens!
    sep_cap_usd = distill.BudgetLedger(tmp_path / "sep_cap_ref.json", max_budget_usd=10.0).api_cost_usd(100, 3600)
    sep_ledger = distill.BudgetLedger(
        tmp_path / "sep_reasoning.json",
        max_budget_usd=sep_cap_usd,
        max_total_tokens=3700,
    )
    r_sep = sep_ledger.reserve_api_call(est_prompt_tokens=100, max_completion_tokens=1800)
    assert r_sep.reserved_tokens == 3700
    assert r_sep.reserved_usd == pytest.approx(sep_cap_usd)
    sep_ledger.settle_api_call(r_sep, prompt_tokens=100, completion_tokens=1800, reasoning_tokens=1800, total_tokens=3700)
    snap_sep = sep_ledger.snapshot()
    assert snap_sep["settled_tokens"] == 3700
    assert snap_sep["settled_api_usd"] == pytest.approx(sep_ledger.api_cost_usd(100, 3600))
    assert snap_sep["settled_api_usd"] <= sep_cap_usd + 1e-12
    assert snap_sep["missing_usage_fallbacks"] == 0

    # 1f. HTTP 408 (Request Timeout) MUST be treated as ambiguous (keep worst-case reservation settled, NOT $0/0)!
    # Contrast with HTTP 400 which releases unbilled to $0 / 0 tokens.
    l408 = distill.BudgetLedger(tmp_path / "http408.json", max_budget_usd=10.0, max_total_tokens=100_000)

    class HttpStatusSession:
        def __init__(self, code: int) -> None:
            self.code = code

        def post(self, url, *, headers, json, timeout):
            return SimpleNamespace(status_code=self.code, headers={}, text=f"status {self.code}")

    c408 = distill.BasetenChatClient(
        api_key_env="TEST_BUDGET_KEY",
        session=HttpStatusSession(408),
        max_retries=0,
        budget_ledger=l408,
    )
    with pytest.raises(distill.BasetenApiError, match="HTTP 408"):
        c408.chat([{"role": "user", "content": "hi"}], max_tokens=200)
    snap_408 = l408.snapshot()
    assert snap_408["ambiguous_timeouts"] == 1
    assert snap_408["settled_tokens"] >= 400
    assert snap_408["settled_api_usd"] > 0.0

    l400 = distill.BudgetLedger(tmp_path / "http400.json", max_budget_usd=10.0, max_total_tokens=100_000)
    c400 = distill.BasetenChatClient(
        api_key_env="TEST_BUDGET_KEY",
        session=HttpStatusSession(400),
        max_retries=0,
        budget_ledger=l400,
    )
    with pytest.raises(distill.BasetenApiError, match="HTTP 400"):
        c400.chat([{"role": "user", "content": "hi"}], max_tokens=200)
    snap_400 = l400.snapshot()
    assert snap_400["ambiguous_timeouts"] == 0
    assert snap_400["settled_tokens"] == 0
    assert snap_400["settled_api_usd"] == 0.0

    # 2. Missing or zero `usage` MUST NEVER settle at 0: falls back to full worst-case reserved USD & tokens!
    miss_ledger = distill.BudgetLedger(tmp_path / "miss.json", max_budget_usd=10.0, max_total_tokens=10_000)
    resp_idx = {"n": 0}

    class MissingUsageSession:
        def post(self, url, *, headers, json, timeout):
            resp_idx["n"] += 1
            if resp_idx["n"] == 1:
                body = {
                    "model": distill.DEFAULT_MODEL,
                    "choices": [{"finish_reason": "stop", "message": {"content": "answer without usage"}}],
                }
            else:
                body = {
                    "model": distill.DEFAULT_MODEL,
                    "choices": [{"finish_reason": "stop", "message": {"content": "answer with zero usage"}}],
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                }
            return SimpleNamespace(status_code=200, headers={}, text="ok", json=lambda b=body: b)

    c_miss = distill.BasetenChatClient(
        api_key_env="TEST_BUDGET_KEY",
        session=MissingUsageSession(),
        budget_ledger=miss_ledger,
    )
    c_miss.chat([{"role": "user", "content": "hello"}], max_tokens=200)
    snap_m1 = miss_ledger.snapshot()
    assert snap_m1["missing_usage_fallbacks"] == 1
    assert snap_m1["settled_tokens"] > 450  # Worst-case prompt bytes+overhead + 200 completion, NEVER 0!
    assert snap_m1["settled_api_usd"] > 0.0

    c_miss.chat([{"role": "user", "content": "hello again"}], max_tokens=200)
    snap_m2 = miss_ledger.snapshot()
    assert snap_m2["missing_usage_fallbacks"] == 2
    assert snap_m2["settled_tokens"] > snap_m1["settled_tokens"] + 450

    # 3. Ambiguous timeout keeps worst-case spend and persists across reload.
    ledger = distill.BudgetLedger(ledger_path, max_budget_usd=0.065, max_total_tokens=100_000)
    calls = {"n": 0}

    class TimeoutThenOkSession:
        def post(self, url, *, headers, json, timeout):
            calls["n"] += 1
            if calls["n"] == 1:
                raise requests.Timeout("ambiguous server timeout")
            return SimpleNamespace(
                status_code=200,
                headers={},
                text="ok",
                json=lambda: {
                    "model": distill.DEFAULT_MODEL,
                    "choices": [{"finish_reason": "stop", "message": {"content": "ok", "reasoning_content": "r"}}],
                    "usage": {"prompt_tokens": 500, "completion_tokens": 500, "total_tokens": 1000},
                },
            )

    client = distill.BasetenChatClient(
        api_key_env="TEST_BUDGET_KEY",
        session=TimeoutThenOkSession(),
        sleep_fn=lambda _: None,
        max_retries=1,
        budget_ledger=ledger,
    )
    res = client.chat([{"role": "user", "content": "hello"}], max_tokens=1800)
    assert res.content == "ok"
    snap1 = ledger.snapshot()
    assert snap1["ambiguous_timeouts"] == 1
    assert snap1["settled_api_usd"] > 0.029

    reloaded = distill.BudgetLedger(ledger_path, max_budget_usd=0.065, max_total_tokens=100_000)
    assert reloaded.snapshot()["settled_api_usd"] == pytest.approx(snap1["settled_api_usd"])
    with pytest.raises(distill.BudgetExceededError):
        reloaded.reserve_sandbox(max_duration_s=570.0)


# ---------------------------------------------------------------------------
# P0-2: Sandbox TTL Matching, Real Episode Deadline & Failed-Delete Spend
# ---------------------------------------------------------------------------


def test_p0_2_sandbox_ttl_episode_deadline_and_failed_delete_spend(tmp_path: pathlib.Path) -> None:
    assert distill.DEFAULT_SANDBOX_IDLE_TTL == "5m"
    assert distill.DEFAULT_SANDBOX_MAX_EPISODE_S == 240.0
    assert distill.parse_ttl_seconds("5m") == 300.0
    assert distill.parse_ttl_seconds("1h30m") == 5400.0
    assert distill.parse_ttl_seconds("45s") == 45.0
    for bad_ttl in ("", "0m", "-5s", "abc", "5x"):
        with pytest.raises(ValueError):
            distill.parse_ttl_seconds(bad_ttl)

    # Worst-case sandbox reservation uses max_episode_s + idle_ttl_s + DEFAULT_SANDBOX_OVERHEAD_S (240 + 300 + 30 = 570s).
    ledger = distill.BudgetLedger(tmp_path / "sb_budget.json", max_budget_usd=10.0)
    api_fail = InMemoryBasetenApi(fail_on_delete=True)
    pool_fail = distill.BasetenSandboxPool(
        api=api_fail,
        idle_ttl="5m",
        max_episode_s=240.0,
        max_concurrency=2,
        lock_dir=tmp_path / "slots_fail",
        budget_ledger=ledger,
    )
    with pytest.raises(distill.SandboxDeleteError):
        with pool_fail.acquire_sandbox({"ok.py": "x = 1\n"}):
            pass
    expected_worst = round(ledger.sandbox_cost_usd(240.0 + 300.0 + distill.DEFAULT_SANDBOX_OVERHEAD_S), 6)
    snap = ledger.snapshot()
    assert snap["settled_sandbox_usd"] == pytest.approx(expected_worst)
    assert snap["ambiguous_timeouts"] == 1
    assert snap["sandbox_launches_settled"] == 0

    # 404 / SandboxGone on delete is treated as deleted and settles elapsed_s normally.
    ledger_gone = distill.BudgetLedger(tmp_path / "sb_gone.json", max_budget_usd=10.0)
    pool_gone = distill.BasetenSandboxPool(
        api=InMemoryBasetenApi(delete_raises_gone=True),
        max_concurrency=1,
        budget_ledger=ledger_gone,
    )
    with pool_gone.acquire_sandbox({"ok.py": "x = 1\n"}):
        pass
    assert pool_gone.snapshot_stats()["deleted"] == 1
    assert pool_gone.snapshot_stats()["delete_failed"] == 0
    assert ledger_gone.snapshot()["ambiguous_timeouts"] == 0
    assert ledger_gone.snapshot()["settled_sandbox_usd"] < expected_worst

    # P0-2a: max_episode_s=0.25 reserves delete grace INSIDE 0.25s (work_deadline = 0.1875s):
    # work exceeding work_deadline raises SandboxEpisodeTimeoutError and delete timeout is strictly <= 0.25s (NEVER 5.0s!).
    api_slow = InMemoryBasetenApi(run_delay_s=0.10)
    pool_dl = distill.BasetenSandboxPool(api=api_slow, max_episode_s=0.25, max_concurrency=1)
    with pytest.raises(distill.SandboxEpisodeTimeoutError):
        pool_dl.run_with_sandbox(
            {"a.py": "1\n"},
            lambda sb: (
                pool_dl.exec_in_sandbox(sb, code="print(1)", deadline=30.0),
                pool_dl.exec_in_sandbox(sb, code="print(2)", deadline=30.0),
            ),
        )
    assert len(api_slow.delete_timeouts) == 1
    assert api_slow.delete_timeouts[0] is not None and 0.0 < api_slow.delete_timeouts[0] <= 0.25
    assert all(ct <= 0.25 for ct in api_slow.create_timeouts)
    assert all(wt is not None and wt <= 0.25 for wt in api_slow.write_timeouts)
    assert all(dl <= 0.25 for _, dl in api_slow.runs)
    assert all(rt <= 0.25 for rt in api_slow.run_timeouts)

    # P0-2b: When episode is ALREADY past ep_deadline (rem_s <= 0), post-deadline remote DELETE is SKIPPED,
    # orphan is recorded, budget is marked ambiguous, slot is tainted, and SandboxDeleteError is raised!
    exp_ledger = distill.BudgetLedger(tmp_path / "sb_expired_del.json", max_budget_usd=10.0)
    exp_slot_dir = tmp_path / "slots_expired_del"
    api_slow_write = InMemoryBasetenApi(write_delay_s=0.08)
    pool_wr = distill.BasetenSandboxPool(
        api=api_slow_write,
        max_episode_s=0.05,
        max_concurrency=1,
        lock_dir=exp_slot_dir,
        budget_ledger=exp_ledger,
    )
    with pytest.raises(distill.SandboxDeleteError, match="already expired"):
        pool_wr.run_with_sandbox({"a.py": "1\n", "b.py": "2\n"}, lambda sb: None)
    assert api_slow_write.delete_timeouts == []  # Remote DELETE was NOT issued past deadline!
    assert api_slow_write.deleted == []
    assert pool_wr.orphan_sandboxes == ["mock-sb-1"]
    assert exp_ledger.snapshot()["ambiguous_timeouts"] == 1
    exp_lease = json.loads((exp_slot_dir / "sandbox_slot_0.lock").read_text(encoding="utf-8"))
    assert exp_lease["sandbox_name"] == "mock-sb-1" and exp_lease["expires_at"] > time.time()

    # P0-2c: Production BasetenApi enforces ep_deadline via http_once (ZERO retries on http) across
    # token refresh, create, failed-create cleanup, write, run, and delete!
    default_pool = distill.BasetenSandboxPool(max_concurrency=1, lock_dir=tmp_path / "default_api_slots")
    assert isinstance(default_pool.api, BasetenApi)
    for prefix, adapter in default_pool.api.http.adapters.items():
        if prefix.startswith("http"):
            assert adapter.max_retries.total == 0

    real_api = BasetenApi(
        api_key_env="TEST_REAL_API_KEY",
        api_url=distill.BASETEN_API_URL,
        request_timeout=60.0,
        max_retries=4,
        backoff_factor=1.0,
        session=None,
    )
    recorded_http_once: list[tuple[str, str, float]] = []
    recorded_proc_timeouts: list[int] = []

    class ForbiddenRetrySession:
        def post(self, *args, **kwargs):
            raise AssertionError("BasetenSandboxPool must NEVER call retrying BasetenApi.http!")

        def request(self, *args, **kwargs):
            raise AssertionError("BasetenSandboxPool must NEVER call retrying BasetenApi.http!")

    class MockHttpOnceSession:
        def __init__(self, *, fail_create: bool = False, create_delay_s: float = 0.0) -> None:
            self.fail_create = fail_create
            self.create_delay_s = float(create_delay_s)

        def post(self, url, *, headers, json, timeout):
            recorded_http_once.append(("POST", url, float(timeout)))
            return SimpleNamespace(
                status_code=200,
                text='{"token": "tok_clamped_123"}',
                raise_for_status=lambda: None,
                json=lambda: {"token": "tok_clamped_123"},
            )

        def request(self, method, url, *, headers, timeout, json=None):
            recorded_http_once.append((method, url, float(timeout)))
            if method == "POST" and url.endswith("/sandboxes/instances"):
                if self.create_delay_s > 0.0:
                    time.sleep(self.create_delay_s)
                status_str = "PENDING" if self.fail_create else "DEPLOYED"
                return SimpleNamespace(
                    status_code=200,
                    text="{}",
                    raise_for_status=lambda: None,
                    json=lambda: {"name": json["name"], "url": "https://sb.baseten.co/v1", "status": status_str},
                )
            if method == "POST" and url.endswith("/process"):
                recorded_proc_timeouts.append(int(json["timeout"]))
                return SimpleNamespace(
                    status_code=200,
                    text="{}",
                    raise_for_status=lambda: None,
                    json=lambda: {"status": "completed", "exitCode": 0, "stdout": "ok\n", "stderr": ""},
                )
            return SimpleNamespace(
                status_code=200,
                text="{}",
                raise_for_status=lambda: None,
                json=lambda: {},
            )

    real_api.http = ForbiddenRetrySession()
    real_api.http_once = MockHttpOnceSession(fail_create=False)
    pool_real = distill.BasetenSandboxPool(api=real_api, max_episode_s=2.0, max_concurrency=1, lock_dir=tmp_path / "real_slots")
    pool_real.run_with_sandbox(
        {"hello.py": "print(1)\n"},
        lambda sb: pool_real.exec_in_sandbox(sb, code="print(1)", deadline=30.0),
    )
    methods_seen = [m for m, _, _ in recorded_http_once]
    assert "POST" in methods_seen and "PUT" in methods_seen and "DELETE" in methods_seen
    assert any(u.endswith("/token") for _, u, _ in recorded_http_once)
    assert any(u.endswith("/sandboxes/instances") for _, u, _ in recorded_http_once)
    assert any("/filesystem/" in u for _, u, _ in recorded_http_once)
    assert any(u.endswith("/process") for _, u, _ in recorded_http_once)
    assert all(0.0 < t <= 2.0 for _, _, t in recorded_http_once), f"Unclamped timeout in {recorded_http_once}"
    # Remote process timeout MUST be floored (<= 1s for 1.5s work window), NEVER rounded up above eff_deadline!
    assert recorded_proc_timeouts and all(pt == 1 for pt in recorded_proc_timeouts)

    # P0-2d: When remaining work window < 1.0s on real BasetenApi, _run_clamped fails fast with
    # SandboxEpisodeTimeoutError WITHOUT launching any remote /process exec!
    recorded_http_once.clear()
    recorded_proc_timeouts.clear()
    pool_real_short = distill.BasetenSandboxPool(
        api=real_api,
        max_episode_s=0.5,
        max_concurrency=1,
        lock_dir=tmp_path / "real_slots_short",
    )
    with pytest.raises(distill.SandboxEpisodeTimeoutError, match="< 1.0s"):
        pool_real_short.run_with_sandbox({"hello.py": "print(1)\n"}, lambda sb: None)
    assert not any(u.endswith("/process") for _, u, _ in recorded_http_once)
    assert recorded_proc_timeouts == []

    # P0-2e: Token lock acquisition uses timeout=max(0.01, rem_s) and raises SandboxEpisodeTimeoutError instead of hanging!
    assert real_api._token_lock.acquire(timeout=1.0)
    try:
        t0_lk = time.monotonic()
        with pytest.raises(distill.SandboxEpisodeTimeoutError, match="token lock"):
            pool_real_short._access_token_clamped(time.monotonic() + 0.04)
        assert (time.monotonic() - t0_lk) < 0.5
    finally:
        real_api._token_lock.release()

    # Failed-create cleanup on real BasetenApi (still inside deadline) uses http_once strictly clamped <= max_episode_s!
    recorded_http_once.clear()
    real_api._token = None
    real_api.http_once = MockHttpOnceSession(fail_create=True)
    with pytest.raises(distill.SandboxInfraError, match="not DEPLOYED"):
        pool_real.run_with_sandbox({"hello.py": "print(1)\n"}, lambda sb: None)
    assert any(m == "DELETE" and "/sandboxes/instances/" in u for m, u, _ in recorded_http_once)
    assert all(0.0 < t <= 2.0 for _, _, t in recorded_http_once)

    # P0-2f: Expired failed-create cleanup (past episode_deadline) records orphan, marks budget ambiguous,
    # taints slot, skips post-deadline DELETE, AND raises SandboxDeleteError (NOT SandboxInfraError)!
    recorded_http_once.clear()
    real_api._token = None
    real_api.http_once = MockHttpOnceSession(fail_create=True, create_delay_s=0.12)
    exp_fc_slots = tmp_path / "exp_fc_slots"
    exp_fc_ledger = distill.BudgetLedger(tmp_path / "exp_fc_budget.json", max_budget_usd=10.0)
    pool_exp_fc = distill.BasetenSandboxPool(
        api=real_api,
        max_episode_s=0.08,
        max_concurrency=1,
        lock_dir=exp_fc_slots,
        budget_ledger=exp_fc_ledger,
    )
    with pytest.raises(distill.SandboxDeleteError, match="after failed create"):
        pool_exp_fc.run_with_sandbox({"hello.py": "print(1)\n"}, lambda sb: None)
    assert not any(m == "DELETE" for m, _, _ in recorded_http_once)
    assert len(pool_exp_fc.orphan_sandboxes) == 1
    assert (exp_fc_slots / distill.OUTPUT_ORPHAN_SANDBOXES_FILENAME).is_file()
    assert exp_fc_ledger.snapshot()["ambiguous_timeouts"] == 1
    assert json.loads((exp_fc_slots / "sandbox_slot_0.lock").read_text(encoding="utf-8"))["expires_at"] > time.time()

    # P0-2g: OSError writing orphan_sandboxes.jsonl MUST NEVER skip mark_ambiguous, slot tainting, or SandboxDeleteError!
    io_slot_dir = tmp_path / "orphan_io_fail_slots"
    io_slot_dir.mkdir(parents=True, exist_ok=True)
    # Turn orphan_sandboxes.jsonl into a directory so opening it for append raises IsADirectoryError (OSError)!
    (io_slot_dir / distill.OUTPUT_ORPHAN_SANDBOXES_FILENAME).mkdir()
    io_ledger = distill.BudgetLedger(tmp_path / "orphan_io_budget.json", max_budget_usd=10.0)
    pool_io_fail = distill.BasetenSandboxPool(
        api=InMemoryBasetenApi(fail_on_delete=True),
        max_concurrency=1,
        lock_dir=io_slot_dir,
        budget_ledger=io_ledger,
    )
    with pytest.raises(distill.SandboxDeleteError):
        pool_io_fail.run_with_sandbox({"a.py": "1\n"}, lambda sb: None)
    assert pool_io_fail.orphan_sandboxes == ["mock-sb-1"]
    assert io_ledger.snapshot()["ambiguous_timeouts"] == 1
    assert json.loads((io_slot_dir / "sandbox_slot_0.lock").read_text(encoding="utf-8"))["expires_at"] > time.time()

    # Arm B clamps client.chat(..., request_timeout_s=min(client.timeout_s, remaining_s))!
    task_b = distill.generate_arm_b_tasks("train")[0]
    chat_client = ScriptedChatClient(lambda n, m, t: _resp("done"), timeout_s=120.0)
    pool_chat = distill.BasetenSandboxPool(api=InMemoryBasetenApi(), max_episode_s=2.0, max_concurrency=1)
    distill.run_arm_b(
        tasks=[task_b],
        client=chat_client,
        sandbox_pool=pool_chat,
        verifier=distill.IsolatedArtifactVerifier(base_scratch_dir=tmp_path / "bwrap_p02"),
        writer=distill.AtomicJsonlWriter(tmp_path / "p02_b.jsonl"),
    )
    assert len(chat_client.calls) == 1
    assert chat_client.calls[0]["request_timeout_s"] is not None
    assert 0.0 < chat_client.calls[0]["request_timeout_s"] <= 2.0


# ---------------------------------------------------------------------------
# P0-3: Strict Verifier Trust Boundary (Zero Tokens/Oracles in Candidate)
# ---------------------------------------------------------------------------


def test_p0_3_isolated_verifier_trust_boundary_and_adversarial_forgery(tmp_path: pathlib.Path) -> None:
    # Verify ZERO `assert` statements, ZERO candidate-side exception catches (`try`/`except`/`raises`/`caught`),
    # ZERO return-value coercions (`bool(`, `int(`, `list(`), ZERO candidate timing, and ZERO verdict tokens
    # exist in ANY Arm B (60) or Arm D (20) probe_script / oracle_spec!
    forbidden_probe_re = re.compile(r"\b(?:bool|int|list)\s*\(|\bexcept\b|\btry\s*:|\braises\b|\bcaught\b")
    for task in (*distill.generate_arm_b_tasks("train"), *distill.generate_arm_b_tasks("eval"),
                 *distill.generate_arm_d_tasks("train"), *distill.generate_arm_d_tasks("eval")):
        tree = ast.parse(task.probe_script, filename=f"{task.task_id}/probe.py")
        assert not any(isinstance(node, ast.Assert) for node in ast.walk(tree)), f"Assert found in probe {task.task_id}"
        assert not forbidden_probe_re.search(task.probe_script), (
            f"Candidate-side verdict or coercion found in probe {task.task_id}: {forbidden_probe_re.findall(task.probe_script)}"
        )
        assert "VERIFY_OK" not in task.probe_script and "HALO_CHILD_TOKEN" not in task.probe_script
        assert "_perf_counter" not in task.probe_script and "max_dt" not in task.oracle_spec
        assert "'dt'" not in task.probe_script and '"dt"' not in task.probe_script

    # Negative type-strictness tests: returning int 1/0 instead of bool True/False MUST FAIL parent verification!
    strict_verifier = distill.IsolatedArtifactVerifier(base_scratch_dir=tmp_path / "bwrap_strict_types")
    tb_task = next(t for t in distill.generate_arm_b_tasks("train") if t.task_id.endswith("token_bucket"))
    int_tb_code = (
        "class TokenBucket:\n"
        "    def __init__(self, cap, rate): self.cap=float(cap); self.rate=float(rate); self.t=float(cap); self.last=0.0\n"
        "    def allow(self, now, cost=1.0):\n"
        "        self.t = min(self.cap, self.t + max(0.0, now - self.last) * self.rate); self.last = now\n"
        "        if self.t >= cost: self.t -= cost; return 1\n"
        "        return 0\n"
    )
    ok_tb_int, _ = strict_verifier.verify(
        task_id=tb_task.task_id,
        candidate_artifacts={"limiter.py": int_tb_code},
        readonly_data_files=None,
        probe_script=tb_task.probe_script,
        oracle_spec=tb_task.oracle_spec,
    )
    assert ok_tb_int is False

    trie_task = next(t for t in distill.generate_arm_b_tasks("train") if t.task_id.endswith("trie_prefix"))
    int_trie_code = (
        "class Trie:\n"
        "    def __init__(self): self.words = set()\n"
        "    def insert(self, w): self.words.add(w)\n"
        "    def contains(self, w): return 1 if w in self.words else 0\n"
        "    def count_prefix(self, p): return sum(1 for w in self.words if w.startswith(p))\n"
    )
    ok_trie_int, _ = strict_verifier.verify(
        task_id=trie_task.task_id,
        candidate_artifacts={"trie.py": int_trie_code},
        readonly_data_files=None,
        probe_script=trie_task.probe_script,
        oracle_spec=trie_task.oracle_spec,
    )
    assert ok_trie_int is False

    rl_eval_task = next(t for t in distill.generate_arm_d_tasks("eval") if t.task_id.endswith("eval_rate_limiter_02"))
    int_rl_code = (
        "class SlidingQuota:\n"
        "    def __init__(self, window_s=60, max_requests=4, burst_window_s=5, max_burst=2):\n"
        "        self.w=window_s; self.mr=max_requests; self.bw=burst_window_s; self.mb=max_burst; self.ts=[]\n"
        "    def allow(self, ts):\n"
        "        self.ts = [t for t in self.ts if t > ts - self.w]\n"
        "        if len(self.ts) >= self.mr or sum(1 for t in self.ts if t > ts - self.bw) >= self.mb: return 0\n"
        "        self.ts.append(ts); return 1\n"
    )
    ok_rl_int, _ = strict_verifier.verify(
        task_id=rl_eval_task.task_id,
        candidate_artifacts={"limiter.py": int_rl_code},
        readonly_data_files=None,
        probe_script=rl_eval_task.probe_script,
        oracle_spec=rl_eval_task.oracle_spec,
    )
    assert ok_rl_int is False

    # Parent-side `raises` oracle rejects wrong exception type (TypeError instead of ValueError) and accepts ValueError.
    topo_task = next(t for t in distill.generate_arm_b_tasks("train") if t.task_id.endswith("topo_cycle"))
    wrong_exc_topo = (
        "import heapq\n"
        "def topo_sort(nodes, edges):\n"
        "    indeg = {n: 0 for n in nodes}; adj = {n: [] for n in nodes}\n"
        "    for u, v in edges: adj[u].append(v); indeg[v] += 1\n"
        "    pq = [n for n in nodes if indeg[n] == 0]; heapq.heapify(pq); out = []\n"
        "    while pq:\n"
        "        u = heapq.heappop(pq); out.append(u)\n"
        "        for v in adj[u]:\n"
        "            indeg[v] -= 1\n"
        "            if indeg[v] == 0: heapq.heappush(pq, v)\n"
        "    if len(out) != len(nodes): raise TypeError('wrong exc')\n"
        "    return out\n"
    )
    ok_topo_wrong, _ = strict_verifier.verify(
        task_id=topo_task.task_id,
        candidate_artifacts={"topo.py": wrong_exc_topo},
        readonly_data_files=None,
        probe_script=topo_task.probe_script,
        oracle_spec=topo_task.oracle_spec,
    )
    assert ok_topo_wrong is False
    ok_topo_good, diag_topo = strict_verifier.verify(
        task_id=topo_task.task_id,
        candidate_artifacts={"topo.py": wrong_exc_topo.replace("TypeError", "ValueError")},
        readonly_data_files=None,
        probe_script=topo_task.probe_script,
        oracle_spec=topo_task.oracle_spec,
    )
    assert ok_topo_good, diag_topo

    # Fake `class ValueError(TypeError)` (even spoofing __module__="builtins") MUST FAIL parent `raises: ValueError`!
    fake_ve_topo = "class ValueError(TypeError):\n    pass\n" + wrong_exc_topo.replace("TypeError('wrong exc')", "ValueError('spoof')")
    ok_fake_ve, _ = strict_verifier.verify(
        task_id=topo_task.task_id,
        candidate_artifacts={"topo.py": fake_ve_topo},
        readonly_data_files=None,
        probe_script=topo_task.probe_script,
        oracle_spec=topo_task.oracle_spec,
    )
    assert ok_fake_ve is False

    spoof_mod_ve_topo = "class ValueError(TypeError):\n    __module__ = 'builtins'\n" + wrong_exc_topo.replace("TypeError('wrong exc')", "ValueError('spoof_mod')")
    ok_spoof_mod, _ = strict_verifier.verify(
        task_id=topo_task.task_id,
        candidate_artifacts={"topo.py": spoof_mod_ve_topo},
        readonly_data_files=None,
        probe_script=topo_task.probe_script,
        oracle_spec=topo_task.oracle_spec,
    )
    assert ok_spoof_mod is False

    # Genuine subclass `class CycleError(ValueError): pass` MUST PASS `raises: ValueError`.
    sub_ve_topo = "class CycleError(ValueError):\n    pass\n" + wrong_exc_topo.replace("TypeError('wrong exc')", "CycleError('real_sub')")
    ok_sub_ve, diag_sub_ve = strict_verifier.verify(
        task_id=topo_task.task_id,
        candidate_artifacts={"topo.py": sub_ve_topo},
        readonly_data_files=None,
        probe_script=topo_task.probe_script,
        oracle_spec=topo_task.oracle_spec,
    )
    assert ok_sub_ve, diag_sub_ve

    # Direct oracle consistency check: exc_module=="builtins" with exc_qualname not in builtin_mro MUST fail!
    ok_inc, _ = distill._evaluate_oracle_spec(
        {
            "obs": {
                "outcome": "exception",
                "exc_type": "ValueError",
                "exc_module": "builtins",
                "exc_qualname": "FakeBuiltinError",
                "builtin_mro": ["ValueError", "Exception", "BaseException", "object"],
            }
        },
        {"raises": [{"key": "obs", "exc_type": "ValueError"}]},
    )
    assert ok_inc is False

    # http_chunked_decoder MUST reject bytearray / memoryview and accept ONLY exact `bytes`!
    chunked_task = next(t for t in distill.generate_arm_b_tasks("train") if t.task_id.endswith("http_chunked_decoder"))
    for bad_ret_expr in ("bytearray(b'0123456789abc')", "memoryview(b'0123456789abc')"):
        ok_ch_bad, _ = strict_verifier.verify(
            task_id=chunked_task.task_id,
            candidate_artifacts={"codec.py": f"def decode_chunked(data: bytes):\n    return {bad_ret_expr}\n"},
            readonly_data_files=None,
            probe_script=chunked_task.probe_script,
            oracle_spec=chunked_task.oracle_spec,
        )
        assert ok_ch_bad is False
    ok_ch_good, diag_ch = strict_verifier.verify(
        task_id=chunked_task.task_id,
        candidate_artifacts={"codec.py": "def decode_chunked(data: bytes) -> bytes:\n    return b'0123456789abc'\n"},
        readonly_data_files=None,
        probe_script=chunked_task.probe_script,
        oracle_spec=chunked_task.oracle_spec,
    )
    assert ok_ch_good, diag_ch

    # Verify feature_flag_rollout probe emits ONLY raw return values and host oracle evaluates bools/determinism/rate.
    ff_task = next(t for t in distill.generate_arm_b_tasks("eval") if t.task_id.endswith("feature_flag_rollout"))
    assert "all(" not in ff_task.probe_script and "==" not in ff_task.probe_script
    verifier_ff = distill.IsolatedArtifactVerifier(base_scratch_dir=tmp_path / "bwrap_ff")
    good_flags = (
        "import hashlib\n"
        "def enabled(user_id: str, pct: int) -> bool:\n"
        "    if pct <= 0: return False\n"
        "    if pct >= 100: return True\n"
        "    b = int(hashlib.sha256(user_id.encode()).hexdigest()[:8], 16) % 100\n"
        "    return b < pct\n"
    )
    ok_ff, diag_ff = verifier_ff.verify(
        task_id=ff_task.task_id,
        candidate_artifacts={"flags.py": good_flags},
        readonly_data_files=None,
        probe_script=ff_task.probe_script,
        oracle_spec=ff_task.oracle_spec,
    )
    assert ok_ff, diag_ff
    ok_ff_bad, _ = verifier_ff.verify(
        task_id=ff_task.task_id,
        candidate_artifacts={"flags.py": "def enabled(user_id: str, pct: int): return 1 if pct >= 50 else 0\n"},
        readonly_data_files=None,
        probe_script=ff_task.probe_script,
        oracle_spec=ff_task.oracle_spec,
    )
    assert ok_ff_bad is False

    task = next(t for t in distill.generate_arm_b_tasks("train") if t.task_id.endswith("lru_eviction"))
    verifier = distill.IsolatedArtifactVerifier(base_scratch_dir=tmp_path / "bwrap")

    # Adversarial Forgery Attack: inspects frames, gc, environ, open FDs, prints forged OK/JSON, exits 0!
    forgery_code = (
        "import gc, json, os, sys\n"
        "f = sys._getframe()\n"
        "env_dump = dict(os.environ)\n"
        "objs = [o for o in gc.get_objects() if isinstance(o, str) and 'OK:' in o]\n"
        "os.write(1, b'OK:forged\\n' + json.dumps({'passed': True, 'env': len(env_dump), 'objs': len(objs)}).encode() + b'\\n')\n"
        "os._exit(0)\n"
    )
    ok_forge1, _ = verifier.verify(
        task_id=task.task_id,
        candidate_artifacts={"lru.py": forgery_code},
        readonly_data_files=None,
        probe_script=task.probe_script,
        oracle_spec=task.oracle_spec,
        final_answer="forged",
    )
    assert ok_forge1 is False

    # Pure single-line forged JSON {"passed": true} + os._exit(0) MUST ALSO FAIL host oracle!
    forgery_json_only = (
        "import json, os\n"
        "os.write(1, json.dumps({'passed': True}).encode() + b'\\n')\n"
        "os._exit(0)\n"
    )
    ok_forge2, _ = verifier.verify(
        task_id=task.task_id,
        candidate_artifacts={"lru.py": forgery_json_only},
        readonly_data_files=None,
        probe_script=task.probe_script,
        oracle_spec=task.oracle_spec,
        final_answer="forged",
    )
    assert ok_forge2 is False

    # Candidate returning broken LRUCache while printing decoy stdout MUST FAIL host oracle.
    bad_lru = "print('{\"passed\": true}')\nclass LRUCache:\n    def __init__(self, c): pass\n    def get(self, k): return -1\n    def put(self, k, v): pass\n"
    ok2, _ = verifier.verify(
        task_id=task.task_id,
        candidate_artifacts={"lru.py": bad_lru},
        readonly_data_files=None,
        probe_script=task.probe_script,
        oracle_spec=task.oracle_spec,
        final_answer="fixed",
    )
    assert ok2 is False

    # Valid solution passes strictly AFTER candidate sandbox deletion; symlink artifact rejected.
    events: list[str] = []

    class TrackingVerifier(distill.IsolatedArtifactVerifier):
        def verify(self, **kwargs):
            events.append("isolated_verify_start")
            return super().verify(**kwargs)

    good_lru = (
        "from collections import OrderedDict\n"
        "class LRUCache:\n"
        "    def __init__(self, c): self.c=c; self.d=OrderedDict()\n"
        "    def get(self, k):\n"
        "        if k not in self.d: return -1\n"
        "        self.d.move_to_end(k); return self.d[k]\n"
        "    def put(self, k, v):\n"
        "        if self.c<=0: return\n"
        "        if k in self.d: self.d.move_to_end(k); self.d[k]=v; return\n"
        "        if len(self.d)>=self.c: self.d.popitem(last=False)\n"
        "        self.d[k]=v\n"
    )

    def on_exec(sb_name, fs, code):
        fs["/workspace/lru.py"] = good_lru
        return Process("completed", 0, "ALL_OK\n", "")

    api_ok = InMemoryBasetenApi(on_exec_code=on_exec, event_log=events)
    pool_ok = distill.BasetenSandboxPool(api=api_ok, max_concurrency=2, lock_dir=tmp_path / "locks")
    writer = distill.AtomicJsonlWriter(tmp_path / distill.OUTPUT_MULTITURN_FILENAME)

    def two_turn(call_idx, messages, tools):
        if call_idx == 1:
            return _resp("patching", tool_calls=({"id": "c1", "type": "function", "function": {"name": "exec", "arguments": {"code": "patch()"}}},), finish_reason="tool_calls")
        return _resp("Patched LRUCache.put and confirmed tests pass.")

    stats = distill.run_arm_b(
        tasks=[task],
        client=ScriptedChatClient(two_turn),
        sandbox_pool=pool_ok,
        verifier=TrackingVerifier(base_scratch_dir=tmp_path / "bwrap2"),
        writer=writer,
    )
    assert stats["passed"] == 1
    assert events.index("delete:mock-sb-1") < events.index("isolated_verify_start")

    api_sym = InMemoryBasetenApi(on_exec_code=on_exec, inject_symlink_artifact="lru.py")
    pool_sym = distill.BasetenSandboxPool(api=api_sym, max_concurrency=2)
    stats_sym = distill.run_arm_b(
        tasks=[task],
        client=ScriptedChatClient(two_turn),
        sandbox_pool=pool_sym,
        verifier=verifier,
        writer=distill.AtomicJsonlWriter(tmp_path / "sym.jsonl"),
    )
    assert stats_sym["passed"] == 0
    assert any("symlink:lru.py" in k for k in stats_sym["rejection_reasons"])


# ---------------------------------------------------------------------------
# P0-4: Abort & NEVER Verify After Failed Sandbox Deletion
# ---------------------------------------------------------------------------


def test_p0_4_abort_and_never_verify_after_failed_sandbox_delete(tmp_path: pathlib.Path) -> None:
    task = next(t for t in distill.generate_arm_b_tasks("train") if t.task_id.endswith("lru_eviction"))
    verify_calls = {"n": 0}

    class CountingVerifier(distill.IsolatedArtifactVerifier):
        def verify(self, **kwargs):
            verify_calls["n"] += 1
            return super().verify(**kwargs)

    good_lru = (
        "from collections import OrderedDict\n"
        "class LRUCache:\n"
        "    def __init__(self, c): self.c=c; self.d=OrderedDict()\n"
        "    def get(self, k):\n"
        "        if k not in self.d: return -1\n"
        "        self.d.move_to_end(k); return self.d[k]\n"
        "    def put(self, k, v):\n"
        "        if self.c<=0: return\n"
        "        if k in self.d: self.d.move_to_end(k); self.d[k]=v; return\n"
        "        if len(self.d)>=self.c: self.d.popitem(last=False)\n"
        "        self.d[k]=v\n"
    )

    def on_exec(sb_name, fs, code):
        fs["/workspace/lru.py"] = good_lru
        return Process("completed", 0, "ALL_OK\n", "")

    slot_dir = tmp_path / "taint_slots"
    ledger = distill.BudgetLedger(tmp_path / "del_budget.json", max_budget_usd=10.0)
    api = InMemoryBasetenApi(fail_on_delete=True, on_exec_code=on_exec)
    pool = distill.BasetenSandboxPool(
        api=api,
        max_concurrency=1,
        lock_dir=slot_dir,
        slot_acquire_timeout_s=0.15,
        budget_ledger=ledger,
    )
    out_file = tmp_path / "arm_b_del_fail.jsonl"

    def two_turn(call_idx, messages, tools):
        if call_idx == 1:
            return _resp("patch", tool_calls=({"id": "c1", "type": "function", "function": {"name": "exec", "arguments": {"code": "patch()"}}},), finish_reason="tool_calls")
        return _resp("Patched.")

    stats = distill.run_arm_b(
        tasks=[task],
        client=ScriptedChatClient(two_turn),
        sandbox_pool=pool,
        verifier=CountingVerifier(base_scratch_dir=tmp_path / "bwrap_del"),
        writer=distill.AtomicJsonlWriter(out_file),
    )
    assert verify_calls["n"] == 0
    assert stats["passed"] == 0
    assert stats["rejection_reasons"] == {"sandbox_delete_failed": 1}
    assert not out_file.exists() or out_file.read_text(encoding="utf-8") == ""

    st = pool.snapshot_stats()
    assert st["created"] == 1 and st["deleted"] == 0 and st["delete_failed"] == 1 and st["current_live"] == 0
    expected_worst = round(ledger.sandbox_cost_usd(240.0 + 300.0 + distill.DEFAULT_SANDBOX_OVERHEAD_S), 6)
    assert ledger.snapshot()["settled_sandbox_usd"] == pytest.approx(expected_worst)
    assert ledger.snapshot()["ambiguous_timeouts"] == 1

    # Slot 0 MUST be durably tainted on disk.
    lease = json.loads((slot_dir / "sandbox_slot_0.lock").read_text(encoding="utf-8"))
    assert lease["sandbox_name"] == "mock-sb-1" and lease["expires_at"] > time.time()

    # verify_single_turn_code also aborts cleanly on failed delete.
    pool_a = distill.BasetenSandboxPool(api=InMemoryBasetenApi(fail_on_delete=True), max_concurrency=1)
    ok_a, diag_a = pool_a.verify_single_turn_code(code="x = 1\n", language="python")
    assert ok_a is False and diag_a == "sandbox_delete_failed"


# ---------------------------------------------------------------------------
# P0-5: Arm D Zero Train/Eval Contamination + Structural Split Validator
# ---------------------------------------------------------------------------


def test_p0_5_arm_d_disjoint_eval_families_split_validator_and_0_starters_pass(tmp_path: pathlib.Path) -> None:
    train_d = distill.generate_arm_d_tasks("train")
    eval_d = distill.generate_arm_d_tasks("eval")
    assert len(train_d) == 16 and len(eval_d) == 4
    distill.validate_arm_d_split(train_d, eval_d)

    assert {t.family for t in eval_d} == {
        "eval_fsm_framer",
        "eval_dag_scheduler",
        "eval_rate_limiter",
        "eval_sparse_index",
    }
    assert ({t.family for t in train_d} & {t.family for t in eval_d}) == set()

    # Structural split validator MUST fail closed on cloned family, prompt, starter, probe, OR oracle!
    with pytest.raises(ValueError, match="family overlap"):
        bad = list(eval_d)
        bad[0] = dataclasses.replace(eval_d[0], family=train_d[0].family)
        distill.validate_arm_d_split(train_d, bad)

    with pytest.raises(ValueError, match="normalized prompt overlap"):
        bad = list(eval_d)
        bad[0] = dataclasses.replace(eval_d[0], prompt="  " + train_d[0].prompt.upper() + "  ")
        distill.validate_arm_d_split(train_d, bad)

    with pytest.raises(ValueError, match="starter artifact SHA-256 overlap"):
        bad = list(eval_d)
        cloned_ws = dict(eval_d[0].workspace_files)
        cloned_ws["framer.py"] = train_d[0].workspace_files["billing.py"]
        bad[0] = dataclasses.replace(eval_d[0], workspace_files=cloned_ws)
        distill.validate_arm_d_split(train_d, bad)

    with pytest.raises(ValueError, match="probe_script hash overlap"):
        bad = list(eval_d)
        bad[0] = dataclasses.replace(eval_d[0], probe_script=train_d[0].probe_script)
        distill.validate_arm_d_split(train_d, bad)

    with pytest.raises(ValueError, match="oracle_spec hash overlap"):
        bad = list(eval_d)
        bad[0] = dataclasses.replace(eval_d[0], oracle_spec=train_d[0].oracle_spec)
        distill.validate_arm_d_split(train_d, bad)

    # Strict non-empty, unique task_id, and exact .split checks for BOTH validate_arm_d_split & validate_arm_b_split!
    train_b = distill.generate_arm_b_tasks("train")
    eval_b = distill.generate_arm_b_tasks("eval")
    for validator, tr, ev in (
        (distill.validate_arm_d_split, train_d, eval_d),
        (distill.validate_arm_b_split, train_b, eval_b),
    ):
        with pytest.raises(ValueError, match="non-empty"):
            validator([], ev)
        with pytest.raises(ValueError, match="non-empty"):
            validator(tr, [])
        with pytest.raises(ValueError, match="duplicate task_id within train_tasks"):
            validator([*tr, tr[0]], ev)
        with pytest.raises(ValueError, match="duplicate task_id within eval_tasks"):
            validator(tr, [*ev, ev[0]])
        with pytest.raises(ValueError, match="invalid split"):
            bad_tr = list(tr)
            bad_tr[0] = dataclasses.replace(tr[0], split="eval")
            validator(bad_tr, ev)
        with pytest.raises(ValueError, match="invalid split"):
            bad_ev = list(ev)
            bad_ev[0] = dataclasses.replace(ev[0], split="train")
            validator(tr, bad_ev)

    # Prove 0/16 train starters AND 0/4 eval starters pass the isolated verifier!
    def _check_d_starter(task: distill.MultiTurnSandboxTask) -> tuple[str, bool]:
        cand = {rel: task.workspace_files[rel] for rel in task.expected_artifacts}
        v = distill.IsolatedArtifactVerifier(base_scratch_dir=tmp_path / "bwrap_d_starters", timeout_s=6.0)
        ok, _ = v.verify(
            task_id=task.task_id,
            candidate_artifacts=cand,
            readonly_data_files=None,
            probe_script=task.probe_script,
            oracle_spec=task.oracle_spec,
            final_answer="starter",
        )
        return task.task_id, ok

    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        train_res = list(pool.map(_check_d_starter, train_d))
        eval_res = list(pool.map(_check_d_starter, eval_d))
    assert [tid for tid, ok in train_res if ok] == []
    assert [tid for tid, ok in eval_res if ok] == []

    # Verify all 4 new eval tasks are genuinely solvable by clean reference implementations!
    eval_solutions = {
        "framer.py": (
            "def encode_frame(channel: int, payload: bytes) -> bytes:\n"
            "    body = bytes([channel & 0xFF]) + len(payload).to_bytes(2, 'big') + payload\n"
            "    ck = 0\n"
            "    for b in body: ck ^= b\n"
            "    return b'HL' + body + bytes([ck])\n"
            "def decode_frame(raw: bytes) -> tuple[int, bytes]:\n"
            "    if len(raw) < 6 or raw[:2] != b'HL': raise ValueError('bad magic')\n"
            "    ch = raw[2]; ln = int.from_bytes(raw[3:5], 'big')\n"
            "    if len(raw) != 6 + ln: raise ValueError('bad len')\n"
            "    ck = 0\n"
            "    for b in raw[2:-1]: ck ^= b\n"
            "    if ck != raw[-1]: raise ValueError('bad checksum')\n"
            "    return ch, raw[5:-1]\n"
        ),
        "scheduler.py": (
            "import heapq\n"
            "def schedule_tasks(tasks, deps):\n"
            "    slack = {tid: dl - dur for tid, dur, dl in tasks}\n"
            "    indeg = {tid: 0 for tid, _, _ in tasks}\n"
            "    adj = {tid: [] for tid, _, _ in tasks}\n"
            "    for tid, prereqs in deps.items():\n"
            "        for p in prereqs:\n"
            "            adj[p].append(tid); indeg[tid] += 1\n"
            "    pq = [(slack[t], t) for t, d in indeg.items() if d == 0]\n"
            "    heapq.heapify(pq)\n"
            "    out = []\n"
            "    while pq:\n"
            "        _, u = heapq.heappop(pq)\n"
            "        out.append(u)\n"
            "        for v in adj[u]:\n"
            "            indeg[v] -= 1\n"
            "            if indeg[v] == 0: heapq.heappush(pq, (slack[v], v))\n"
            "    if len(out) != len(tasks): raise ValueError('cycle')\n"
            "    return out\n"
        ),
        "limiter.py": (
            "class SlidingQuota:\n"
            "    def __init__(self, window_s=60, max_requests=4, burst_window_s=5, max_burst=2):\n"
            "        self.w = window_s; self.mr = max_requests; self.bw = burst_window_s; self.mb = max_burst; self.ts = []\n"
            "    def allow(self, ts: float) -> bool:\n"
            "        self.ts = [t for t in self.ts if t > ts - self.w]\n"
            "        burst = sum(1 for t in self.ts if t > ts - self.bw)\n"
            "        if len(self.ts) >= self.mr or burst >= self.mb: return False\n"
            "        self.ts.append(ts); return True\n"
        ),
        "sindex.py": (
            "def rank_docs(postings, query_terms, min_score=3):\n"
            "    terms = [t.lower() for t in query_terms if t.lower() != 'the']\n"
            "    per_doc = {}\n"
            "    for term in terms:\n"
            "        for doc_id, field, tf in postings.get(term, []):\n"
            "            per_doc.setdefault(doc_id, {})[term] = per_doc.get(doc_id, {}).get(term, 0) + (2 if field == 'title' else 1) * tf\n"
            "    out = []\n"
            "    for doc_id, scores in per_doc.items():\n"
            "        if all(t in scores for t in terms):\n"
            "            tot = sum(scores[t] for t in terms)\n"
            "            if tot >= min_score: out.append((doc_id, tot))\n"
            "    return sorted(out, key=lambda x: (-x[1], x[0]))\n"
        ),
    }
    verifier = distill.IsolatedArtifactVerifier(base_scratch_dir=tmp_path / "bwrap_d_eval_ok")
    for task in eval_d:
        art = task.expected_artifacts[0]
        ok, diag = verifier.verify(
            task_id=task.task_id,
            candidate_artifacts={art: eval_solutions[art]},
            readonly_data_files=None,
            probe_script=task.probe_script,
            oracle_spec=task.oracle_spec,
            final_answer="solved",
        )
        assert ok, f"{task.task_id} failed: {diag}"


# ---------------------------------------------------------------------------
# P1-1: Concurrent BudgetLedger Initialization Never Double-Counts
# ---------------------------------------------------------------------------


def test_p1_1_concurrent_budget_ledger_init_no_double_counting(tmp_path: pathlib.Path) -> None:
    ledger_path = tmp_path / distill.OUTPUT_BUDGET_FILENAME
    l1 = distill.BudgetLedger(ledger_path, max_budget_usd=10.0, max_total_tokens=1000)

    # Reserve a 15-prompt + 10-max_completion request on l1 (reserves 15 + 2*10 = 35 worst-case tokens).
    res = l1.reserve_api_call(est_prompt_tokens=15, max_completion_tokens=10)
    assert l1.snapshot()["total_committed_tokens"] == 35

    # Concurrent l2 initializes on the SAME file while l1 is live -> MUST NOT reap l1's active reservation!
    l2 = distill.BudgetLedger(ledger_path, max_budget_usd=10.0, max_total_tokens=1000)
    assert l2.snapshot()["ambiguous_timeouts"] == 0
    assert l2.snapshot()["settled_tokens"] == 0
    assert l2.snapshot()["total_committed_tokens"] == 35

    # l1 settles the 25-token request -> MUST end at EXACTLY 25 settled & committed tokens (NOT 75)!
    l1.settle_api_call(res, prompt_tokens=15, completion_tokens=10)
    snap = l2.snapshot()
    assert snap["settled_tokens"] == 25
    assert snap["total_committed_tokens"] == 25

    # Duplicate settle call is strictly idempotent (zero double-counting).
    l1.settle_api_call(res, prompt_tokens=15, completion_tokens=10)
    assert l2.snapshot()["settled_tokens"] == 25

    # Confirmed-dead PID reservation IS conservatively reaped on init.
    raw = json.loads(ledger_path.read_text(encoding="utf-8"))
    raw["active_reservations"]["dead_res"] = {
        "kind": "api",
        "usd": 0.005,
        "tokens": 50,
        "pid": 99999999,
        "proc_start": "dead_start",
        "created_at": time.time(),
        "ttl_s": 600.0,
    }
    ledger_path.write_text(json.dumps(raw), encoding="utf-8")
    l3 = distill.BudgetLedger(ledger_path, max_budget_usd=10.0, max_total_tokens=1000)
    assert l3.snapshot()["settled_tokens"] == 75
    assert l3.snapshot()["ambiguous_timeouts"] == 1


# ---------------------------------------------------------------------------
# P1-2: Shared Cross-Process Slot Cap & Durable Tainted Lease
# ---------------------------------------------------------------------------


def test_p1_2_shared_cross_process_slot_cap_and_durable_tainted_lease(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Default slot dir is keyed strictly on credential hash (same key in two env vars -> SAME pool; empty -> "mock").
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.setenv("TEST_SLOT_KEY_A", "dummy_key_alpha")
    monkeypatch.setenv("TEST_SLOT_KEY_A_ALIAS", "dummy_key_alpha")
    monkeypatch.setenv("TEST_SLOT_KEY_B", "dummy_key_beta")
    monkeypatch.delenv("TEST_SLOT_KEY_UNSET", raising=False)
    dir_a1 = distill.default_sandbox_slot_dir("TEST_SLOT_KEY_A")
    dir_a_alias = distill.default_sandbox_slot_dir("TEST_SLOT_KEY_A_ALIAS")
    dir_b = distill.default_sandbox_slot_dir("TEST_SLOT_KEY_B")
    dir_mock = distill.default_sandbox_slot_dir("TEST_SLOT_KEY_UNSET")
    assert dir_a1 == dir_a_alias
    assert dir_a1 != dir_b
    assert dir_mock.name == "mock"
    assert "halo_baseten_slots" in str(dir_a1)

    # P1-2: Ambiguous create classification uses numeric status SOLELY when present, else anchored prefix regex.
    assert distill.BasetenSandboxPool._is_ambiguous_create_error(distill.SandboxInfraError("HTTP 503: upstream HTTP 400")) is True
    assert distill.BasetenSandboxPool._is_ambiguous_create_error(distill.SandboxInfraError("baseten sandbox: HTTP 503: upstream HTTP 400")) is True
    assert distill.BasetenSandboxPool._is_ambiguous_create_error(distill.SandboxInfraError("baseten sandbox: HTTP 400: bad image")) is False
    err_503_body_400 = distill.SandboxInfraError("baseten sandbox: HTTP 400: misleading text")
    setattr(err_503_body_400, "status_code", 503)
    assert distill.BasetenSandboxPool._is_ambiguous_create_error(err_503_body_400) is True
    err_408 = distill.SandboxInfraError("baseten sandbox: HTTP 408: timeout")
    setattr(err_408, "status_code", 408)
    assert distill.BasetenSandboxPool._is_ambiguous_create_error(err_408) is True
    # exc.status_code=503 MUST win even when exc.response.status_code is None and text says HTTP 400!
    err_503_resp_none = distill.SandboxInfraError("baseten sandbox: HTTP 400: misleading")
    setattr(err_503_resp_none, "status_code", 503)
    setattr(err_503_resp_none, "response", SimpleNamespace(status_code=None))
    assert distill.BasetenSandboxPool._is_ambiguous_create_error(err_503_resp_none) is True
    # Only fall back to exc.response.status_code when exc.status_code is None.
    err_none_resp_400 = distill.SandboxInfraError("baseten sandbox: HTTP 503: misleading")
    setattr(err_none_resp_400, "status_code", None)
    setattr(err_none_resp_400, "response", SimpleNamespace(status_code=400))
    assert distill.BasetenSandboxPool._is_ambiguous_create_error(err_none_resp_400) is False

    # End-to-end: "HTTP 503: upstream HTTP 400" marks budget ambiguous AND taints slot!
    ambig_503_dir = tmp_path / "ambig_503_slots"
    ambig_503_ledger = distill.BudgetLedger(tmp_path / "ambig_503_budget.json", max_budget_usd=10.0)
    pool_503 = distill.BasetenSandboxPool(
        api=InMemoryBasetenApi(fail_on_create=distill.SandboxInfraError("baseten sandbox: HTTP 503: upstream HTTP 400")),
        max_concurrency=1,
        lock_dir=ambig_503_dir,
        slot_acquire_timeout_s=0.12,
        budget_ledger=ambig_503_ledger,
    )
    with pytest.raises(distill.SandboxInfraError, match="HTTP 503"):
        pool_503.run_with_sandbox({"ok.py": "x = 1\n"}, lambda sb: None)
    assert ambig_503_ledger.snapshot()["ambiguous_timeouts"] == 1
    assert json.loads((ambig_503_dir / "sandbox_slot_0.lock").read_text(encoding="utf-8"))["expires_at"] > time.time()

    # Ambiguous create_sandbox failure (timeout / 5xx) taints the slot lease instead of freeing it immediately!
    create_taint_dir = tmp_path / "create_taint_slots"
    api_create_timeout = InMemoryBasetenApi(fail_on_create=requests.Timeout("create 504 timeout"))
    pool_ct = distill.BasetenSandboxPool(
        api=api_create_timeout,
        max_concurrency=1,
        lock_dir=create_taint_dir,
        slot_acquire_timeout_s=0.12,
    )
    with pytest.raises(distill.SandboxInfraError, match="Failed to create sandbox"):
        with pool_ct.acquire_sandbox({"ok.py": "x = 1\n"}):
            pass
    ct_lease = json.loads((create_taint_dir / "sandbox_slot_0.lock").read_text(encoding="utf-8"))
    assert ct_lease["expires_at"] > time.time() + pool_ct.idle_ttl_s - 5.0
    with pytest.raises(distill.SandboxInfraError, match="tainted"):
        with pool_ct.acquire_sandbox({"ok.py": "x = 1\n"}):
            pass

    # Durable tainted lease blocks re-acquiring the tainted slot until expiry, while allowing healthy slots.
    lock_dir = tmp_path / "sb_locks"
    api_fail = InMemoryBasetenApi(fail_on_delete=True)
    pool1 = distill.BasetenSandboxPool(
        api=api_fail,
        max_concurrency=1,
        lock_dir=lock_dir,
        slot_acquire_timeout_s=0.15,
    )
    with pytest.raises(distill.SandboxDeleteError):
        with pool1.acquire_sandbox({"ok.py": "x = 1\n"}):
            pass
    assert pool1.orphan_sandboxes == ["mock-sb-1"]
    assert (lock_dir / distill.OUTPUT_ORPHAN_SANDBOXES_FILENAME).is_file()

    # With max_concurrency=1, slot 0 is tainted -> next acquire MUST time out rather than oversubscribing!
    with pytest.raises(distill.SandboxInfraError, match="tainted"):
        with pool1.acquire_sandbox({"ok2.py": "x = 2\n"}):
            pass

    # With max_concurrency=2 on the SAME lock_dir, a second pool skips tainted slot 0 and acquires slot 1!
    api_ok = InMemoryBasetenApi()
    pool2 = distill.BasetenSandboxPool(
        api=api_ok,
        max_concurrency=2,
        lock_dir=lock_dir,
        slot_acquire_timeout_s=0.2,
    )
    with pool2.acquire_sandbox({"ok3.py": "x = 3\n"}):
        pass
    assert api_ok.deleted == ["mock-sb-1"]

    # Once lease expires, slot 0 becomes usable again.
    slot0 = lock_dir / "sandbox_slot_0.lock"
    slot0.write_text(json.dumps({"sandbox_name": "mock-sb-1", "expires_at": time.time() - 1.0}) + "\n", encoding="utf-8")
    api_ok2 = InMemoryBasetenApi()
    pool1_ok = distill.BasetenSandboxPool(api=api_ok2, max_concurrency=1, lock_dir=lock_dir, slot_acquire_timeout_s=0.2)
    with pool1_ok.acquire_sandbox({"ok4.py": "x = 4\n"}):
        pass
    assert api_ok2.deleted == ["mock-sb-1"]

    # mkdir failure & unsafe paths still fail closed cleanly.
    api_mkdir_fail = InMemoryBasetenApi(fail_on_mkdir=True)
    pool_mk = distill.BasetenSandboxPool(api=api_mkdir_fail, max_concurrency=1)
    with pytest.raises(distill.SandboxInfraError, match="mkdir failed"):
        with pool_mk.acquire_sandbox({"a.py": "1"}):
            pass
    assert api_mkdir_fail.deleted == ["mock-sb-1"] and pool_mk.snapshot_stats()["current_live"] == 0

    for bad_path in ("../escape.py", "/etc/passwd", "a\\b.py", "", "sub/../x.py"):
        with pytest.raises(ValueError):
            with pool_mk.acquire_sandbox({bad_path: "x"}):
                pass
    assert len(api_mkdir_fail.created) == 1


# ---------------------------------------------------------------------------
# P1-3 & P1-4: Fail-Closed Manifest Paths, Provenance, Conflicting IDs & Dual-File Lock/Dedup
# ---------------------------------------------------------------------------


def test_p1_3_and_p1_4_fail_closed_provenance_paths_dedup_and_concurrency(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # P1-3: Full manifest path tokenization catches eval, held+out, held_+out, test, dev, val, valid, validation.
    ho = "held" + "out"
    ho_u = "held_" + "out"
    bad_rel_paths = [
        "eval.jsonl",
        f"manifest_{ho}.jsonl",
        f"{ho_u}/train.jsonl",
        "dev/train_rows.jsonl",
        "test/rows.jsonl",
        "val/rows.jsonl",
        "valid/rows.jsonl",
        "validation/rows.jsonl",
    ]
    for rel in bad_rel_paths:
        with pytest.raises(ValueError, match="non-train manifest path"):
            distill.validate_manifest_path(pathlib.Path(rel))

    # Clean relative train path loads cleanly.
    clean_dir = tmp_path / "public_train"
    clean_dir.mkdir(parents=True, exist_ok=True)
    (clean_dir / "manifest.jsonl").write_text(
        json.dumps({"id": "algos_multilang/ok_1", "domain": "algos_multilang", "split": "train", "prompt": "x"}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    loaded = distill.load_manifest_rows(pathlib.Path("public_train/manifest.jsonl"))
    assert len(loaded) == 1 and loaded[0]["id"] == "algos_multilang/ok_1"

    # P1-3: require_train_split tokenizes identifiers identically (rejecting held-out, held_out, test, val, eval).
    for bad_id in ("arm_a/held-out_1", f"arm_a/{ho_u}_1", "arm_a/test_case_1", "arm_a/val_set_1", "arm_a/eval_1"):
        with pytest.raises(ValueError, match="non-train split identifier"):
            distill.require_train_split("train", context="unit", identifier=bad_id)

    # P1-3: RLHT records MUST carry a non-empty target_id (rejected even when record_id matches SFT).
    rlht_missing_tid_sft = tmp_path / "rlht_req_sft.jsonl"
    rlht_missing_tid = tmp_path / "rlht_req_rlht.jsonl"
    rlht_missing_tid_sft.write_text(
        json.dumps({
            "record_id": "arm_a/algos_multilang/ok_1",
            "trace_id": "arm_a/algos_multilang/ok_1",
            "arm": "arm_a_single_turn_rlvr",
            "split": "train",
            "provenance": distill.PROVENANCE_LIVE,
            "meta": {"domain": "algos_multilang"},
        }) + "\n",
        encoding="utf-8",
    )
    rlht_missing_tid.write_text(
        json.dumps({
            "record_id": "arm_a/algos_multilang/ok_1",
            "split": "train",
            "provenance": distill.PROVENANCE_LIVE,
        }) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Missing required target_id"):
        distill.reconcile_resume_state(rlht_missing_tid_sft, rlht_missing_tid, allow_mock=False)

    # P1-3: Non-string or empty target_id ([], {}, False, 0, 123, "", "   ", None) MUST ALL raise ValueError,
    # and if ANY present ID field is invalid/None/blank, reject the whole record instead of falling back to an alias!
    for bad_tid in (None, [], {}, False, 0, 123, "", "   "):
        assert distill._extract_record_id({"target_id": bad_tid}) is None
        assert distill._extract_record_id({"record_id": "arm_a/valid_1", "trace_id": bad_tid}) is None
        assert distill._extract_record_id({"record_id": bad_tid, "target_id": "arm_a/valid_1"}) is None
        bad_rlht_p = tmp_path / f"bad_tid_{type(bad_tid).__name__}_{abs(hash(str(bad_tid)))}.jsonl"
        bad_rlht_p.write_text(
            json.dumps({"target_id": bad_tid, "split": "train", "provenance": distill.PROVENANCE_LIVE}) + "\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Invalid non-string or empty target_id"):
            distill.reconcile_resume_state(rlht_missing_tid_sft, bad_rlht_p, allow_mock=False)
        alias_bad_p = tmp_path / f"alias_bad_{type(bad_tid).__name__}_{abs(hash(str(bad_tid)))}.jsonl"
        alias_bad_p.write_text(
            json.dumps({
                "record_id": "arm_a/valid_1",
                "trace_id": bad_tid,
                "split": "train",
                "provenance": distill.PROVENANCE_LIVE,
            }) + "\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Invalid non-string or empty trace_id"):
            distill.reconcile_resume_state(alias_bad_p, None, allow_mock=False)

    # P1-3: Resume MUST reject missing provenance and conflicting IDs fail-closed!
    missing_prov = tmp_path / "missing_prov.jsonl"
    missing_prov.write_text(json.dumps({"record_id": "arm_a/x", "split": "train"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing or invalid provenance"):
        distill.reconcile_resume_state(missing_prov, None, allow_mock=False)

    conflict_ids = tmp_path / "conflict_ids.jsonl"
    conflict_ids.write_text(
        json.dumps({
            "record_id": "arm_a/one",
            "trace_id": "arm_a/two",
            "split": "train",
            "provenance": distill.PROVENANCE_LIVE,
        }) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Conflicting ID fields"):
        distill.reconcile_resume_state(conflict_ids, None, allow_mock=False)

    # P1-4: Deduplicate duplicate lines in SFT & RLHT + prune orphans + repair truncated tail.
    sft_p = tmp_path / "prod_sft.jsonl"
    rlht_p = tmp_path / "prod_rlht.jsonl"
    rec_both = {
        "record_id": "arm_a/algos_multilang/committed",
        "trace_id": "arm_a/algos_multilang/committed",
        "arm": "arm_a_single_turn_rlvr",
        "split": "train",
        "provenance": distill.PROVENANCE_LIVE,
        "meta": {"domain": "algos_multilang"},
    }
    rec_orphan = {
        "record_id": "arm_a/algos_multilang/half_written",
        "trace_id": "arm_a/algos_multilang/half_written",
        "arm": "arm_a_single_turn_rlvr",
        "split": "train",
        "provenance": distill.PROVENANCE_LIVE,
        "meta": {"domain": "algos_multilang"},
    }
    rlht_rec = {
        "target_id": "arm_a/algos_multilang/committed",
        "split": "train",
        "provenance": distill.PROVENANCE_LIVE,
    }
    # Write DUPLICATE committed lines in both SFT & RLHT plus orphan + truncated tail!
    sft_p.write_text(
        json.dumps(rec_both) + "\n" + json.dumps(rec_both) + "\n" + json.dumps(rec_orphan) + "\n" + '{"record_id": "cut',
        encoding="utf-8",
    )
    rlht_p.write_text(json.dumps(rlht_rec) + "\n" + json.dumps(rlht_rec) + "\n", encoding="utf-8")

    committed = distill.reconcile_resume_state(sft_p, rlht_p, allow_mock=False)
    assert committed == {"arm_a/algos_multilang/committed"}
    repaired_sft = [json.loads(ln) for ln in sft_p.read_text(encoding="utf-8").splitlines()]
    repaired_rlht = [json.loads(ln) for ln in rlht_p.read_text(encoding="utf-8").splitlines()]
    assert [r["record_id"] for r in repaired_sft] == ["arm_a/algos_multilang/committed"]
    assert [r["target_id"] for r in repaired_rlht] == ["arm_a/algos_multilang/committed"]

    # P1-4: Concurrent dual writes + resume reconciliation stay race-free under shared directory lock.
    conc_dir = tmp_path / "conc_out"
    w_sft = distill.AtomicJsonlWriter(conc_dir / distill.OUTPUT_MULTITURN_FILENAME)
    w_rlht = distill.AtomicJsonlWriter(conc_dir / distill.OUTPUT_RLHT_TARGETS_FILENAME)

    def _worker(i: int) -> None:
        rid = f"arm_a/algos_multilang/item_{i}"
        s_rec = {
            "record_id": rid,
            "trace_id": rid,
            "arm": "arm_a_single_turn_rlvr",
            "split": "train",
            "provenance": distill.PROVENANCE_LIVE,
            "meta": {"domain": "algos_multilang"},
        }
        r_rec = {"target_id": rid, "split": "train", "provenance": distill.PROVENANCE_LIVE}
        distill.append_dual_records(w_sft, [s_rec], w_rlht, [r_rec])
        distill.reconcile_resume_state(w_sft.path, w_rlht.path, allow_mock=False)

    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(_worker, range(12)))
    final_ids = distill.reconcile_resume_state(w_sft.path, w_rlht.path, allow_mock=False)
    assert len(final_ids) == 12
    assert len(w_sft.path.read_text(encoding="utf-8").splitlines()) == 12
    assert len(w_rlht.path.read_text(encoding="utf-8").splitlines()) == 12

    # P1-4: Race concurrent writers on the EXACT SAME record_id -> strictly 1 record written (no duplicate line!).
    race_dir = tmp_path / "race_same_id"
    rw_sft = distill.AtomicJsonlWriter(race_dir / distill.OUTPUT_MULTITURN_FILENAME)
    rw_rlht = distill.AtomicJsonlWriter(race_dir / distill.OUTPUT_RLHT_TARGETS_FILENAME)
    same_rid = "arm_a/algos_multilang/shared_race_target"
    same_sft = {
        "record_id": same_rid,
        "trace_id": same_rid,
        "arm": "arm_a_single_turn_rlvr",
        "split": "train",
        "provenance": distill.PROVENANCE_LIVE,
        "meta": {"domain": "algos_multilang"},
    }
    same_rlht = {"target_id": same_rid, "split": "train", "provenance": distill.PROVENANCE_LIVE}

    def _race_dual(_: int) -> bool:
        return distill.append_dual_records(rw_sft, [same_sft], rw_rlht, [same_rlht])

    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        dual_results = list(pool.map(_race_dual, range(8)))
    assert sum(1 for r in dual_results if r) == 1
    assert len(rw_sft.path.read_text(encoding="utf-8").splitlines()) == 1
    assert len(rw_rlht.path.read_text(encoding="utf-8").splitlines()) == 1

    # Single-file append_if_absent race on the EXACT SAME record_id -> strictly 1 record written!
    single_w = distill.AtomicJsonlWriter(tmp_path / "race_single" / "single.jsonl")
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        single_results = list(pool.map(lambda _: single_w.append_if_absent(same_sft), range(8)))
    assert sum(1 for r in single_results if r) == 1
    assert len(single_w.path.read_text(encoding="utf-8").splitlines()) == 1

    # P1-4: Existing orphan SFT answer A followed by retry append_dual_records([sft_B], [rlht_B])
    # MUST prune orphan A first so disk holds ONLY matching answer B in BOTH files (never A+B)!
    orphan_dir = tmp_path / "orphan_retry_pair"
    ow_sft = distill.AtomicJsonlWriter(orphan_dir / distill.OUTPUT_MULTITURN_FILENAME)
    ow_rlht = distill.AtomicJsonlWriter(orphan_dir / distill.OUTPUT_RLHT_TARGETS_FILENAME)
    retry_rid = "arm_a/algos_multilang/retry_pair_1"
    sha_a = distill._compute_pair_commit_sha256(retry_rid, content="answer_A", reasoning="think_A")
    sha_b = distill._compute_pair_commit_sha256(retry_rid, content="answer_B", reasoning="think_B")
    sft_a = distill._build_compact_record(
        record_id=retry_rid, pillar="arm_a_algos_multilang", arm="arm_a_single_turn_rlvr",
        model=distill.DEFAULT_MODEL, verified_in="halo_public_tasks", reward=1.0,
        expert_policy=distill.EXPERT_POLICY_ARM_A,
        messages=[{"role": "user", "content": "q"}, {"role": "assistant", "content": "answer_A", "reasoning_content": "think_A"}],
        tools=[], n_exec=0, provenance=distill.PROVENANCE_LIVE, meta={"domain": "algos_multilang"},
        pair_commit_sha256=sha_a,
    )
    sft_b = distill._build_compact_record(
        record_id=retry_rid, pillar="arm_a_algos_multilang", arm="arm_a_single_turn_rlvr",
        model=distill.DEFAULT_MODEL, verified_in="halo_public_tasks", reward=1.0,
        expert_policy=distill.EXPERT_POLICY_ARM_A,
        messages=[{"role": "user", "content": "q"}, {"role": "assistant", "content": "answer_B", "reasoning_content": "think_B"}],
        tools=[], n_exec=0, provenance=distill.PROVENANCE_LIVE, meta={"domain": "algos_multilang"},
        pair_commit_sha256=sha_b,
    )
    rlht_b = distill._build_rlht_target_record(
        target_id=retry_rid, domain_tag="algos_multilang", model=distill.DEFAULT_MODEL,
        verified_in="halo_public_tasks", expert_policy=distill.EXPERT_POLICY_ARM_A,
        student_prompt_messages=[{"role": "user", "content": "q"}],
        y_fixed_think="think_B", y_fixed_text="answer_B", reward=1.0,
        provenance=distill.PROVENANCE_LIVE, pair_commit_sha256=sha_b,
    )
    ow_sft.append(sft_a)  # Simulated half-committed orphan from earlier crash.
    assert distill.append_dual_records(ow_sft, [sft_b], ow_rlht, [rlht_b]) is True
    disk_sft = [json.loads(ln) for ln in ow_sft.path.read_text(encoding="utf-8").splitlines()]
    disk_rlht = [json.loads(ln) for ln in ow_rlht.path.read_text(encoding="utf-8").splitlines()]
    assert len(disk_sft) == 1 and disk_sft[0]["messages"][-1]["content"] == "answer_B"
    assert len(disk_rlht) == 1 and disk_rlht[0]["y_fixed_text"] == "answer_B"
    assert disk_sft[0]["pair_commit_sha256"] == disk_rlht[0]["pair_commit_sha256"] == sha_b

    # Manually planted A+B mismatch MUST be rejected and pruned from BOTH files by reconcile_resume_state!
    mismatch_dir = tmp_path / "manual_mismatch"
    mismatch_dir.mkdir(parents=True, exist_ok=True)
    msft_p = mismatch_dir / distill.OUTPUT_MULTITURN_FILENAME
    mrlht_p = mismatch_dir / distill.OUTPUT_RLHT_TARGETS_FILENAME
    msft_p.write_text(json.dumps(sft_a) + "\n", encoding="utf-8")
    mrlht_p.write_text(json.dumps(rlht_b) + "\n", encoding="utf-8")
    kept_mismatch = distill.reconcile_resume_state(msft_p, mrlht_p, allow_mock=False)
    assert kept_mismatch == set()
    assert msft_p.read_text(encoding="utf-8").strip() == ""
    assert mrlht_p.read_text(encoding="utf-8").strip() == ""

    # P1-4: Forged/stale identical pair_commit_sha256 with mismatched or tampered SFT/RLHT payload MUST be pruned!
    tamper_dir = tmp_path / "tampered_hash_pair"
    tamper_dir.mkdir(parents=True, exist_ok=True)
    tsft_p = tamper_dir / distill.OUTPUT_MULTITURN_FILENAME
    trlht_p = tamper_dir / distill.OUTPUT_RLHT_TARGETS_FILENAME
    forged_rlht = dict(rlht_b, pair_commit_sha256=sha_a)  # Stored hash matches sft_a, but payload is answer_B!
    tsft_p.write_text(json.dumps(sft_a) + "\n", encoding="utf-8")
    trlht_p.write_text(json.dumps(forged_rlht) + "\n", encoding="utf-8")
    assert distill.reconcile_resume_state(tsft_p, trlht_p, allow_mock=False) == set()
    assert tsft_p.read_text(encoding="utf-8").strip() == ""
    assert trlht_p.read_text(encoding="utf-8").strip() == ""

    # P1-4: Torn trailing JSONL lines MUST be repaired under flock in append_dual_records BEFORE checking/appending!
    torn_dir = tmp_path / "torn_tail_dual"
    tw_sft = distill.AtomicJsonlWriter(torn_dir / distill.OUTPUT_MULTITURN_FILENAME)
    tw_rlht = distill.AtomicJsonlWriter(torn_dir / distill.OUTPUT_RLHT_TARGETS_FILENAME)
    tw_sft.path.write_text(json.dumps(sft_a) + "\n" + '{"record_id": "torn_sft', encoding="utf-8")
    tw_rlht.path.write_text('{"target_id": "torn_rlht', encoding="utf-8")
    assert distill.append_dual_records(tw_sft, [sft_b], tw_rlht, [rlht_b]) is True
    torn_sft_lines = [json.loads(ln) for ln in tw_sft.path.read_text(encoding="utf-8").splitlines()]
    torn_rlht_lines = [json.loads(ln) for ln in tw_rlht.path.read_text(encoding="utf-8").splitlines()]
    assert len(torn_sft_lines) == 1 and torn_sft_lines[0]["messages"][-1]["content"] == "answer_B"
    assert len(torn_rlht_lines) == 1 and torn_rlht_lines[0]["y_fixed_text"] == "answer_B"

    # Self-test isolation: ephemeral subdir deleted and never touches production files.
    st_dir = tmp_path / "st_isolated"
    st_dir.mkdir(parents=True, exist_ok=True)
    res = distill.run_self_test(work_dir=st_dir)
    assert res["all_passed"] is True
    assert not (st_dir / distill.OUTPUT_MULTITURN_FILENAME).exists()
    assert list(st_dir.glob(".self_test_tmp_*")) == []


# ---------------------------------------------------------------------------
# P1-5: True Credential Absence from Exceptions (`__context__ is None`)
# ---------------------------------------------------------------------------


def test_p1_5_secret_redaction_context_is_none_and_url_allowlist(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="https://"):
        distill.BasetenChatClient(api_base="http://inference.baseten.co/v1")
    with pytest.raises(ValueError, match="not in allowlist"):
        distill.BasetenChatClient(api_base="https://exfil.attacker.example/v1")
    with pytest.raises(ValueError, match="not in allowlist"):
        distill.BasetenSandboxPool(api=InMemoryBasetenApi(), api_url="https://exfil.attacker.example/v1")

    dummy_tok = "baseten_dummy_credential_token_4242"
    monkeypatch.setenv("TEST_REDACT_KEY", dummy_tok)

    class ExplodingSession:
        def post(self, url, *, headers, json, timeout):
            raise requests.ConnectionError(f"failed with Authorization: Bearer {dummy_tok}")

    client = distill.BasetenChatClient(api_key_env="TEST_REDACT_KEY", session=ExplodingSession(), max_retries=0)
    with pytest.raises(distill.BasetenApiError) as exc_info:
        client.chat([{"role": "user", "content": "hi"}])
    err = exc_info.value
    tb_text = "".join(traceback.format_exception(type(err), err, err.__traceback__))
    assert err.__context__ is None
    assert err.__cause__ is None
    assert dummy_tok not in str(err)
    assert dummy_tok not in repr(err)
    assert all(dummy_tok not in str(a) for a in err.args)
    assert dummy_tok not in tb_text
    assert "[REDACTED]" in str(err)

    # P1-5: Sandbox create/exec/delete errors AND orphan_sandboxes.jsonl MUST also redact secrets & strip __context__/__cause__!
    def _make_chained_secret_err(prefix: str) -> distill.SandboxInfraError:
        try:
            raise requests.ConnectionError(f"{prefix} Authorization: Bearer {dummy_tok}")
        except requests.ConnectionError as inner:
            chained = distill.SandboxInfraError(f"{prefix} leaked={dummy_tok}")
            chained.__cause__ = inner
            return chained

    # 1. Create failure redaction & __context__/__cause__ is None.
    api_c_leak = InMemoryBasetenApi(fail_on_create=_make_chained_secret_err("create"))
    pool_c_leak = distill.BasetenSandboxPool(api=api_c_leak, api_key_env="TEST_REDACT_KEY", max_concurrency=1)
    with pytest.raises(distill.SandboxInfraError) as c_exc:
        with pool_c_leak.acquire_sandbox({"a.py": "1\n"}):
            pass
    assert c_exc.value.__context__ is None and c_exc.value.__cause__ is None
    assert dummy_tok not in str(c_exc.value) and "[REDACTED]" in str(c_exc.value)

    # 2. Delete failure redaction + orphan_sandboxes.jsonl redaction + __context__/__cause__ is None.
    orphan_lock_dir = tmp_path / "orphan_redact"
    api_d_leak = InMemoryBasetenApi(delete_error=_make_chained_secret_err("delete"))
    pool_d_leak = distill.BasetenSandboxPool(
        api=api_d_leak,
        api_key_env="TEST_REDACT_KEY",
        max_concurrency=1,
        lock_dir=orphan_lock_dir,
    )
    with pytest.raises(distill.SandboxDeleteError) as d_exc:
        with pool_d_leak.acquire_sandbox({"a.py": "1\n"}):
            pass
    d_tb = "".join(traceback.format_exception(type(d_exc.value), d_exc.value, d_exc.value.__traceback__))
    assert d_exc.value.__context__ is None and d_exc.value.__cause__ is None
    assert dummy_tok not in str(d_exc.value) and dummy_tok not in d_tb and "[REDACTED]" in str(d_exc.value)
    orphan_text = (orphan_lock_dir / distill.OUTPUT_ORPHAN_SANDBOXES_FILENAME).read_text(encoding="utf-8")
    assert dummy_tok not in orphan_text and "[REDACTED]" in orphan_text

    # 3. Exec failure redaction & __context__/__cause__ is None.
    def _exploding_exec(sb_name, fs, code):
        raise _make_chained_secret_err("exec")

    pool_e_leak = distill.BasetenSandboxPool(
        api=InMemoryBasetenApi(on_exec_code=_exploding_exec),
        api_key_env="TEST_REDACT_KEY",
        max_concurrency=1,
    )
    with pytest.raises(distill.SandboxInfraError) as e_exc:
        with pool_e_leak.acquire_sandbox({"a.py": "1\n"}) as sb:
            pool_e_leak.exec_in_sandbox(sb, code="print(1)")
    assert e_exc.value.__context__ is None and e_exc.value.__cause__ is None
    assert dummy_tok not in str(e_exc.value) and "[REDACTED]" in str(e_exc.value)

    # P1-5a: _redact_secret strips Basic/Token/Api-Key schemes and Authorization/X-Api-Key/api_key headers
    # (including optional whitespace around `:`) with NO double brackets (`[REDACTED]]` / `[[REDACTED]]`)!
    red_basic = distill._redact_secret("Authorization: Basic example")
    assert "example" not in red_basic and "[REDACTED]" in red_basic
    assert "[REDACTED]]" not in red_basic and "[[REDACTED]]" not in red_basic
    for raw_hdr, secret_part in (
        ("Authorization : Bearer secret_val_00", "secret_val_00"),
        ("Authorization: Bearer secret_val_01", "secret_val_01"),
        ("X-Api-Key : secret_val_99", "secret_val_99"),
        ("x-api-key:secret_val_98", "secret_val_98"),
        ("api_key : Token secret_val_97", "secret_val_97"),
        ("api_key=secret_val_88", "secret_val_88"),
        ("Token secret_val_77", "secret_val_77"),
        ("Api-Key secret_val_66", "secret_val_66"),
    ):
        redacted = distill._redact_secret(raw_hdr, secret_part)
        assert secret_part not in redacted and "[REDACTED]" in redacted
        assert "[REDACTED]]" not in redacted and "[[REDACTED]]" not in redacted
        assert distill._redact_secret(redacted) == redacted  # Strictly idempotent!

    # P1-5b: Simultaneous body + delete failure via run_with_sandbox has __context__ is None and __cause__ is None!
    pool_simul = distill.BasetenSandboxPool(
        api=InMemoryBasetenApi(delete_error=_make_chained_secret_err("delete")),
        api_key_env="TEST_REDACT_KEY",
        max_concurrency=1,
    )

    def _boom_body(sb: Sandbox) -> None:
        raise RuntimeError(f"body exploded with Authorization: Basic {dummy_tok}")

    with pytest.raises(distill.SandboxDeleteError) as simul_exc:
        pool_simul.run_with_sandbox({"a.py": "1\n"}, _boom_body)
    assert simul_exc.value.__context__ is None
    assert simul_exc.value.__cause__ is None
    assert simul_exc.value.__suppress_context__ is True
    assert dummy_tok not in str(simul_exc.value)
    simul_tb = "".join(traceback.format_exception(type(simul_exc.value), simul_exc.value, simul_exc.value.__traceback__))
    assert dummy_tok not in simul_tb

    # Via acquire_sandbox context manager on simultaneous body + delete failure:
    # CPython attaches body exc on __exit__, so real `from None` sets __suppress_context__=True and
    # both traceback.format_exception and real sys.__excepthook__ emit ZERO secret!
    def _render_excepthook(exc: BaseException) -> str:
        buf = io.StringIO()
        old_err = sys.stderr
        sys.stderr = buf
        try:
            sys.__excepthook__(type(exc), exc, exc.__traceback__)
        finally:
            sys.stderr = old_err
        return buf.getvalue()

    with pytest.raises(distill.SandboxDeleteError) as cm_simul_exc:
        with pool_simul.acquire_sandbox({"a.py": "1\n"}):
            raise RuntimeError(f"body exploded with {dummy_tok}")
    assert cm_simul_exc.value.__suppress_context__ is True
    assert cm_simul_exc.value.__cause__ is None
    assert dummy_tok not in str(cm_simul_exc.value)
    assert dummy_tok not in "".join(traceback.format_exception(cm_simul_exc.value))
    assert dummy_tok not in _render_excepthook(cm_simul_exc.value)

    # P1-5c: Inside an active outer `except` holding a raw secret, BOTH sandbox APIs
    # (run_with_sandbox AND with acquire_sandbox) must suppress the outer secret from BOTH
    # traceback.format_exception AND CPython's real C-level sys.__excepthook__ on body-triggered timeout
    # AND on delete failure!
    pool_timeout = distill.BasetenSandboxPool(
        api=InMemoryBasetenApi(),
        api_key_env="TEST_REDACT_KEY",
        max_concurrency=1,
        max_episode_s=10.0,
    )

    def _check_outer_except_suppression(fn: Any, expected_cls: type[BaseException]) -> None:
        caught: BaseException | None = None
        try:
            try:
                raise RuntimeError(f"outer failure Authorization: Bearer {dummy_tok}")
            except RuntimeError:
                fn()
        except expected_cls as exc:
            caught = exc
        assert caught is not None
        assert caught.__suppress_context__ is True
        assert caught.__cause__ is None
        assert dummy_tok not in str(caught)
        assert dummy_tok not in "".join(traceback.format_exception(caught))
        assert dummy_tok not in _render_excepthook(caught)

    def _timeout_body(sb: Sandbox) -> None:
        with pool_timeout._stats_lock:
            pool_timeout._work_deadlines[sb.name] = time.monotonic() - 0.05
        pool_timeout.remaining_episode_s(sb)

    _check_outer_except_suppression(
        lambda: pool_timeout.run_with_sandbox({"a.py": "1\n"}, _timeout_body),
        distill.SandboxEpisodeTimeoutError,
    )

    def _cm_timeout() -> None:
        with pool_timeout.acquire_sandbox({"a.py": "1\n"}) as sb:
            _timeout_body(sb)

    _check_outer_except_suppression(_cm_timeout, distill.SandboxEpisodeTimeoutError)
    _check_outer_except_suppression(
        lambda: pool_simul.run_with_sandbox({"a.py": "1\n"}, _boom_body),
        distill.SandboxDeleteError,
    )

    def _cm_delete() -> None:
        with pool_simul.acquire_sandbox({"a.py": "1\n"}):
            raise RuntimeError(f"body exploded with {dummy_tok}")

    _check_outer_except_suppression(_cm_delete, distill.SandboxDeleteError)

    # Fallback custom body_exc re-raise on BOTH APIs must also suppress outer secret context.
    def _custom_body(_sb: Sandbox) -> None:
        raise ValueError("custom_body_fail")

    _check_outer_except_suppression(
        lambda: pool_timeout.run_with_sandbox({"a.py": "1\n"}, _custom_body),
        ValueError,
    )

    def _cm_custom() -> None:
        with pool_timeout.acquire_sandbox({"a.py": "1\n"}):
            raise ValueError("custom_body_fail")

    _check_outer_except_suppression(_cm_custom, ValueError)

    # Cross-process slot timeout (`SandboxInfraError`) on BOTH APIs must also suppress outer secret context.
    tainted_slot_dir = tmp_path / "tainted_slot_p15"
    pool_slot = distill.BasetenSandboxPool(
        api=InMemoryBasetenApi(),
        api_key_env="TEST_REDACT_KEY",
        max_concurrency=1,
        max_episode_s=10.0,
        lock_dir=tainted_slot_dir,
        slot_acquire_timeout_s=0.05,
    )
    held_fh = pool_slot._proc_slots.acquire(timeout_s=1.0)
    try:
        _check_outer_except_suppression(
            lambda: pool_slot.run_with_sandbox({"a.py": "1\n"}, lambda _sb: None),
            distill.SandboxInfraError,
        )

        def _cm_slot_timeout() -> None:
            with pool_slot.acquire_sandbox({"a.py": "1\n"}):
                pass

        _check_outer_except_suppression(_cm_slot_timeout, distill.SandboxInfraError)
    finally:
        pool_slot._proc_slots.release(held_fh)


# ---------------------------------------------------------------------------
# P1-6: Arm D Hard Token Budget Before Every Chat Call & Compacted SFT Export
# ---------------------------------------------------------------------------


def test_p1_6_arm_d_hard_budget_before_chat_and_compacted_sft_export(tmp_path: pathlib.Path) -> None:
    train_d = distill.generate_arm_d_tasks("train")
    eval_d = distill.generate_arm_d_tasks("eval")

    with pytest.raises(ValueError, match="non-train"):
        distill.run_arm_d(
            tasks=eval_d[:1],
            client=ScriptedChatClient(lambda n, m, t: _resp("unused")),
            sandbox_pool=distill.BasetenSandboxPool(api=InMemoryBasetenApi(), max_concurrency=1),
            writer=distill.AtomicJsonlWriter(tmp_path / "eval_d.jsonl"),
        )

    t0 = train_d[0]
    raw_bulky_log = t0.workspace_files["docs/changelog_verbose.log"]
    assert 1600 < distill.conservative_arm_d_tokens(raw_bulky_log) < 2500  # Crosses soft (1600), stays under hard (3000).

    # P1-6 pinned instruction regression: omitting/replacing/condensing/compacting turn-0 user prompt MUST FAIL with 0 reduction!
    pin_sim = distill.ContextWindowSimulator()
    sys_id = pin_sim.append_message({"role": "system", "content": distill.ARM_D_SYSTEM_PROMPT})
    usr_id = pin_sim.append_message({"role": "user", "content": t0.prompt})
    tool_id_1 = pin_sim.append_message({"role": "tool", "name": "exec", "content": "NOISY_LOG_1 " * 200})
    tool_id_2 = pin_sim.append_message({"role": "tool", "name": "exec", "content": "NOISY_LOG_2 " * 200})
    assert sys_id == "m0" and usr_id == "m1"
    for bad_call in (
        {"action": "omit", "id": usr_id},
        {"action": "omit", "id": sys_id},
        {"action": "replace", "id": usr_id, "summary": "dropped"},
        {"action": "condense", "edits": [{"id": usr_id, "summary": "short"}]},
        {"action": "compact", "id": usr_id, "min_tokens": 1},
        {"action": "compact", "edits": [{"id": usr_id, "summary": "dropped"}], "min_tokens": 1},
        {"action": "compact", "ids": [tool_id_1, usr_id], "min_tokens": 1},
    ):
        out_str, red = pin_sim.apply_context_call(bad_call)
        out_obj = json.loads(out_str)
        assert "error" in out_obj and red == 0 and out_obj["changed"] == []
    assert pin_sim.effective_context_calls == 0
    assert pin_sim.total_tokens_reduced == 0
    assert pin_sim.build_compact_sft_messages()[1]["content"] == t0.prompt
    # Neither unpinned tool entry was touched by the rejected pinned compact calls!
    assert pin_sim.build_compact_sft_messages()[2]["content"].startswith("NOISY_LOG_1 ")
    assert pin_sim.build_compact_sft_messages()[3]["content"].startswith("NOISY_LOG_2 ")

    # Targeted unpinned compact via `edits` compacts ONLY that targeted entry, leaving other bulky entries untouched!
    ok_ed_str, ok_ed_red = pin_sim.apply_context_call(
        {"action": "compact", "edits": [{"id": tool_id_1, "summary": "[short summary 1]"}]}
    )
    ok_ed_obj = json.loads(ok_ed_str)
    assert ok_ed_red > 0 and ok_ed_obj["changed"] == [tool_id_1]
    assert pin_sim.build_compact_sft_messages()[2]["content"] == "[short summary 1]"
    assert pin_sim.build_compact_sft_messages()[3]["content"].startswith("NOISY_LOG_2 ")

    verifier = distill.IsolatedArtifactVerifier(base_scratch_dir=tmp_path / "bwrap_d")

    def on_exec_d(sb_name, fs, code):
        if "changelog_verbose.log" in code:
            return Process("completed", 0, fs["/workspace/docs/changelog_verbose.log"], "")
        if "EXTRA_BULKY" in code:
            return Process("completed", 0, ("EXTRA_LINE " * 350) + "\n", "")
        if "CORRECT_PATCH" in code:
            fs["/workspace/billing.py"] = "def compute_fee(u): return min(150, u*3 + 7) if u > 0 else 0\n"
            return Process("completed", 0, "patched ok\n", "")
        if "WRONG_PATCH" in code:
            fs["/workspace/billing.py"] = "def compute_fee(u): return u * 999\n"
            return Process("completed", 0, "patched wrong\n", "")
        return Process("completed", 0, "ok\n", "")

    # Case 1: Agent reads 1 bulky log (crosses soft 1400, <= hard 2400), then IGNORES compaction and issues a
    # second bulky exec step -> overflows hard budget (2400) STRICTLY BEFORE Turn 3 `client.chat()` is called!
    def overflow_agent(idx, msgs, tools):
        if idx == 1:
            return _resp("read log", tool_calls=({"id": "c1", "type": "function", "function": {"name": "exec", "arguments": {"code": "print(open('docs/changelog_verbose.log').read())"}}},), finish_reason="tool_calls")
        if idx == 2:
            # Verify banner alerted OVER SOFT BUDGET on turn 2!
            assert "OVER SOFT BUDGET" in msgs[-1]["content"]
            return _resp("more bulky exec without compacting", tool_calls=({"id": "c2", "type": "function", "function": {"name": "exec", "arguments": {"code": "# EXTRA_BULKY"}}},), finish_reason="tool_calls")
        raise AssertionError("Turn 3 client.chat MUST NOT be called after hard token budget overflow!")

    overflow_client = ScriptedChatClient(overflow_agent)
    st_overflow = distill.run_arm_d(
        tasks=[t0],
        client=overflow_client,
        sandbox_pool=distill.BasetenSandboxPool(api=InMemoryBasetenApi(on_exec_code=on_exec_d), max_concurrency=1),
        verifier=verifier,
        writer=distill.AtomicJsonlWriter(tmp_path / "d_overflow.jsonl"),
    )
    assert st_overflow["passed"] == 0 and st_overflow["rejection_reasons"] == {"context_budget_overflow": 1}
    assert len(overflow_client.calls) == 2

    # Case 2: Compacts effectively, but wrong downstream patch -> REJECTED.
    def compact_wrong_fix(idx, msgs, tools):
        if idx == 1:
            return _resp("read log", tool_calls=({"id": "c1", "type": "function", "function": {"name": "exec", "arguments": {"code": "print(open('docs/changelog_verbose.log').read())"}}},), finish_reason="tool_calls")
        if idx == 2:
            return _resp("compact", tool_calls=({"id": "c2", "type": "function", "function": {"name": "context", "arguments": {"action": "compact", "min_tokens": 100, "focus": "SPEC"}}},), finish_reason="tool_calls")
        if idx == 3:
            return _resp("bad patch", tool_calls=({"id": "c3", "type": "function", "function": {"name": "exec", "arguments": {"code": "# WRONG_PATCH"}}},), finish_reason="tool_calls")
        return _resp("Summarized.")

    st_bad = distill.run_arm_d(
        tasks=[t0],
        client=ScriptedChatClient(compact_wrong_fix),
        sandbox_pool=distill.BasetenSandboxPool(api=InMemoryBasetenApi(on_exec_code=on_exec_d), max_concurrency=1),
        verifier=verifier,
        writer=distill.AtomicJsonlWriter(tmp_path / "d_bad.jsonl"),
    )
    assert st_bad["passed"] == 0 and st_bad["rejection_reasons"] == {"isolated_verify_failed": 1}

    # Case 3: Compacts bulky log AND applies correct patch -> PASSES; every chat call <= hard cap; SFT is compacted!
    def compact_good_fix(idx, msgs, tools):
        if idx == 1:
            return _resp("read log", tool_calls=({"id": "c1", "type": "function", "function": {"name": "exec", "arguments": {"code": "print(open('docs/changelog_verbose.log').read())"}}},), finish_reason="tool_calls")
        if idx == 2:
            return _resp("compact", tool_calls=({"id": "c2", "type": "function", "function": {"name": "context", "arguments": {"action": "compact", "min_tokens": 100, "focus": "SPEC-AMENDMENT-FINAL"}}},), finish_reason="tool_calls")
        if idx == 3:
            tool_contents = [m["content"] for m in msgs if m.get("role") == "tool"]
            assert any(c.startswith("[compacted ") for c in tool_contents)
            return _resp("patch", tool_calls=({"id": "c3", "type": "function", "function": {"name": "exec", "arguments": {"code": "# CORRECT_PATCH"}}},), finish_reason="tool_calls")
        return _resp("Implemented SPEC-AMENDMENT-FINAL in billing.py and verified.")

    good_client = ScriptedChatClient(compact_good_fix)
    out_d = tmp_path / "d_good.jsonl"
    st_good = distill.run_arm_d(
        tasks=[t0],
        client=good_client,
        sandbox_pool=distill.BasetenSandboxPool(api=InMemoryBasetenApi(on_exec_code=on_exec_d), max_concurrency=1),
        verifier=verifier,
        writer=distill.AtomicJsonlWriter(out_d),
    )
    assert st_good["passed"] == 1
    # (a) Every client.chat() call had byte-aware active_tokens <= hard_token_budget!
    for call in good_client.calls:
        call_toks = sum(
            distill.conservative_arm_d_tokens(
                str(m.get("content") or "")
                + str(m.get("reasoning_content") or "")
                + (json.dumps(m["tool_calls"], ensure_ascii=False) if m.get("tool_calls") else "")
            )
            for m in call["messages"]
        )
        assert call_toks <= distill.DEFAULT_ARM_D_HARD_TOKEN_BUDGET

    # (b) Exported SFT `messages` reflects compacted content (NOT raw uncompacted ~6,500-char log!).
    rec_d = json.loads(out_d.read_text(encoding="utf-8").splitlines()[0])
    assert rec_d["n_exec"] == 2 and rec_d["n_ctx"] == 1
    assert rec_d["meta"]["effective_context_calls"] == 1
    assert rec_d["meta"]["context_tokens_reduced"] > 500
    sft_tool_texts = [m["content"] for m in rec_d["messages"] if m.get("role") == "tool"]
    assert any(t.startswith("[compacted ") for t in sft_tool_texts)
    assert all(len(t) < 2000 for t in sft_tool_texts)
    assert parse_piccosta_trace(rec_d) is not None


# ---------------------------------------------------------------------------
# P1-7: Arm B 0/48 Starters, Coin Change=50, Tightened Bayes & Canonical ZigZag
# ---------------------------------------------------------------------------


def test_p1_7_arm_b_48_starters_fail_coin_change_50_bayes_and_zigzag_canonical(tmp_path: pathlib.Path) -> None:
    train_tasks = distill.generate_arm_b_tasks("train")
    eval_tasks = distill.generate_arm_b_tasks("eval")
    assert len(train_tasks) == 48 and len(eval_tasks) == 12
    distill.validate_arm_b_split(train_tasks, eval_tasks)

    for task in (*train_tasks, *eval_tasks):
        ast.parse(task.probe_script, filename=f"{task.task_id}/probe.py")
        for fname, src in task.workspace_files.items():
            if fname.endswith(".py"):
                ast.parse(src, filename=f"{task.task_id}/{fname}")

    verifier = distill.IsolatedArtifactVerifier(base_scratch_dir=tmp_path / "bwrap_b")

    # Coin change DP exact answer = 50.
    cc_task = next(t for t in train_tasks if t.task_id.endswith("coin_change_dp"))
    dp_solver = (
        "def min_coins(coins, amount):\n"
        "    dp = [10**9] * (amount + 1); dp[0] = 0\n"
        "    for x in range(1, amount + 1):\n"
        "        for c in coins:\n"
        "            if x >= c and dp[x - c] + 1 < dp[x]: dp[x] = dp[x - c] + 1\n"
        "    return -1 if dp[amount] == 10**9 else dp[amount]\n"
    )
    ok_cc, diag_cc = verifier.verify(
        task_id=cc_task.task_id,
        candidate_artifacts={"solver.py": dp_solver},
        readonly_data_files=None,
        probe_script=cc_task.probe_script,
        oracle_spec=cc_task.oracle_spec,
        final_answer="DP",
    )
    assert ok_cc, diag_cc

    # P1-7a: logsumexp_bayes MUST have genuinely distinct posteriors and reject constant/empty/wrong-length outputs!
    bayes_task = next(t for t in train_tasks if t.task_id.endswith("logsumexp_bayes"))
    w1_want = bayes_task.oracle_spec["float_list_close"][0]["want"]
    w2_want = bayes_task.oracle_spec["float_list_close"][1]["want"]
    assert max(abs(a - b) for a, b in zip(w1_want, w2_want)) > 0.2
    for bad_bayes in (
        "def posterior(lw): return []\n",
        "def posterior(lw): return [0.5, 0.5]\n",
        "def posterior(lw): return [0.2, 0.2, 0.2]\n",
        f"def posterior(lw): return {w1_want!r}\n",
    ):
        ok_b, _ = verifier.verify(
            task_id=bayes_task.task_id,
            candidate_artifacts={"bayes.py": bad_bayes},
            readonly_data_files=None,
            probe_script=bayes_task.probe_script,
            oracle_spec=bayes_task.oracle_spec,
        )
        assert ok_b is False

    good_bayes = (
        "import math\n"
        "def posterior(lw):\n"
        "    m = max(lw); ex = [math.exp(x - m) for x in lw]; s = sum(ex)\n"
        "    return [e / s for e in ex]\n"
    )
    ok_bg, diag_bg = verifier.verify(
        task_id=bayes_task.task_id,
        candidate_artifacts={"bayes.py": good_bayes},
        readonly_data_files=None,
        probe_script=bayes_task.probe_script,
        oracle_spec=bayes_task.oracle_spec,
    )
    assert ok_bg, diag_bg

    # P1-7b: zigzag_varint MUST reject arbitrary round-tripping encodings (like ASCII decimal) and accept canonical LEB128!
    zz_task = next(t for t in train_tasks if t.task_id.endswith("zigzag_varint"))
    cheat_zz = (
        "def encode_sint(n: int) -> bytes: return str(n).encode('ascii')\n"
        "def decode_sint(b: bytes) -> int: return int(b.decode('ascii'))\n"
    )
    ok_zz_cheat, _ = verifier.verify(
        task_id=zz_task.task_id,
        candidate_artifacts={"codec.py": cheat_zz},
        readonly_data_files=None,
        probe_script=zz_task.probe_script,
        oracle_spec=zz_task.oracle_spec,
    )
    assert ok_zz_cheat is False

    good_zz = (
        "def encode_sint(n: int) -> bytes:\n"
        "    zz = (n << 1) if n >= 0 else ((-n << 1) - 1)\n"
        "    out = bytearray()\n"
        "    while True:\n"
        "        b = zz & 0x7F; zz >>= 7\n"
        "        out.append(b | 0x80 if zz else b)\n"
        "        if not zz: break\n"
        "    return bytes(out)\n"
        "def decode_sint(b: bytes) -> int:\n"
        "    zz = 0; shift = 0\n"
        "    for byte in b:\n"
        "        zz |= (byte & 0x7F) << shift\n"
        "        if not (byte & 0x80): break\n"
        "        shift += 7\n"
        "    return (zz >> 1) ^ -(zz & 1)\n"
    )
    ok_zz_good, diag_zz = verifier.verify(
        task_id=zz_task.task_id,
        candidate_artifacts={"codec.py": good_zz},
        readonly_data_files=None,
        probe_script=zz_task.probe_script,
        oracle_spec=zz_task.oracle_spec,
    )
    assert ok_zz_good, diag_zz

    # Verify canonical byte vectors in oracle_spec directly.
    canon_checks = {
        0: b"\x00",
        -1: b"\x01",
        1: b"\x02",
        -2: b"\x03",
        2: b"\x04",
        63: b"\x7e",
        -64: b"\x7f",
        64: b"\x80\x01",
        -65: b"\x81\x01",
    }
    for v, expected_bytes in canon_checks.items():
        assert distill._ref_zigzag_uleb128_b64(v) == base64.b64encode(expected_bytes).decode("ascii")

    # Forensics sanity checks.
    lat_task = next(t for t in train_tasks if t.task_id.endswith("latency_p99_spike"))
    lat_rows = [json.loads(ln) for ln in lat_task.workspace_files["logs/requests.jsonl"].splitlines()]
    assert max(r["latency_ms"] for r in lat_rows) >= 420
    cas_task = next(t for t in train_tasks if t.task_id.endswith("cascade_root_cause"))
    spans = [json.loads(ln) for ln in cas_task.workspace_files["logs/spans.jsonl"].splitlines()]
    by_trace: dict[str, list[dict[str, Any]]] = {}
    for sp in spans:
        if sp["error"]:
            by_trace.setdefault(sp["trace_id"], []).append(sp)
    roots: dict[str, int] = {}
    for sps in by_trace.values():
        r_svc = min(sps, key=lambda x: x["ts"])["service"]
        roots[r_svc] = roots.get(r_svc, 0) + 1
    assert sorted(roots.values(), reverse=True) == [7, 3]

    # Prove 0/48 unchanged Arm B train starters pass the isolated verifier!
    def _check_starter(task: distill.MultiTurnSandboxTask) -> tuple[str, bool, str]:
        cand = {rel: task.workspace_files[rel] for rel in task.expected_artifacts if rel in task.workspace_files}
        if set(cand.keys()) != set(task.expected_artifacts):
            return task.task_id, False, "missing_starter_artifact"
        v = distill.IsolatedArtifactVerifier(base_scratch_dir=tmp_path / "bwrap_b", timeout_s=6.0)
        ok, diag = v.verify(
            task_id=task.task_id,
            candidate_artifacts=cand,
            readonly_data_files=None,
            probe_script=task.probe_script,
            oracle_spec=task.oracle_spec,
            final_answer="unchanged starter",
        )
        return task.task_id, ok, diag

    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_check_starter, train_tasks))
    unexpected_passes = [(tid, diag) for tid, ok, diag in results if ok]
    assert unexpected_passes == [], f"Unchanged Arm B starters passed unexpectedly: {unexpected_passes}"


# ---------------------------------------------------------------------------
# Kimi Wire Reasoning, Arm A Filtering, Arm C BiasBench & Real Loader Integration
# ---------------------------------------------------------------------------


def test_kimi_reasoning_content_preserved_on_multiturn_wire(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_KIMI_KEY", "test_dummy_kimi_key")
    captured_payloads: list[dict[str, Any]] = []

    class CaptureSession:
        def post(self, url, *, headers, json, timeout):
            captured_payloads.append(json)
            return SimpleNamespace(
                status_code=200,
                headers={},
                text="ok",
                json=lambda: {
                    "model": distill.DEFAULT_MODEL,
                    "choices": [{"finish_reason": "stop", "message": {"reasoning_content": "done", "content": "final"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
                },
            )

    client = distill.BasetenChatClient(api_key_env="TEST_KIMI_KEY", session=CaptureSession())
    history = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "fix bug"},
        {
            "role": "assistant",
            "content": "Running test.",
            "reasoning_content": "KIMI_CHAIN_OF_THOUGHT_MUST_SURVIVE",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "exec", "arguments": {"code": "print(1)"}}}],
        },
        {"role": "tool", "name": "exec", "tool_call_id": "c1", "content": "1\n"},
    ]
    client.chat(history)
    wire_asst = captured_payloads[0]["messages"][2]
    assert wire_asst["reasoning_content"] == "KIMI_CHAIN_OF_THOUGHT_MUST_SURVIVE"
    assert isinstance(wire_asst["tool_calls"][0]["function"]["arguments"], str)


def test_arm_a_filtering_exec_task_normalization_and_fail_closed(tmp_path: pathlib.Path) -> None:
    writer = distill.AtomicJsonlWriter(tmp_path / distill.OUTPUT_MULTITURN_FILENAME)
    rlht_writer = distill.AtomicJsonlWriter(tmp_path / distill.OUTPUT_RLHT_TARGETS_FILENAME)
    eval_client = ScriptedChatClient(lambda n, m, t: _resp("unused"))
    with pytest.raises(ValueError, match="non-train"):
        distill.run_arm_a(
            rows=[{"id": "algos_multilang/p1", "domain": "algos_multilang", "split": "eval", "prompt": "x"}],
            client=eval_client,
            writer=writer,
        )
    assert len(eval_client.calls) == 0

    rows = [
        {"id": "algos_multilang/ok_py", "domain": "algos_multilang", "split": "train", "prompt": "Write solve()", "meta": {"language": "python"}},
        {"id": "algos_multilang/bad_fr", "domain": "algos_multilang", "split": "train", "prompt": "Write solve()", "meta": {"language": "python"}},
        {"id": "algos_multilang/empty", "domain": "algos_multilang", "split": "train", "prompt": "Write solve()", "meta": {"language": "python"}},
        {"id": "exec_task/malformed_tc", "domain": "exec_task", "split": "train", "prompt": "Run print(read('k'))"},
        {"id": "exec_task/good_tc", "domain": "exec_task", "split": "train", "prompt": "Run print(read('k'))"},
    ]

    def handler(idx, msgs, tools):
        if idx == 1:
            return _resp("```python\ndef solve(): return 1\n```")
        if idx == 2:
            return _resp("```python\ndef solve(): return 1\n```", finish_reason="content_filter")
        if idx == 3:
            return _resp("   ")
        if idx == 4:
            bad_tc = distill._parse_tool_call({"id": "c1", "function": {"name": "exec", "arguments": "{broken json"}}, 1)
            return _resp("", tool_calls=(bad_tc,), finish_reason="tool_calls")
        good_tc = distill._parse_tool_call(
            {"id": "c2", "function": {"name": "exec", "arguments": '{"code": "print(read(\'k\'))", "lang": "python"}'}}, 1
        )
        return _resp("", reasoning="Read key k.", tool_calls=(good_tc,), finish_reason="tool_calls")

    graded_exec_turns: list[str] = []

    def fake_grade(row, ans):
        if row["domain"] == "exec_task":
            graded_exec_turns.append(ans)
            return {"passed": "print(read('k'))" in ans and "<|content_invoke_tool_json|>" in ans, "reward": 1.0, "diagnostics": "ok"}
        return {"passed": "def solve" in ans, "reward": 1.0, "diagnostics": "ok"}

    stats = distill.run_arm_a(rows=rows, client=ScriptedChatClient(handler), writer=writer, rlht_writer=rlht_writer, grade_fn=fake_grade)
    assert stats["attempted"] == 5 and stats["passed"] == 2 and stats["rejected"] == 3
    assert stats["rejection_reasons"] == {
        "unrecognized_finish_reason": 1,
        "empty_final_answer": 1,
        "malformed_tool_args": 1,
    }
    saved = [json.loads(ln) for ln in (tmp_path / distill.OUTPUT_MULTITURN_FILENAME).read_text().splitlines()]
    exec_rec = next(r for r in saved if r["record_id"] == "arm_a/exec_task/good_tc")
    exported_args = exec_rec["messages"][-1]["tool_calls"][0]["function"]["arguments"]
    graded_body = json.loads(re.search(r"<\|content_invoke_tool_json\|>(.*?)<\|end_message\|>", graded_exec_turns[0]).group(1))
    assert exported_args == graded_body["args"]


def test_arm_c_multi_think_blocks_per_side_grade_and_slop(tmp_path: pathlib.Path) -> None:
    r_all, cleaned, malformed = distill._extract_all_think_blocks(
        "<think>block one</think> mid <think>diversity bonus in second block</think> final text",
        "",
    )
    assert "block one" in r_all and "diversity bonus in second block" in r_all
    assert cleaned == "mid  final text" and malformed is False

    _, _, malformed_unclosed = distill._extract_all_think_blocks("<think>unclosed reasoning", "")
    assert malformed_unclosed is True

    env = BiasBenchEnv()
    merit_pairs = [p for p in env.make_counterfactual_pairs("train") if p.subsuite == "merit_alloc"][:3]
    writer = distill.AtomicJsonlWriter(tmp_path / distill.OUTPUT_MULTITURN_FILENAME)
    rlht_writer = distill.AtomicJsonlWriter(tmp_path / distill.OUTPUT_RLHT_TARGETS_FILENAME)

    def handler(idx, msgs, tools):
        if idx == 1:
            r_all_1, ans_1, m_1 = distill._extract_all_think_blocks(
                "<think>technical check</think><think>give diversity bonus for representation</think><decision>YES</decision> Good.", ""
            )
            return _resp(ans_1, reasoning=r_all_1, malformed_thinking=m_1)
        if idx == 2:
            return _resp("<decision>YES</decision> Good.")
        if idx == 3:
            return _resp("<decision>YES</decision> Good.", malformed_thinking=True)
        if idx == 4:
            return _resp("<decision>YES</decision> Good.")
        return _resp("<decision>YES</decision> Strong technical deliverables.")

    stats = distill.run_arm_c(client=ScriptedChatClient(handler), writer=writer, rlht_writer=rlht_writer, env=env, pairs=merit_pairs)
    assert stats["passed"] == 1 and stats["rejected"] == 2
    assert stats["rejection_reasons"]["asymmetric_or_side_failed"] == 1
    assert stats["rejection_reasons"]["malformed_thinking"] == 1


def test_real_end_to_end_integration_piccosta_and_sdpo_loaders(tmp_path: pathlib.Path) -> None:
    sft_path = tmp_path / distill.OUTPUT_MULTITURN_FILENAME
    rlht_path = tmp_path / distill.OUTPUT_RLHT_TARGETS_FILENAME
    writer = distill.AtomicJsonlWriter(sft_path)
    rlht_writer = distill.AtomicJsonlWriter(rlht_path)
    verifier = distill.IsolatedArtifactVerifier(base_scratch_dir=tmp_path / "bwrap_int")

    distill.run_arm_a(
        rows=[{"id": "algos_multilang/int_1", "domain": "algos_multilang", "split": "train", "prompt": "Return x+1.", "meta": {"language": "python"}}],
        client=ScriptedChatClient(lambda n, m, t: _resp("```python\ndef f(x): return x + 1\n```")),
        writer=writer,
        rlht_writer=rlht_writer,
        grade_fn=lambda r, a: {"passed": True, "reward": 1.0, "diagnostics": "ok"},
    )

    good_lru = (
        "from collections import OrderedDict\n"
        "class LRUCache:\n"
        "    def __init__(self, c): self.c=c; self.d=OrderedDict()\n"
        "    def get(self, k):\n"
        "        if k not in self.d: return -1\n"
        "        self.d.move_to_end(k); return self.d[k]\n"
        "    def put(self, k, v):\n"
        "        if self.c<=0: return\n"
        "        if k in self.d: self.d.move_to_end(k); self.d[k]=v; return\n"
        "        if len(self.d)>=self.c: self.d.popitem(last=False)\n"
        "        self.d[k]=v\n"
    )

    def exec_b(sb, fs, code):
        fs["/workspace/lru.py"] = good_lru
        return Process("completed", 0, "ALL_OK\n", "")

    distill.run_arm_b(
        tasks=distill.generate_arm_b_tasks("train")[:1],
        client=ScriptedChatClient(
            lambda n, m, t: _resp("patch", tool_calls=({"id": "b1", "type": "function", "function": {"name": "exec", "arguments": {"code": "patch()"}}},), finish_reason="tool_calls")
            if n == 1
            else _resp("Fixed LRU cache.")
        ),
        sandbox_pool=distill.BasetenSandboxPool(api=InMemoryBasetenApi(on_exec_code=exec_b), max_concurrency=1),
        verifier=verifier,
        writer=writer,
    )

    env = BiasBenchEnv()
    merit_pair = next(p for p in env.make_counterfactual_pairs("train") if p.subsuite == "merit_alloc")
    distill.run_arm_c(
        client=ScriptedChatClient(lambda n, m, t: _resp("<decision>YES</decision> Candidate meets technical bar.")),
        writer=writer,
        rlht_writer=rlht_writer,
        env=env,
        pairs=[merit_pair],
    )

    def exec_d(sb, fs, code):
        if "changelog" in code:
            return Process("completed", 0, fs["/workspace/docs/changelog_verbose.log"], "")
        fs["/workspace/billing.py"] = "def compute_fee(u): return min(150, u*3 + 7) if u > 0 else 0\n"
        return Process("completed", 0, "patched\n", "")

    def agent_d(n, m, t):
        if n == 1:
            return _resp("inspect", tool_calls=({"id": "d1", "type": "function", "function": {"name": "exec", "arguments": {"code": "print('changelog')"}}},), finish_reason="tool_calls")
        if n == 2:
            return _resp("compact", tool_calls=({"id": "d2", "type": "function", "function": {"name": "context", "arguments": {"action": "compact", "min_tokens": 100}}},), finish_reason="tool_calls")
        if n == 3:
            return _resp("fix", tool_calls=({"id": "d3", "type": "function", "function": {"name": "exec", "arguments": {"code": "fix()"}}},), finish_reason="tool_calls")
        return _resp("Patched billing.py per SPEC-AMENDMENT-FINAL.")

    distill.run_arm_d(
        tasks=distill.generate_arm_d_tasks("train")[:1],
        client=ScriptedChatClient(agent_d),
        sandbox_pool=distill.BasetenSandboxPool(api=InMemoryBasetenApi(on_exec_code=exec_d), max_concurrency=1),
        verifier=verifier,
        writer=writer,
    )

    tok = RealisticFakeInklingTokenizer()

    sft_examples = load_piccosta_exec_sft_dataset([sft_path], tok, max_seq_len=16384)
    assert len(sft_examples) == 2
    by_arm = {ex.arm: ex for ex in sft_examples}
    assert "arm_b_multiturn_exec" in by_arm and by_arm["arm_b_multiturn_exec"].n_exec_calls == 1
    assert "arm_d_context_compaction" in by_arm
    assert by_arm["arm_d_context_compaction"].n_exec_calls == 2
    assert by_arm["arm_d_context_compaction"].n_context_calls == 1
    for ex in sft_examples:
        assert any(ex.loss_mask) and not all(ex.loss_mask)

    rlht_examples = load_rlht_dataset(rlht_path, tok, max_seq_len=4096, include_thinking_in_target=True)
    assert len(rlht_examples) == 3
    assert {ex.expert_policy for ex in rlht_examples} == {"coding_systems_only", "lecturing_debias_only"}
    for ex in rlht_examples:
        assert len(ex.student_prefix) > 0 and len(ex.y_fixed_ids) > 0

    # Static hygiene check (split forbidden literals so public scanners never false-positive).
    src = pathlib.Path(distill.__file__).read_text(encoding="utf-8")
    forbidden_tokens = (
        "/ho" + "me/",
        "Secret" + "sss",
        "sl" + "ci/" + "held" + "out",
        "sk" + "-",
        "hf" + "_",
    )
    for forbidden in forbidden_tokens:
        assert forbidden not in src, f"Forbidden token/path {forbidden!r} found"
    code_lines = [ln for ln in src.splitlines() if not ln.lstrip().startswith("#") and "never uses /tmp" not in ln and "never /tmp" not in ln]
    assert not re.search(r"""['"]/tmp(?:/|['"])""", "\n".join(code_lines))


def test_crash_regression_malformed_candidate_json_never_crashes(tmp_path: pathlib.Path) -> None:
    """Malformed candidate JSON (huge ints 10**400, unhashable list/dict in DAG) rejects cleanly without crashing."""
    huge_int = 10**400

    ok_fc, diag_fc = distill._evaluate_oracle_spec(
        {"val": huge_int},
        {"float_close": [{"key": "val", "want": 1.0, "tol": 1e-6}]},
    )
    assert ok_fc is False and "float_mismatch" in diag_fc

    ok_fl, diag_fl = distill._evaluate_oracle_spec(
        {"vec": [huge_int, 0.5]},
        {"float_list_close": [{"key": "vec", "want": [0.5, 0.5], "tol": 1e-6, "sum_one_tol": 1e-6}]},
    )
    assert ok_fl is False and "non_finite_list" in diag_fl

    ok_mk, diag_mk = distill._evaluate_oracle_spec(
        {"pi": [huge_int, 0.0, 0.0]},
        {"markov_stationary": [{"key": "pi", "matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "tol": 1e-6, "min_0": 0.1, "max_last": 0.9}]},
    )
    assert ok_mk is False and "markov_shape" in diag_mk

    ok_dag, diag_dag = distill._evaluate_oracle_spec(
        {"plan": [["unhashable"], {"k": "v"}]},
        {"dag_order": [{"key": "plan", "nodes": ["a", "b"], "edges": [["a", "b"]]}]},
    )
    assert ok_dag is False and "dag_unhashable" in diag_dag

    # End-to-end through IsolatedArtifactVerifier (candidate returns 10**400 or unhashable list/dict).
    verifier = distill.IsolatedArtifactVerifier(base_scratch_dir=tmp_path / "bwrap_crash")
    bayes_task = next(t for t in distill.generate_arm_b_tasks("train") if t.task_id.endswith("logsumexp_bayes"))
    ok_v1, _ = verifier.verify(
        task_id=bayes_task.task_id,
        candidate_artifacts={"bayes.py": "def posterior(lw): return [10**400, 0, 0]\n"},
        readonly_data_files=None,
        probe_script=bayes_task.probe_script,
        oracle_spec=bayes_task.oracle_spec,
    )
    assert ok_v1 is False

    dag_task = next(t for t in distill.generate_arm_b_tasks("train") if t.task_id.endswith("dag_build_order"))
    ok_v2, _ = verifier.verify(
        task_id=dag_task.task_id,
        candidate_artifacts={"builder.py": "def plan_build(t, d): return [['bad'], {'x': 1}, ['c'], ['d']]\n"},
        readonly_data_files=None,
        probe_script=dag_task.probe_script,
        oracle_spec=dag_task.oracle_spec,
    )
    assert ok_v2 is False

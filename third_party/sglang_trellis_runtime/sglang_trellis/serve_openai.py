# SPDX-License-Identifier: Apache-2.0
"""OpenAI-compatible `/v1/chat/completions` HTTP server for `sglang-trellis` (`NativeBox12Engine`).

Dual-target CUDA (`sm_86`/`sm_120`, incl. 256K TQ-KV on RTX PRO 6000 96 GB & 6-8 GB offloaded cards)
and ROCm (`gfx1200`). Supports full `RadixPrefixCache` multi-turn/multi-request prefix sharing,
`--weight-mode {packed,bf16_loop,fp8_cache,auto_tier}`, and `--draft-mode {none,dspark,loop,two_tier}`.
Compatible with Harbor (`terminal-bench@4.1`), Piccosta (`inkling-2-mini-qah`, `reasoning_content`),
game benches, and standard OpenAI SDK clients.

No hardcoded machine paths: configure via CLI flags or environment variables
(`SGLANG_TRELLIS_BASE_DIR`, `SGLANG_TRELLIS_CKPT_DIR`, `SGLANG_TRELLIS_TQ_SIGNS`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import select
import socket
import threading
import time
import uuid
import warnings
from collections.abc import Callable
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar

import jinja2
import jinja2.ext
import jinja2.nodes
import jinja2.sandbox
import torch
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

from .continuous_batch import BatchRequest, BatchResult, ContinuousBatchEngine
from .device import detect_device
from .kv_cache import (
    TQ_DEFAULT_PAGE_SIZE,
    VRAM_TIER_256K_BYTES,
    Box12KVCache,
    SharedTQPagePool,
    default_max_context,
)
from .loop_draft import DRAFT_MODES, NativeLoopDrafter, create_drafter
from .radix_cache import RadixPrefixCache

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8642
DEFAULT_MAX_CONTEXT = "auto"
DEFAULT_MAX_NEW_TOKENS = 4096
DEFAULT_REASONING_EFFORT = 0.6
CONTEXT_MARGIN_TOKENS = 16
# NativeBox12Engine's first TC bucket, and the desktop guard cutoffs.
DEFAULT_TC_BATCH_THRESHOLD = 16
DESKTOP_CUTOFF_BYTES = 20_000_000_000
# Desktop/ROCm GPUs (<=18 GiB or non-NVIDIA) run on 16-32 GB host RAM machines where
# 64 x 167.8 MB = 10.74 GB of CPU radix snapshots causes host OOM; capping at 4 (~671 MB)
# held RSS at 2.70 GB during 63-turn 88K-ctx serving on the 32 GB RX 9060 XT workstation.
DEFAULT_RADIX_MAX_SNAPSHOTS = 64
DESKTOP_RADIX_MAX_SNAPSHOTS = 4
DESKTOP_RADIX_CUTOFF_BYTES = 18 * 1024**3
# The original default shared pool covers up to two 256K contexts.
DEFAULT_POOL_TOKEN_LIMIT = 2 * 262144
# B=K+1 must stay within the native B<=8 verification arithmetic.
MAX_EXACT_K = 7
# Poll only while waiting for tokens, including long prefills.
DISCONNECT_POLL_S = 0.25

MESSAGE_MODEL = "<|message_model|>"
END_MESSAGE = "<|end_message|>"
FIELD_OF_KIND = {
    "<|content_thinking|>": "reasoning_content",
    "<|content_text|>": "content",
    "<|content_tool_error|>": "content",
    "<|content_invoke_tool_text|>": "content",
    "<|content_invoke_tool_json|>": "tool_call",
}


def resolve_max_context(value: int | str, device: str | torch.device = "cuda:0") -> int:
    """Resolve `--max-context auto` via `default_max_context(total_vram_bytes)` or parse explicit int."""
    if isinstance(value, int):
        if value <= CONTEXT_MARGIN_TOKENS:
            raise ValueError(f"max_context must be > {CONTEXT_MARGIN_TOKENS}, got {value}")
        return value
    text = str(value).strip().lower()
    if text == "auto":
        info = detect_device(device)
        return default_max_context(info.total_vram_bytes)
    parsed = int(text)
    if parsed <= CONTEXT_MARGIN_TOKENS:
        raise ValueError(f"max_context must be > {CONTEXT_MARGIN_TOKENS}, got {parsed}")
    return parsed


def resolve_draft_mode(draft_mode: str, dspark_k: int) -> str:
    """Resolve `--draft-mode auto` while staying backwards-compatible with `--dspark-k`."""
    mode = str(draft_mode).strip().lower()
    if mode == "auto":
        return "dspark" if int(dspark_k) > 0 else "none"
    if mode not in DRAFT_MODES:
        raise ValueError(f"Unsupported draft_mode={draft_mode!r}; expected one of {DRAFT_MODES}")
    return mode


class _GenerationBlock(jinja2.ext.Extension):
    """Consume HF `{% generation %}...{% endgeneration %}` training-mask blocks during prompt rendering."""

    tags: ClassVar[set[str]] = {"generation"}

    def parse(self, parser: Any) -> Any:
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return jinja2.nodes.CallBlock(self.call_method("_body"), [], [], body).set_lineno(lineno)

    def _body(self, caller: Any) -> Any:
        return caller()


def load_chat_template(path: Path) -> jinja2.Template:
    def raise_exception(message: str) -> None:
        raise jinja2.TemplateError(message)

    def tojson(value: Any, ensure_ascii: bool = False, indent: int | None = None, separators: Any = None, sort_keys: bool = False) -> str:
        return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env = jinja2.sandbox.ImmutableSandboxedEnvironment(
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=[_GenerationBlock, jinja2.ext.loopcontrols],
    )
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    return env.from_string(path.read_text(encoding="utf-8"))


def template_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize OpenAI chat messages for Inkling's Jinja template."""
    converted: list[dict[str, Any]] = []
    for raw in messages:
        msg = dict(raw)
        if msg.get("role") == "developer":
            msg["role"] = "system"
        content = msg.get("content")
        if isinstance(content, list):
            parts: list[str] = []
            for part in content:
                if isinstance(part, dict):
                    ptype = part.get("type", "text")
                    if ptype not in ("text", "input_text"):
                        raise ValueError(f"text-only Box-12 engine cannot read content part type {ptype!r}")
                    parts.append(str(part.get("text", "")))
                else:
                    parts.append(str(part))
            msg["content"] = "".join(parts)
        if msg.get("tool_calls"):
            fixed_calls = []
            for call in msg["tool_calls"]:
                fn = dict(call.get("function") or {})
                raw_args = fn.get("arguments")
                if isinstance(raw_args, str):
                    fn["arguments"] = json.loads(raw_args or "{}")
                elif raw_args is None:
                    fn["arguments"] = {}
                fixed_calls.append({**call, "function": fn})
            msg["tool_calls"] = fixed_calls
        converted.append(msg)
    return converted


def _stop_sequences(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or len(value) > 4 or not all(isinstance(s, str) and s for s in value):
        raise ValueError("stop must be a string or up to four non-empty strings")
    return tuple(value)


class _InklingStream:
    """Consume native token IDs. Only complete text and committed tool calls leave this parser."""

    def __init__(
        self, tokenizer: Tokenizer, *, eos_id: int, msg_model_id: int, end_msg_id: int,
        field_of_kind_ids: dict[int, str], stops: tuple[str, ...] = (),
    ) -> None:
        self.tokenizer = tokenizer
        self.eos_id = eos_id
        self.msg_model_id = msg_model_id
        self.end_msg_id = end_msg_id
        self.fields = field_of_kind_ids
        self.stops = stops
        self.field = "content"
        self.decoder = DecodeStream(skip_special_tokens=False)
        self.header = ""
        self.body: list[str] = []
        self.pending = ""
        self.tool_count = 0
        self.stopped = False

    @property
    def finish_reason(self) -> str:
        if self.tool_count:
            return "tool_calls"
        return "stop" if self.stopped else "length"

    def flush(self) -> dict[str, Any]:
        piece, self.pending = self.pending, ""
        return {self.field: piece} if piece else {}

    def _tool_delta(self) -> dict[str, Any]:
        body = "".join(self.body)
        try:
            parsed = json.loads(body)
            name = str(parsed["name"])
            arguments = json.dumps(parsed.get("args", {}))
        except (ValueError, KeyError, TypeError):
            name, arguments = self.header.strip(), body
        index = self.tool_count
        self.tool_count += 1
        return {"tool_calls": [{
            "index": index, "id": "call_" + uuid.uuid4().hex[:24], "type": "function",
            "function": {"name": name, "arguments": arguments},
        }]}

    def feed(self, token: int) -> dict[str, Any]:
        if self.stopped:
            return {}
        if token in (self.eos_id, self.end_msg_id, self.msg_model_id) or token in self.fields:
            delta = self.flush()
            if token == self.end_msg_id and self.field == "tool_call":
                delta = self._tool_delta()
            if token == self.eos_id:
                self.stopped = True
                return delta
            self.header = "".join(self.body) if self.field == "header" and token in self.fields else ""
            self.body.clear()
            self.field = "header" if token == self.msg_model_id else self.fields.get(token, "content")
            self.decoder = DecodeStream(skip_special_tokens=False)
            return delta

        piece = self.decoder.step(self.tokenizer, token)
        if not piece:
            return {}
        if self.field in ("header", "tool_call"):
            self.body.append(piece)
            return {}

        # A stop marker may straddle several tokenizer pieces or end mid-piece.
        text = self.pending + piece
        self.pending = ""
        end = min((pos for s in self.stops if (pos := text.find(s)) >= 0), default=-1)
        if end >= 0:
            self.stopped = True
            text = text[:end]
        elif self.stops:
            for s in self.stops:
                for n in range(min(len(text), len(s) - 1), len(self.pending), -1):
                    if s.startswith(text[-n:]):
                        self.pending = text[-n:]
                        break
            text = text[:len(text) - len(self.pending)]
        return {self.field: text} if text else {}


def _message(deltas: list[dict[str, Any]]) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": "".join(d.get("content", "") for d in deltas)}
    reasoning = "".join(d.get("reasoning_content", "") for d in deltas)
    if reasoning:
        msg["reasoning_content"] = reasoning
    calls = [call for d in deltas for call in d.get("tool_calls", ())]
    if calls:
        msg["tool_calls"] = calls
    return msg


def parse_inkling_tokens(
    tokenizer: Tokenizer,
    token_ids: list[int],
    *,
    eos_id: int,
    msg_model_id: int,
    end_msg_id: int,
    field_of_kind_ids: dict[int, str],
    stop: str | list[str] | None = None,
) -> tuple[dict[str, Any], str]:
    """Parse native output using exactly the same control and stop handling as SSE."""
    parser = _InklingStream(
        tokenizer, eos_id=eos_id, msg_model_id=msg_model_id, end_msg_id=end_msg_id,
        field_of_kind_ids=field_of_kind_ids, stops=_stop_sequences(stop),
    )
    deltas = []
    for token in token_ids:
        if delta := parser.feed(token):
            deltas.append(delta)
        if parser.stopped:
            break
    deltas.append(parser.flush())
    return _message(deltas), parser.finish_reason


def _request(prompt_ids: list[int], max_new_tokens: int, temperature: float, top_p: float,
             seed: int | None, eos_id: int, request_id: str | None = None) -> BatchRequest:
    if not prompt_ids or max_new_tokens < 1:
        raise ValueError("prompt must be nonempty and max_tokens must be positive")
    if not math.isfinite(temperature) or temperature < 0 or not 0 < top_p <= 1:
        raise ValueError("temperature must be finite and nonnegative and top_p must be in (0, 1]")
    seed = time.time_ns() if seed is None else int(seed)
    if not -(1 << 63) <= seed < (1 << 64):
        raise ValueError("seed is outside the torch.Generator seed range")
    return BatchRequest(
        prompt_ids=prompt_ids, max_new_tokens=max_new_tokens, temperature=temperature,
        top_p=top_p, seed=seed, eos_token_id=eos_id, request_id=request_id,
    )


class Box12GenerationBackend:
    """One GPU owner: continuous TQ batching OR a single queue for unpooled/speculative mode."""

    def __init__(
        self,
        *,
        base_dir: Path,
        ckpt_dir: Path,
        tq_signs_path: Path | None,
        kv_mode: str = "tq",
        max_context: int | str = DEFAULT_MAX_CONTEXT,
        dspark_k: int = 0,
        draft_mode: str = "auto",
        loop_draft_k: int = 4,
        loop_draft_passes: int = 2,
        weight_mode: str = "packed",
        max_batch: int | None = None,
        tc_batch_threshold: int = DEFAULT_TC_BATCH_THRESHOLD,
        lossless: bool = False,
        fp8_validated: bool = False,
        kv_pool_tokens: int | None = None,
        radix_max_snapshots: int | None = None,
        radix_max_snapshot_bytes: int | None = None,
        mtp_path: Path | None = None,
        expert_vram_budget_gb: float | str | None = None,
        atlas_json: Path | None = None,
        device: str = "cuda:0",
    ) -> None:
        from .native_backend import (
            NativeBox12Engine,
            compute_expert_vram_budget_gb,
            load_box12_wave32_checkpoint,
            load_hot_expert_weights_from_atlas,
        )

        self.max_context = resolve_max_context(max_context, device)
        self.kv_mode = kv_mode
        self.weight_mode = weight_mode
        self.draft_mode = resolve_draft_mode(draft_mode, dspark_k)
        self.dspark_k = int(dspark_k) if int(dspark_k) > 0 else (4 if self.draft_mode in ("dspark", "two_tier") else 0)
        self.loop_draft_k = int(loop_draft_k)
        self.loop_draft_passes = int(loop_draft_passes)
        uses_dspark = self.draft_mode in ("dspark", "two_tier")
        if max_batch is not None and not 1 <= max_batch <= 128:
            raise ValueError("max_batch must be in 1..128")
        if tc_batch_threshold < MAX_EXACT_K + 2:
            raise ValueError("tc_batch_threshold must exceed the exact verification width (8)")
        if not 1 <= self.loop_draft_k <= MAX_EXACT_K or not 0 <= dspark_k <= MAX_EXACT_K:
            raise ValueError("Exact verification requires 1 <= K <= 7 (dspark_k=0 disables DSpark)")
        required_k = max(self.loop_draft_k, self.dspark_k if uses_dspark else 0)
        if self.draft_mode != "none" and max_batch is not None and required_k + 1 > max_batch:
            raise ValueError("max_batch must cover K+1 for verification and Loop fallback")
        if kv_pool_tokens is not None and kv_pool_tokens < 1:
            raise ValueError("kv_pool_tokens must be positive")
        if radix_max_snapshots is not None and radix_max_snapshots < 0:
            raise ValueError("radix_max_snapshots must be non-negative")
        if radix_max_snapshot_bytes is not None and radix_max_snapshot_bytes < 0:
            raise ValueError("radix_max_snapshot_bytes must be non-negative")
        if lossless and (fp8_validated or weight_mode not in ("auto_tier", "bf16_loop")):
            raise ValueError("--lossless requires auto_tier or bf16_loop and is incompatible with FP8")
        if fp8_validated and weight_mode not in ("auto_tier", "fp8_cache"):
            raise ValueError("--fp8-validated applies only to auto_tier or fp8_cache")
        self.fp8_validation_only = weight_mode == "fp8_cache" and not fp8_validated
        if self.fp8_validation_only:
            warnings.warn("fp8_cache is quantized, not lossless: validation runs only until real 64K "
                          "KL/logit parity is confirmed with --fp8-validated", stacklevel=2)

        plan = None
        if weight_mode == "auto_tier":
            if kv_mode != "tq" or kv_pool_tokens is not None or expert_vram_budget_gb is not None:
                raise ValueError("auto_tier plans a resident TQ pool; do not override KV pool or expert budgets")
            info = detect_device(device)
            if not info.is_nvidia:
                raise ValueError("auto_tier VRAM fill requires dedicated NVIDIA; use packed on HIP")

        hot_weights = load_hot_expert_weights_from_atlas(atlas_json) if atlas_json else None
        budget_gb: float | None = None
        if isinstance(expert_vram_budget_gb, str) and expert_vram_budget_gb.lower() == "auto":
            budget_gb = compute_expert_vram_budget_gb(
                device, max_seq_len=self.max_context, kv_mode=kv_mode, dspark=uses_dspark
            )
        elif expert_vram_budget_gb is not None:
            budget_gb = float(expert_vram_budget_gb)

        self.weights = load_box12_wave32_checkpoint(
            base_dir,
            ckpt_dir,
            device=device,
            tq_signs_path=tq_signs_path,
            verify_table_sha=True,
            embed_on_gpu=weight_mode == "auto_tier",
            expert_vram_budget_gb=budget_gb,
            hot_expert_weights=hot_weights,
        )
        if weight_mode == "auto_tier":
            from .auto_tier import build_auto_tier_plan

            drafter_bytes = 0
            if uses_dspark:
                from .dspark import _draft_resident_bytes
                drafter_bytes = _draft_resident_bytes(self.max_context)
            if max_batch is None and self.draft_mode != "none":
                # Speculation has one active stream. Only reserve enough workspace to
                # reach the TC prefill threshold rather than a full concurrent arena.
                max_batch = tc_batch_threshold
            plan = build_auto_tier_plan(
                self.weights, max_batch=max_batch, max_seq_len=self.max_context, drafter_bytes=drafter_bytes,
                lossless=lossless or not fp8_validated, fp8_validated=fp8_validated,
            )
            if plan.cache_dtype == "fp8" and (lossless or not fp8_validated):
                raise ValueError("auto_tier FP8 requires explicit 64K KL/logit validation")
            max_batch = plan.max_batch
            self.max_context = plan.max_seq_len
            if self.draft_mode != "none" and max_batch <= required_k:
                raise ValueError("auto_tier workspace cannot fit the requested draft K+1")

        self.engine = NativeBox12Engine(
            self.weights, weight_mode=weight_mode, tier_plan=plan,
            tc_batch_threshold=tc_batch_threshold, max_batch=max_batch,
        )
        if plan is not None:
            # Measure the actual workspace and weight caches before committing any
            # pool pages. This adjusts capacity only, never the numerical policy.
            plan = plan.refit_pool(self.engine)
            self.engine.tier_plan = plan
        self.tier_plan = plan
        self.eos_id = int(self.engine.cfg.end_of_sequence_token)
        self.pool: SharedTQPagePool | None = None
        self.radix_cache: RadixPrefixCache | None = None
        self.scheduler: ContinuousBatchEngine | None = None
        self._cached_ids: list[int] = []
        self._last_stats: dict[str, int] = {"cached_tokens": 0}
        self._single: ThreadPoolExecutor | None = None
        if kv_mode == "tq":
            page = TQ_DEFAULT_PAGE_SIZE
            pool_toks = kv_pool_tokens or min(self.max_context * 2, DEFAULT_POOL_TOKEN_LIMIT)
            total_pages = plan.pool_pages if plan else (max(self.max_context, pool_toks) + page - 1) // page
            self.pool = SharedTQPagePool(self.engine.cfg, total_pages=total_pages, device=device)
            if radix_max_snapshots is None:
                info = getattr(self.engine, "dev_info", None)
                if info is not None and (not info.is_nvidia or info.total_vram_bytes <= DESKTOP_RADIX_CUTOFF_BYTES):
                    resolved_max_snapshots = DESKTOP_RADIX_MAX_SNAPSHOTS
                else:
                    resolved_max_snapshots = DEFAULT_RADIX_MAX_SNAPSHOTS
            else:
                resolved_max_snapshots = int(radix_max_snapshots)
            self.radix_cache = RadixPrefixCache(
                self.pool,
                snapshot_device="cpu",
                max_snapshots=resolved_max_snapshots,
                max_snapshot_bytes=radix_max_snapshot_bytes,
            )
            if self.draft_mode == "none":
                # Preserve the desktop/offload memory footprint unless more slots were requested.
                if max_batch is None:
                    info = self.engine.dev_info
                    if not info.is_nvidia or info.total_vram_bytes < DESKTOP_CUTOFF_BYTES:
                        max_batch = 1
                    elif info.total_vram_bytes < VRAM_TIER_256K_BYTES:
                        # A wide prefill workspace is cheap; 64 persistent KV slots are not.
                        max_batch = min(self.engine.ws.max_batch, DEFAULT_TC_BATCH_THRESHOLD)
                    else:
                        max_batch = self.engine.ws.max_batch
                self.scheduler = ContinuousBatchEngine(
                    self.engine, max_batch=max_batch, max_seq_len=self.max_context,
                    pool=self.pool, radix_cache=self.radix_cache,
                )
                return
            self.cache = self.pool.allocate_stream_view(max_seq_len=self.max_context, num_streams=1)
        else:
            self.cache = Box12KVCache(self.engine.cfg, max_seq_len=self.max_context, kv_mode=kv_mode, device=device)

        # Never start this executor alongside the continuous worker. Even sampled requests on a
        # speculative server use this queue: they share the same native workspace and page pool.
        self.drafter = create_drafter(
            self.engine, draft_mode=self.draft_mode, mtp_path=mtp_path or (base_dir / "mtp.safetensors"),
            max_seq_len=self.max_context, draft_passes=self.loop_draft_passes, k_mtp=self.dspark_k or 5,
        )
        self._loop = getattr(self.drafter, "loop_fallback", None) if uses_dspark else self.drafter
        self._single = ThreadPoolExecutor(max_workers=1, thread_name_prefix="box12-single")

    def health_info(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "status": "ok", "max_context": self.max_context, "kv_mode": self.kv_mode,
            "weight_mode": self.weight_mode, "draft_mode": self.draft_mode,
            "max_batch": self.scheduler.max_batch if self.scheduler else 1,
            "tc_batch_threshold": self.engine.tc_batch_threshold,
            "fp8_validation_only": self.fp8_validation_only,
            "prefix_cached_tokens": len(self._cached_ids),
        }
        if self.radix_cache is not None:
            # Snapshot accounting walks the live eviction lists. If the owner mutates
            # them during this read, return the previous snapshot instead of blocking it.
            try:
                self._last_stats = self.radix_cache.stats()
            except (RuntimeError, KeyError):
                pass
            rc = self._last_stats
            info.update(prefix_cached_tokens=rc["cached_tokens"], radix_cache=rc)
        if self.tier_plan is not None:
            plan = self.tier_plan
            info["tier_plan"] = {
                "cache_dtype": plan.cache_dtype, "cached_layers": plan.cached_layers,
                "cache_dense": plan.cache_dense, "cache_unembed": plan.cache_unembed,
                "pool_pages": plan.pool_pages, "target_bytes": plan.target_bytes,
                "projected_bytes": plan.projected_bytes,
            }
        return info

    def submit(self, request: BatchRequest, *, on_token: Callable[[int], None] | None = None) -> Future[BatchResult]:
        if self.scheduler is not None:
            return self.scheduler.submit(request, on_token=on_token)
        assert self._single is not None
        # Keep the client future cancellable even after the executor starts the operation.
        result: Future[BatchResult] = Future()

        def finish(task: Future[BatchResult]) -> None:
            if task.cancelled():
                result.cancel()
            elif result.set_running_or_notify_cancel():
                exc = task.exception()
                if exc is None:
                    result.set_result(task.result())
                else:
                    result.set_exception(exc)

        request = replace(request, prompt_ids=list(request.prompt_ids))
        work = self._single.submit(self._generate_single, request, on_token, result.cancelled)
        work.add_done_callback(finish)
        return result

    def shutdown(self) -> None:
        if self.scheduler is not None:
            self.scheduler.shutdown()
        elif self._single is not None:
            self._single.shutdown(wait=True, cancel_futures=True)

    def generate(
        self, prompt_ids: list[int], *, max_new_tokens: int, temperature: float = 0.0,
        top_p: float = 0.95, seed: int | None = None,
    ) -> tuple[list[int], int, float]:
        """Compatibility adapter. Only the calling client waits, never the admission queue."""
        req = _request(prompt_ids, max_new_tokens, temperature, top_p, seed, self.eos_id)
        result = self.submit(req).result()
        return result.token_ids, result.prefix_hit_tokens, result.wall_s

    def _draft_block(self, ids: list[int], remaining: int, incremental: bool) -> list[int]:
        # A radix hit (or resuming a verified block) restores target KV, not DSpark taps.
        use_loop = self.draft_mode == "loop" or self.cache.length > 0
        if use_loop and self._loop is None:
            self._loop = NativeLoopDrafter(self.engine, draft_passes=self.loop_draft_passes)
        drafter = self._loop if use_loop else self.drafter
        k = self.loop_draft_k if use_loop else self.dspark_k
        # Drafters return lists, not callbacks. Request at most an anchor + K + bonus.
        # Only the final prediction isn't in KV; it anchors the next call.
        limit = min(remaining, k + 2) if incremental else remaining
        tokens, _, _ = drafter.generate_greedy(
            ids, max_new_tokens=limit, K=k, kv_mode=self.kv_mode, cache=self.cache,
        )
        if not tokens or self.cache.length != len(ids) + len(tokens) - 1:
            raise RuntimeError("drafter returned inconsistent committed KV length")
        return tokens

    @torch.no_grad()
    def _generate_single(
        self, req: BatchRequest, on_token: Callable[[int], None] | None, cancelled: Callable[[], bool],
    ) -> BatchResult:
        if cancelled():
            raise CancelledError()
        start = time.perf_counter()
        prompt = req.prompt_ids
        if not prompt or req.max_new_tokens < 1 or len(prompt) + req.max_new_tokens > self.max_context:
            raise ValueError("invalid prompt or generation length")
        if min(prompt) < 0 or max(prompt) >= self.engine.cfg.vocabulary_size:
            raise ValueError("prompt token outside vocabulary")
        temp = req.temperature or 0.0
        top_p = req.top_p if req.top_p is not None else 1.0
        if not math.isfinite(temp) or temp < 0 or not 0 < top_p <= 1:
            raise ValueError("invalid sampling parameters")
        eos = self.eos_id if req.eos_token_id is None else req.eos_token_id
        draft_greedy = self.drafter is not None and temp == 0 and eos == self.eos_id
        draft_sampled = self.drafter is not None and temp > 0 and hasattr(self.drafter, "generate_sampled")
        draft = draft_greedy or draft_sampled
        dspark_obj = (
            self.drafter
            if draft_sampled and hasattr(self.drafter, "mark_restored_prefix")
            else (getattr(self.drafter, "dspark", None) if draft_sampled else None)
        )
        kept = 0
        radix = self.radix_cache
        if radix is not None:
            namespace = self.engine.radix_namespace(passes=self.engine.cfg.loop_passes, kv_mode=self.kv_mode)
            self.cache.reset()
            if dspark_obj is not None:
                kept = radix.match_and_restore(
                    prompt, self.cache, max_match_len=len(prompt) - 1, namespace=namespace, dspark=dspark_obj,
                )
            else:
                kept = radix.match_and_restore(prompt, self.cache, max_match_len=len(prompt) - 1, namespace=namespace)
        elif (not draft and self._cached_ids and len(self._cached_ids) == self.cache.length < len(prompt)
              and prompt[:self.cache.length] == self._cached_ids):
            kept = self.cache.length
        else:
            self.cache.reset()
        self._cached_ids = []
        ids = prompt.copy()
        try:
            if draft_sampled:
                if dspark_obj is not None:
                    dspark_obj._last_gen_dspark_synced = False
                if hasattr(self.drafter, "_last_gen_dspark_synced"):
                    self.drafter._last_gen_dspark_synced = False
                tokens, _, _ = self.drafter.generate_sampled(
                    prompt,
                    max_new_tokens=req.max_new_tokens,
                    temperature=temp,
                    top_p=top_p,
                    seed=req.seed,
                    K=self.dspark_k,
                    kv_mode=self.kv_mode,
                    cache=self.cache,
                    eos_token_id=eos,
                    on_token=on_token,
                    cancelled=cancelled,
                )
                ids.extend(tokens)
            else:
                if not draft_greedy:
                    logits = self.engine.forward_tokens(torch.tensor(prompt[kept:], dtype=torch.long), self.cache)
                    if temp > 0:
                        rng = torch.Generator(device=logits.device).manual_seed(req.seed)
                while len(ids) - len(prompt) < req.max_new_tokens:
                    if cancelled():
                        raise CancelledError()
                    if draft_greedy:
                        remaining = req.max_new_tokens - (len(ids) - len(prompt))
                        block = self._draft_block(ids, remaining, on_token is not None)
                    elif temp > 0:
                        from .dspark import sample_from_probs, sampling_probs_from_logits

                        if len(ids) > len(prompt):
                            logits = self.engine.decode_batch_step(torch.tensor([ids[-1]], device=self.cache.device), self.cache)
                        probs = sampling_probs_from_logits(logits[0], temp, top_p)
                        block = [sample_from_probs(probs, rng)]
                    elif len(ids) == len(prompt):
                        block = [int(logits[0].argmax().item())]
                    else:
                        block = [self.engine.decode_step_captured(ids[-1], self.cache, passes=self.engine.cfg.loop_passes)]
                    ids.extend(block)
                    if on_token is not None:
                        for token in block:
                            on_token(token)
                    if ids[-1] == eos:
                        break
            if cancelled():
                raise CancelledError()
            # The final prediction has not been consumed. Never publish a partially committed state.
            if self.cache.length != len(ids) - 1:
                raise RuntimeError("generated prefix does not match KV length")
            if radix is not None:
                save_dspark = (
                    dspark_obj
                    if (
                        dspark_obj is not None
                        and getattr(self.drafter, "_last_gen_dspark_synced", False)
                        and getattr(dspark_obj, "_last_gen_dspark_synced", False)
                    )
                    else None
                )
                if save_dspark is not None:
                    radix.insert_prefix(
                        ids[:-1], self.cache, stream_idx=0, save_snapshot=True,
                        namespace=namespace, dspark=save_dspark,
                    )
                else:
                    radix.insert_prefix(ids[:-1], self.cache, stream_idx=0, save_snapshot=True, namespace=namespace)
            else:
                self._cached_ids = ids[:-1]
        finally:
            if radix is not None:
                self.cache.reset()
        elapsed = time.perf_counter() - start
        out = ids[len(prompt):]
        return BatchResult(
            request_id=req.request_id, token_ids=out, finish_reason="eos" if ids[-1] == eos else "length",
            prefix_hit_tokens=kept, gen_tokens=len(out), wall_s=elapsed, decode_tok_per_s=len(out) / max(elapsed, 1e-6),
        )


def build_http_server(
    *,
    host: str,
    port: int,
    model_id: str,
    tokenizer: Tokenizer,
    template: jinja2.Template,
    eos_id: int,
    backend: Any,
    default_effort: float = DEFAULT_REASONING_EFFORT,
) -> ThreadingHTTPServer:
    msg_model_id = int(tokenizer.token_to_id(MESSAGE_MODEL))
    end_msg_id = int(tokenizer.token_to_id(END_MESSAGE))
    field_of_kind_ids = {int(tokenizer.token_to_id(k)): v for k, v in FIELD_OF_KIND.items() if tokenizer.token_to_id(k) is not None}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: Any) -> None:
            pass

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:
            p = self.path.split("?", 1)[0].rstrip("/")
            if p.endswith("/models"):
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": model_id,
                                "object": "model",
                                "owned_by": "local",
                                "context_length": backend.max_context,
                            }
                        ],
                    },
                )
            elif p.endswith("/health"):
                if hasattr(backend, "health_info"):
                    body = dict(backend.health_info())
                    body.setdefault("status", "ok")
                    body["model"] = model_id
                else:
                    body = {
                        "status": "ok",
                        "model": model_id,
                        "max_context": backend.max_context,
                        "prefix_cached_tokens": int(getattr(backend, "prefix_cached_tokens", 0)),
                    }
                self._send_json(200, body)
            else:
                self._send_json(404, {"error": {"message": "only /v1/models, /v1/chat/completions, and /health are served"}})

        def _disconnected(self) -> bool:
            # During prefill we may have nothing to write for seconds. Check for a peer FIN
            # without stealing any bytes from the HTTP request reader.
            ready, _, _ = select.select([self.connection], [], [], 0)
            return bool(ready) and not self.connection.recv(1, socket.MSG_PEEK)

        def _event(self, data: dict[str, Any] | str) -> None:
            text = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
            self.wfile.write(b"data: " + text.encode("utf-8") + b"\n\n")
            self.wfile.flush()

        def do_POST(self) -> None:
            self.close_connection = True
            if not self.path.split("?", 1)[0].rstrip("/").endswith("/chat/completions"):
                self._send_json(404, {"error": {"message": "only /v1/chat/completions is served"}})
                return
            try:
                raw_len = int(self.headers.get("Content-Length", 0))
                if raw_len <= 0:
                    raise ValueError("expected a nonempty request body")
                req = json.loads(self.rfile.read(raw_len))
                messages = template_messages(req["messages"])
                effort = req.get("reasoning_effort")
                if effort is None:
                    effort = default_effort
                rendered = template.render(messages=messages, tools=req.get("tools"), reasoning_effort=effort)
                prompt_ids = list(tokenizer.encode(rendered, add_special_tokens=False).ids)
            except (KeyError, ValueError, TypeError, AttributeError, jinja2.TemplateError) as exc:
                self._send_json(400, {"error": {"message": f"{type(exc).__name__}: {exc}", "type": "invalid_request_error"}})
                return

            room = backend.max_context - CONTEXT_MARGIN_TOKENS - len(prompt_ids)
            if room < 1:
                self._send_json(
                    400,
                    {
                        "error": {
                            "message": (
                                f"This model's maximum context length is {backend.max_context} tokens. "
                                f"However, your messages resulted in {len(prompt_ids)} tokens."
                            ),
                            "type": "invalid_request_error",
                            "code": "context_length_exceeded",
                        }
                    },
                )
                return

            ident = "chatcmpl-" + uuid.uuid4().hex
            metadata = {"id": ident, "created": int(time.time()), "model": model_id}
            try:
                wanted = req.get("max_completion_tokens")
                if wanted is None:
                    wanted = req.get("max_tokens")
                temperature = req.get("temperature")
                top_p = req.get("top_p")
                request = _request(
                    prompt_ids, min(DEFAULT_MAX_NEW_TOKENS if wanted is None else int(wanted), room),
                    0.0 if temperature is None else float(temperature),
                    0.95 if top_p is None else float(top_p), req.get("seed"), eos_id, ident,
                )
                streaming = bool(req.get("stream", False))
                stops = _stop_sequences(req.get("stop"))
            except (ValueError, TypeError, OverflowError) as exc:
                self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                return

            parser = _InklingStream(
                tokenizer, eos_id=eos_id, msg_model_id=msg_model_id, end_msg_id=end_msg_id,
                field_of_kind_ids=field_of_kind_ids, stops=stops,
            )
            # The owner only enqueues integer IDs. Tokenization, stop recognition and
            # potentially slow or broken sockets are isolated on this client's thread.
            events: queue.SimpleQueue[int | None] = queue.SimpleQueue()
            abort = threading.Event()

            def on_token(token: int) -> None:
                # Future.cancel only removes queued jobs. The scheduler isolates callback
                # exceptions to this row so an admitted client can retire on its next step.
                if abort.is_set():
                    raise CancelledError("client stopped generation")
                if streaming or stops:
                    events.put(token)

            future: Future[BatchResult] | None = None
            deltas: list[dict[str, Any]] = []
            started = False

            def emit(delta: dict[str, Any], finish: str | None = None, usage: dict[str, Any] | None = None) -> None:
                if not streaming:
                    deltas.append(delta)
                    return
                chunk = {
                    **metadata, "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                }
                if usage is not None:
                    chunk["usage"] = usage
                self._event(chunk)

            try:
                if hasattr(backend, "submit"):
                    # Keep the full single-stream speculative call when no token events
                    # are needed. Continuous jobs use the callback for active cancellation.
                    incremental = streaming or stops or getattr(backend, "scheduler", None) is not None
                    future = backend.submit(request, on_token=on_token if incremental else None)
                    # All token callbacks precede completion, even for an already-done request.
                    future.add_done_callback(lambda _: events.put(None))
                    if future.done():
                        future.result()  # send synchronous rejection as HTTP 500, not a second header
                else:
                    # Compatibility for third-party generate-only backends.
                    tokens, kept, _ = backend.generate(
                        prompt_ids, max_new_tokens=request.max_new_tokens, temperature=request.temperature,
                        top_p=request.top_p, seed=request.seed,
                    )
                    for token in tokens:
                        events.put(token)
                    events.put(None)

                if streaming:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("X-Accel-Buffering", "no")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    started = True
                    emit({"role": "assistant"})

                count = 0
                custom_stop = False
                while True:
                    try:
                        token = events.get(timeout=DISCONNECT_POLL_S)
                    except queue.Empty:
                        if self._disconnected():
                            return
                        continue
                    if token is None:
                        break
                    if parser.stopped:
                        continue
                    if delta := parser.feed(token):
                        emit(delta)
                    count += 1
                    if parser.stopped and token != eos_id:
                        # A custom stop is not known to the sampler. Never expose its suffix
                        # or wait for the remaining max_tokens budget to run out.
                        if future is not None and not future.done():
                            custom_stop = True
                            abort.set()
                            future.cancel()
                        break
                if future is not None:
                    if not custom_stop:
                        result = future.result()
                        kept = result.prefix_hit_tokens
                        # Plain non-stream requests skip the per-token queue entirely.
                        for token in result.token_ids[count:]:
                            if parser.stopped:
                                break
                            if delta := parser.feed(token):
                                emit(delta)
                            count += 1
                    else:
                        # No prefix count is available on an early client-side stop.
                        kept = None
                if delta := parser.flush():
                    emit(delta)
                usage = {
                    "prompt_tokens": len(prompt_ids), "completion_tokens": count,
                    "total_tokens": len(prompt_ids) + count,
                }
                if kept is not None:
                    usage["prompt_tokens_details"] = {"cached_tokens": kept}
                if streaming:
                    emit({}, parser.finish_reason, usage)
                    self._event("[DONE]")
                else:
                    self._send_json(200, {
                        **metadata, "object": "chat.completion", "usage": usage,
                        "choices": [{"index": 0, "message": _message(deltas), "finish_reason": parser.finish_reason}],
                    })
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return
            except Exception as exc:  # noqa: BLE001 - translate worker/decoder failures at the HTTP boundary
                error = {"error": {"message": f"{type(exc).__name__}: {exc}", "type": "server_error"}}
                if started:
                    self._event(error)
                    self._event("[DONE]")
                else:
                    self._send_json(500, error)
            finally:
                if future is not None and not future.done():
                    abort.set()
                    future.cancel()

    return ThreadingHTTPServer((host, port), Handler)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=os.environ.get("INKLING_SERVE_HOST", DEFAULT_HOST))
    parser.add_argument("--port", type=int, default=int(os.environ.get("INKLING_SERVE_PORT", DEFAULT_PORT)))
    parser.add_argument("--base-dir", type=Path, default=os.environ.get("SGLANG_TRELLIS_BASE_DIR"))
    parser.add_argument("--ckpt-dir", type=Path, default=os.environ.get("SGLANG_TRELLIS_CKPT_DIR"))
    parser.add_argument("--tq-signs", type=Path, default=os.environ.get("SGLANG_TRELLIS_TQ_SIGNS"))
    parser.add_argument("--model-id", default="inkling-2-mini-qah")
    parser.add_argument("--kv-mode", choices=("tq", "bf16"), default="tq")
    parser.add_argument(
        "--max-context",
        default=DEFAULT_MAX_CONTEXT,
        help="'auto' (256K on >=40GB, 128K on 16-39GB, 64K on 12-15GB, 16K on <12GB) or positive int",
    )
    parser.add_argument("--weight-mode", choices=("packed", "fp8_cache", "bf16_loop", "auto_tier"), default="packed",
                        help="auto_tier plans dedicated NVIDIA TQ capacity. Explicit fp8_cache is quantized (validation only until gated).")
    parser.add_argument("--max-batch", type=int, default=None, help="Workspace/slot upper bound, 1..128; single queue with drafting or BF16 KV")
    parser.add_argument("--tc-batch-threshold", type=int, default=DEFAULT_TC_BATCH_THRESHOLD, help="Minimum TC width (>=9)")
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument("--lossless", action="store_true", help="BF16 cache storage, not a claim of Wave32 arithmetic parity")
    precision.add_argument("--fp8-validated", action="store_true", help="Attest real 64K KL/logit parity; otherwise auto_tier uses BF16")
    parser.add_argument(
        "--draft-mode",
        choices=("auto", "none", "dspark", "loop", "two_tier"),
        default="auto",
        help="Speculative decode mode ('auto' chooses 'dspark' if --dspark-k > 0 else 'none')",
    )
    parser.add_argument("--dspark-k", type=int, choices=range(MAX_EXACT_K + 1), default=0, help="0=bare decode, 4=DSpark K=4 lossless speculative decode")
    parser.add_argument("--loop-draft-k", type=int, choices=range(1, MAX_EXACT_K + 1), default=4, help="Loop self-draft block length K for --draft-mode loop")
    parser.add_argument("--loop-draft-passes", type=int, choices=(1, 2), default=2)
    parser.add_argument("--kv-pool-tokens", type=int, default=None, help="Shared TQ KV pool token budget")
    _env_snaps = os.environ.get("SGLANG_TRELLIS_RADIX_MAX_SNAPSHOTS")
    _env_snap_bytes = os.environ.get("SGLANG_TRELLIS_RADIX_MAX_SNAPSHOT_BYTES")
    parser.add_argument(
        "--radix-max-snapshots",
        type=int,
        default=int(_env_snaps) if _env_snaps else None,
        help="Max CPU radix prefix snapshots (default: 4 on ROCm/<=18GiB GPUs, 64 otherwise)",
    )
    parser.add_argument(
        "--radix-max-snapshot-bytes",
        type=int,
        default=int(_env_snap_bytes) if _env_snap_bytes else None,
        help="Optional byte budget for CPU radix prefix snapshots",
    )
    parser.add_argument("--mtp-path", type=Path, default=None)
    parser.add_argument("--reasoning-effort", type=float, default=DEFAULT_REASONING_EFFORT)
    parser.add_argument("--expert-vram-budget-gb", default=None, help="None=all-VRAM, 'auto', or float GB for hot experts")
    parser.add_argument("--atlas-json", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.base_dir is None or args.ckpt_dir is None:
        parser.error("Provide --base-dir and --ckpt-dir (or SGLANG_TRELLIS_BASE_DIR / SGLANG_TRELLIS_CKPT_DIR)")

    tokenizer = Tokenizer.from_file(str(args.base_dir / "tokenizer.json"))
    template = load_chat_template(args.base_dir / "chat_template.jinja")
    eos_text = json.loads((args.base_dir / "tokenizer_config.json").read_text(encoding="utf-8"))["eos_token"]
    eos_id = int(tokenizer.token_to_id(eos_text))

    backend = Box12GenerationBackend(
        base_dir=args.base_dir,
        ckpt_dir=args.ckpt_dir,
        tq_signs_path=args.tq_signs,
        kv_mode=args.kv_mode,
        max_context=args.max_context,
        dspark_k=args.dspark_k,
        draft_mode=args.draft_mode,
        loop_draft_k=args.loop_draft_k,
        loop_draft_passes=args.loop_draft_passes,
        weight_mode=args.weight_mode,
        max_batch=args.max_batch,
        tc_batch_threshold=args.tc_batch_threshold,
        lossless=args.lossless,
        fp8_validated=args.fp8_validated,
        kv_pool_tokens=args.kv_pool_tokens,
        radix_max_snapshots=args.radix_max_snapshots,
        radix_max_snapshot_bytes=args.radix_max_snapshot_bytes,
        mtp_path=args.mtp_path,
        expert_vram_budget_gb=args.expert_vram_budget_gb,
        atlas_json=args.atlas_json,
        device=args.device,
    )
    try:
        if eos_id != backend.eos_id:
            raise ValueError("tokenizer and model disagree on EOS token")
        with build_http_server(
            host=args.host, port=args.port, model_id=args.model_id, tokenizer=tokenizer,
            template=template, eos_id=eos_id, backend=backend, default_effort=args.reasoning_effort,
        ) as server:
            print(
                f"[serve_openai] serving {args.model_id} | {json.dumps(backend.health_info())} "
                f"vram_w={backend.weights.vram_weight_bytes/1e9:.3f}GB host_w={backend.weights.host_weight_bytes/1e9:.3f}GB "
                f"| http://{args.host}:{args.port}/v1", flush=True,
            )
            server.serve_forever()
    finally:
        backend.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

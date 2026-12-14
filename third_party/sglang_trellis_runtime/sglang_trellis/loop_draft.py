# SPDX-License-Identifier: Apache-2.0
"""Native Loop Drafting & Two-Tier Speculative Decoding (`none | dspark | loop | two_tier`).

Zero-extra-weight self-drafting (`NativeLoopDrafter`) and hierarchical two-tier speculative
decoding (`TwoTierDrafter`: DSpark Tier-1 -> 2-pass Loop Tier-2 -> 3-pass Full Verify):
  - `passes=2` skips Pass 3 (visits 30..41) while running Stem (0..5), Pass 1 (6..17),
    Pass 2 (18..29), and Coda (42..47) -> 36 visits instead of 48.
  - Because `passes=2` mutates conv histories and future KV slots for visits 0..29 and 42..47,
    we snapshot all 48x4 conv histories at `anchor_pos`, restore them + `cache.length = anchor_pos`
    before the batched `passes=3` verification pass, and overwrite `[anchor_pos, anchor_pos+B)`
    cleanly (within `ROLLBACK_SLOTS=64` headroom so no live sliding-window key is ever clobbered).
  - After verification, `box12_dspark_conv_rollback_launch` (or exact slice restore on CPU)
    rewinds all 48x4 conv histories to `anchor_pos + committed` in one launch. Restrict
    verification to B <= 8 to stay on the single-token Split-K path.
"""

from __future__ import annotations

import time
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch

from . import native_plan
from .dspark import (
    DSPARK_BLOCK,
    DSPARK_K_MAX,
    DSparkDrafter,
    _check_verify_batch,
    _prefill_with_taps,
    _prepare_speculative_write,
)
from .kv_cache import Box12KVCache

DraftMode = Literal["none", "dspark", "loop", "two_tier"]
DRAFT_MODES: tuple[str, ...] = ("none", "dspark", "loop", "two_tier")


@dataclass
class TwoTierStats:
    tokens_generated: int = 0
    verify_steps: int = 0
    draft_proposed: int = 0
    draft_accepted: int = 0
    tier1_proposed: int = 0
    tier1_accepted: int = 0
    tier2_proposed: int = 0
    tier2_accepted: int = 0
    draft_sec: float = 0.0
    tier1_sec: float = 0.0
    tier2_sec: float = 0.0
    verify_sec: float = 0.0
    total_sec: float = 0.0

    @property
    def accept_rate(self) -> float:
        return self.draft_accepted / max(1, self.draft_proposed)

    @property
    def tier1_accept_rate(self) -> float:
        return self.tier1_accepted / max(1, self.tier1_proposed)

    @property
    def tier2_accept_rate(self) -> float:
        return self.tier2_accepted / max(1, self.tier2_proposed)

    @property
    def tok_per_verify(self) -> float:
        return self.tokens_generated / max(1, self.verify_steps)

    @property
    def tok_per_s(self) -> float:
        return self.tokens_generated / max(1e-9, self.total_sec)


class _ConvRollbackHelper:
    """Reusable 48x4 conv capture + single-kernel GPU (or CPU) rollback helper."""

    def __init__(self, engine: Any, max_verify_batch: int) -> None:
        self.eng = engine
        self.device = torch.device(getattr(engine, "device", "cpu"))
        self.lib = getattr(engine, "lib", None)
        self._native = self.device.type == "cuda" and self.lib is not None
        self.max_verify_batch = int(max_verify_batch)
        self.capture_dict: dict[tuple[int, str], torch.Tensor] = {}
        self.pre_draft_conv: list[dict[str, torch.Tensor]] = []
        taps_m1 = engine.cfg.key_value_convolution_taps - 1
        hkv_d = engine.cfg.key_value_heads * engine.cfg.head_size
        h_dim = engine.cfg.hidden_size
        specs = (
            ("keys", hkv_d),
            ("values", hkv_d),
            ("attention_output", h_dim),
            ("expert_output", h_dim),
        )
        for v_idx in range(len(engine.cfg.visit_order())):
            saved_v: dict[str, torch.Tensor] = {}
            for hname, ch in specs:
                self.capture_dict[(v_idx, hname)] = torch.empty(
                    (self.max_verify_batch + taps_m1, ch), dtype=torch.float32, device=self.device
                )
                saved_v[hname] = torch.empty((taps_m1, ch), dtype=torch.float32, device=self.device)
            self.pre_draft_conv.append(saved_v)

        self._rb_plan: Any = None
        self._rb_dst_ptrs: torch.Tensor | None = None
        self._rb_src_ptrs: torch.Tensor | None = None
        self._saved_ptrs: torch.Tensor | None = None
        self._rb_widths: torch.Tensor | None = None
        self._batch_graphs: dict[tuple, torch.cuda.CUDAGraph] = {}
        self._batch_graph_hits: dict[tuple, int] = {}
        self._batch_graph_finalizers: dict[int, weakref.finalize] = {}
        self._preds_dev: torch.Tensor | None = (
            torch.empty(self.max_verify_batch, dtype=torch.int64, device=self.device)
            if self.device.type == "cuda"
            else None
        )

    def _register_cache_finalizer(self, cache: Box12KVCache) -> None:
        cid = id(cache)
        if cid in self._batch_graph_finalizers:
            return

        def _evict(gd=self._batch_graphs, hd=self._batch_graph_hits, fins=self._batch_graph_finalizers, tcid=cid) -> None:
            for k in [k for k in gd if k[0][0] == tcid]:
                gd.pop(k, None)
            for k in [k for k in hd if k[0][0] == tcid]:
                hd.pop(k, None)
            fins.pop(tcid, None)

        self._batch_graph_finalizers[cid] = weakref.finalize(cache, _evict)

    def run_native_batch(
        self,
        token_ids: list[int],
        cache: Box12KVCache,
        *,
        passes: int,
        capture: bool,
        taps_out: torch.Tensor | None = None,
        prepared_plan: Any = None,
        use_graph: bool = False,
        capture_eager: bool = False,
    ) -> list[int]:
        """Execute a native GPU verify/draft batch, optionally reusing a CUDA graph (NVIDIA only)."""
        B = len(token_ids)
        start_pos = cache.length
        ws = self.eng.ws
        sub_t = torch.tensor(token_ids, dtype=torch.long)
        if self.eng.w.embed_on_gpu:
            ws.next_tok_i64[:B].copy_(sub_t, non_blocking=True)
            torch.index_select(self.eng.w.embed_weight, 0, ws.next_tok_i64[:B], out=ws.embed_in[:B])
        else:
            ws.embed_in[:B].copy_(self.eng.w.embed_weight[sub_t], non_blocking=True)
        self.eng._positions(ws, start_pos, B)

        cap_dict = self.capture_dict if capture else None
        plan = None
        if capture:
            if B > self.max_verify_batch:
                raise ValueError(f"Batch B={B} exceeds conv capture capacity {self.max_verify_batch}")
            if not native_plan.is_plan_stale(cache, prepared_plan, capture_dict=self.capture_dict, batch=B):
                plan = prepared_plan
            else:
                plan = self.ensure_plan(cache)
        preds_dev = self._preds_dev
        can_graph = bool(use_graph and getattr(self.eng, "can_graph", False) and preds_dev is not None and B <= preds_dev.numel())
        if not can_graph:
            self.eng._run_48_visits_core(
                B, cache, ws, passes=passes, return_all_logits=True,
                dspark_taps=taps_out, capture_dict=cap_dict, prepared_plan=plan,
            )
            cache.active_passes = passes
            cache.length = start_pos + B
            return torch.argmax(ws.logits[:B], dim=-1).tolist()

        cap_ptr = int(self.capture_dict[(0, "keys")].data_ptr()) if capture else 0
        gkey = (
            self.eng._graph_key(cache, B),
            passes,
            capture,
            cap_ptr,
            id(plan) if plan is not None else 0,
            taps_out.data_ptr() if taps_out is not None else 0,
        )
        g = self._batch_graphs.get(gkey)
        if g is None:
            self._register_cache_finalizer(cache)
            hits = self._batch_graph_hits.get(gkey, 0) + 1
            self._batch_graph_hits[gkey] = hits
            # Capture full-width verify batches immediately; capture shorter tail widths only if they repeat.
            if not capture_eager and hits < 2:
                self.eng._run_48_visits_core(
                    B, cache, ws, passes=passes, return_all_logits=True,
                    dspark_taps=taps_out, capture_dict=cap_dict, prepared_plan=plan,
                )
                cache.active_passes = passes
                cache.length = start_pos + B
                torch.argmax(ws.logits[:B], dim=-1, out=preds_dev[:B])
                return preds_dev[:B].tolist()

            saved_conv = cache.snapshot_visits(range(len(self.eng.cfg.visit_order())))
            side = torch.cuda.Stream(self.device)
            current = torch.cuda.current_stream(self.device)
            side.wait_stream(current)
            try:
                with torch.cuda.stream(side):
                    for _ in range(2):
                        self.eng._run_48_visits_core(
                            B, cache, ws, passes=passes, return_all_logits=True,
                            dspark_taps=taps_out, capture_dict=cap_dict, prepared_plan=plan,
                        )
                        torch.argmax(ws.logits[:B], dim=-1, out=preds_dev[:B])
                    cache.restore_visits(range(len(self.eng.cfg.visit_order())), saved_conv)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=side, capture_error_mode="thread_local"):
                        self.eng._run_48_visits_core(
                            B, cache, ws, passes=passes, return_all_logits=True,
                            dspark_taps=taps_out, capture_dict=cap_dict, prepared_plan=plan,
                        )
                        torch.argmax(ws.logits[:B], dim=-1, out=preds_dev[:B])
            finally:
                current.wait_stream(side)
                cache.restore_visits(range(len(self.eng.cfg.visit_order())), saved_conv)
                cache.length = start_pos

            cid = id(cache)
            pool = getattr(cache, "_page_pool", None)
            pool_gen = getattr(pool, "pool_generation", 0) if pool is not None else 0
            for old_k in [k for k in self._batch_graphs if k[0][0] == cid and k[0][-1] != pool_gen]:
                self._batch_graphs.pop(old_k, None)
            for old_k in [k for k in self._batch_graph_hits if k[0][0] == cid and k[0][-1] != pool_gen]:
                self._batch_graph_hits.pop(old_k, None)
            self._batch_graphs[gkey] = g

        g.replay()
        cache.active_passes = passes
        cache.length = start_pos + B
        return preds_dev[:B].tolist()

    def _copy_histories(self, cache: Box12KVCache, *, restore: bool) -> None:
        if self._native:
            # ensure_plan installs stable tables once per cache. The
            # rollback destinations are also the live histories during draft.
            live, saved = self._rb_dst_ptrs, self._saved_ptrs
            if live is None or saved is None or self._rb_widths is None:
                raise RuntimeError("Missing conv pointer tables")
            dst, src = (live, saved) if restore else (saved, live)
            rc = self.lib.box12_dspark_conv_copy_launch(
                dst.data_ptr(), src.data_ptr(), self._rb_widths.data_ptr(),
                self._rb_widths.numel(), self.eng._stream(),
            )
            if rc:
                raise RuntimeError(f"Conv history copy failed rc={rc}")
            return
        for vs, saved_v in zip(cache.visits, self.pre_draft_conv, strict=True):
            for name, history in vs.conv.items():
                if restore:
                    history.copy_(saved_v[name])
                else:
                    saved_v[name].copy_(history)

    @contextmanager
    def speculative_draft(self, cache: Box12KVCache, batch: int) -> Iterator[None]:
        """Reserve the whole speculative tail before saving or entering a graph."""
        _prepare_speculative_write(self.eng, cache, batch)
        start, passes = cache.length, cache.active_passes
        self._copy_histories(cache, restore=False)
        try:
            yield
        finally:
            self._copy_histories(cache, restore=True)
            cache.length = start
            cache.active_passes = passes

    def ensure_plan(self, cache: Box12KVCache) -> Any:
        if not self._native:
            return None
        plan = native_plan.cache_plan(cache, self.capture_dict, self.max_verify_batch)
        if plan is self._rb_plan:
            return plan
        # Evict any captured verify graphs for this cache when the underlying plan or pool moved.
        cid = id(cache)
        for k in [k for k in self._batch_graphs if k[0][0] == cid]:
            self._batch_graphs.pop(k, None)
        for k in [k for k in self._batch_graph_hits if k[0][0] == cid]:
            self._batch_graph_hits.pop(k, None)
        if cache.config.key_value_convolution_taps != 4:
            raise ValueError("Native conv history copies require three live taps")
        dsts: list[int] = []
        saved: list[int] = []
        srcs: list[int] = []
        wds: list[int] = []
        hkv_d = cache.config.key_value_heads * cache.config.head_size
        h_dim = cache.config.hidden_size
        specs = (("keys", hkv_d), ("values", hkv_d), ("attention_output", h_dim), ("expert_output", h_dim))
        for v_idx in range(len(cache.visits)):
            vconv = cache.visits[v_idx].conv
            for hname, ch in specs:
                history = vconv[hname]
                snapshot = self.pre_draft_conv[v_idx][hname]
                if (history.shape != snapshot.shape or history.device != snapshot.device
                        or history.dtype != torch.float32 or not history.is_contiguous()
                        or ch % 4 or history.data_ptr() % 16):
                    raise ValueError(f"Invalid float4 conv history at visit {v_idx}: {hname}")
                dsts.append(history.data_ptr())
                saved.append(snapshot.data_ptr())
                srcs.append(int(self.capture_dict[(v_idx, hname)].data_ptr()))
                wds.append(ch)
        self._saved_ptrs = torch.tensor(saved, dtype=torch.uint64, device=self.device)
        self._rb_dst_ptrs = torch.tensor(dsts, dtype=torch.uint64, device=self.device)
        self._rb_src_ptrs = torch.tensor(srcs, dtype=torch.uint64, device=self.device)
        self._rb_widths = torch.tensor(wds, dtype=torch.int32, device=self.device)
        self._rb_plan = plan
        return plan

    def rollback_after_verify(self, cache: Box12KVCache, committed: int) -> None:
        """Rewind all 48x4 conv histories to state right after `committed` verified tokens."""
        if (
            self._native
            and self._rb_dst_ptrs is not None
            and self._rb_src_ptrs is not None
            and self._rb_widths is not None
        ):
            rc = self.lib.box12_dspark_conv_rollback_launch(
                int(self._rb_dst_ptrs.data_ptr()),
                int(self._rb_src_ptrs.data_ptr()),
                int(self._rb_widths.data_ptr()),
                len(cache.visits) * 4,
                committed,
                self.eng._stream(),
            )
            if rc:
                raise RuntimeError(f"Conv rollback failed rc={rc}")
            return
        taps_m1 = cache.config.key_value_convolution_taps - 1
        for v_idx, vs in enumerate(cache.visits):
            for hname, dst in vs.conv.items():
                cap = self.capture_dict[(v_idx, hname)]
                dst.copy_(cap[committed : committed + taps_m1])


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class NativeLoopDrafter:
    """Zero-extra-weight Loop Drafter on `NativeBox12Engine` (`passes=2` draft -> `passes=3` verify).

    Greedy verification with exact rollback:
      1. Saves 48x4 conv histories at `anchor_pos`.
      2. Autoregressively drafts `cur_k` tokens using `passes=draft_passes` (default 2 = 36 visits).
      3. Restores conv histories & `cache.length = anchor_pos`.
      4. Verifies `B = cur_k + 1` tokens in ONE batched `passes=3` (48 visits) forward call with
         `capture_dict` enabled, cleanly overwriting all `[anchor_pos, anchor_pos + B)` KV slots.
      5. Emits longest exact greedy match + 1 bonus/corrected token, rewinds `cache.length` and
         all 48x4 conv histories via single-kernel rollback.
    """

    def __init__(
        self,
        engine: Any,
        *,
        draft_passes: int = 2,
        max_draft_k: int = DSPARK_K_MAX,
    ) -> None:
        if draft_passes not in (1, 2):
            raise ValueError(f"draft_passes must be 1 or 2, got {draft_passes}")
        # Legacy callers provisioned a capacity of 8. Keep accepting that
        # allocation hint, but never verify 8 proposals plus an anchor.
        if type(max_draft_k) is not int or not 1 <= max_draft_k <= DSPARK_BLOCK:
            raise ValueError(f"max_draft_k must be in 1..{DSPARK_K_MAX}, got {max_draft_k}")
        self.eng = engine
        self.cfg = engine.cfg
        self.device = torch.device(getattr(engine, "device", "cpu"))
        self.draft_passes = int(draft_passes)
        self.max_draft_k = min(max_draft_k, DSPARK_K_MAX)
        self._rb = _ConvRollbackHelper(engine, max_verify_batch=self.max_draft_k + 1)

    @torch.no_grad()
    def _verify_batch(
        self,
        verify_ids: list[int],
        cache: Box12KVCache,
        *,
        passes: int,
        capture: bool,
        prepared_plan: Any = None,
        use_graph: bool = False,
        capture_eager: bool = False,
    ) -> list[int]:
        B = len(verify_ids)
        if capture and B > self._rb.max_verify_batch:
            raise ValueError(f"Batch B={B} exceeds conv capture capacity {self._rb.max_verify_batch}")
        _prepare_speculative_write(self.eng, cache, B)
        if hasattr(self.eng, "_run_48_visits_core") and self.device.type == "cuda":
            return self._rb.run_native_batch(
                verify_ids,
                cache,
                passes=passes,
                capture=capture,
                prepared_plan=prepared_plan,
                use_graph=use_graph,
                capture_eager=capture_eager,
            )

        # Generic / CPU-mock path via `forward_tokens(..., capture_dict=...)`
        lg = self.eng.forward_tokens(
            torch.tensor(verify_ids, dtype=torch.long),
            cache,
            num_passes=passes,
            return_all_logits=True,
            capture_dict=self._rb.capture_dict if capture else None,
        )
        return torch.argmax(lg[:B], dim=-1).tolist()

    @torch.no_grad()
    def _draft_step(self, tok_id: int, cache: Box12KVCache, *, use_graph: bool) -> int:
        _prepare_speculative_write(self.eng, cache, 1)
        if use_graph and getattr(self.eng, "can_graph", False):
            return self.eng.decode_step_captured(tok_id, cache, passes=self.draft_passes)
        if hasattr(self.eng, "_decode_step_eager") and self.device.type == "cuda":
            return self.eng._decode_step_eager(tok_id, cache, passes=self.draft_passes)
        lg = self.eng.forward_tokens(
            torch.tensor([tok_id], dtype=torch.long),
            cache,
            num_passes=self.draft_passes,
            return_all_logits=False,
        )
        return int(torch.argmax(lg[0]).item())

    @torch.no_grad()
    def generate_greedy(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 128,
        K: int = 4,
        kv_mode: str = "tq",
        use_graph: bool | None = None,
        cache: Box12KVCache | None = None,
        eos_token_id: int | None = None,
        on_token: Any = None,
        cancelled: Any = None,
    ) -> tuple[list[int], Box12KVCache, TwoTierStats]:
        """Exact lossless greedy generation accelerated by 2-pass Loop self-drafting."""
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")
        if type(K) is not int or not 1 <= K <= self.max_draft_k:
            raise ValueError(f"K must be in 1..{self.max_draft_k}, got {K}")
        _check_verify_batch(self.eng, K + 1)
        eos = self.cfg.end_of_sequence_token if eos_token_id is None else int(eos_token_id)
        if use_graph is None:
            use_graph = bool(getattr(self.eng, "can_graph", False))
        elif use_graph and not getattr(self.eng, "can_graph", False):
            use_graph = False

        needed_seq = len(prompt_ids) + max(0, max_new_tokens - 1)
        if cache is None:
            cache = Box12KVCache(self.cfg, max_seq_len=needed_seq + 32, kv_mode=kv_mode, device=self.device)
        elif cache.length >= len(prompt_ids):
            raise ValueError(
                f"Prefilled cache.length ({cache.length}) must be < len(prompt_ids) ({len(prompt_ids)})"
            )

        stats = TwoTierStats()
        if max_new_tokens <= 0 or (cancelled is not None and cancelled()):
            return [], cache, stats

        # Prefill uncached suffix (supports RadixPrefixCache hits where 0 < cache.length < len(prompt_ids))
        prefix_kept = cache.length
        suffix = prompt_ids[prefix_kept:]
        cache.ensure_stream_pages(0, len(prompt_ids), write_start=prefix_kept)
        lg = self.eng.forward_tokens(
            torch.tensor(suffix, dtype=torch.long),
            cache,
            num_passes=self.cfg.loop_passes,
            return_all_logits=False,
        )
        if cancelled is not None and cancelled():
            return [], cache, stats
        anchor_tok = int(torch.argmax(lg[0]).item())
        out = [anchor_tok]
        if on_token is not None:
            on_token(anchor_tok)
        if max_new_tokens <= 1 or anchor_tok == eos:
            return out, cache, stats

        prepared_plan = self._rb.ensure_plan(cache)
        _sync_if_cuda(self.device)
        t_start = time.perf_counter()

        while len(out) < max_new_tokens and anchor_tok != eos:
            if cancelled is not None and cancelled():
                break
            rem = max_new_tokens - len(out)
            cur_k = min(K, rem - 1) if rem > 1 else 0
            if cur_k == 0:
                _prepare_speculative_write(self.eng, cache, 1)
                if hasattr(self.eng, "_decode_step_eager") and self.device.type == "cuda":
                    nxt = self.eng._decode_step_eager(anchor_tok, cache, passes=self.cfg.loop_passes)
                else:
                    lg1 = self.eng.forward_tokens(
                        torch.tensor([anchor_tok], dtype=torch.long),
                        cache,
                        num_passes=self.cfg.loop_passes,
                        return_all_logits=False,
                    )
                    nxt = int(torch.argmax(lg1[0]).item())
                out.append(nxt)
                stats.tokens_generated += 1
                stats.verify_steps += 1
                if on_token is not None:
                    on_token(nxt)
                break

            anchor_pos = cache.length
            B = cur_k + 1
            with self._rb.speculative_draft(cache, B):
                # Tier-2 (2-pass Loop) autoregressive drafting
                td0 = time.perf_counter()
                draft_toks: list[int] = []
                tok = anchor_tok
                for _ in range(cur_k):
                    tok = self._draft_step(tok, cache, use_graph=use_graph)
                    draft_toks.append(tok)
                    if tok == eos:
                        break
                td1 = time.perf_counter()
                stats.draft_sec += td1 - td0
                stats.tier2_sec += td1 - td0

            cur_k_eff = len(draft_toks)
            B_eff = cur_k_eff + 1
            verify_ids = [anchor_tok] + draft_toks
            prepared_plan = self._rb.ensure_plan(cache)

            tv0 = time.perf_counter()
            preds = self._verify_batch(
                verify_ids,
                cache,
                passes=self.cfg.loop_passes,
                capture=True,
                prepared_plan=prepared_plan,
                use_graph=use_graph,
                capture_eager=(B_eff == K + 1),
            )
            tv1 = time.perf_counter()
            stats.verify_sec += tv1 - tv0

            a = 0
            while a < cur_k_eff and preds[a] == draft_toks[a]:
                a += 1

            accepted_seq = draft_toks[:a] + [preds[a]]
            hit_eos = False
            was_cancelled = False
            emitted = 0
            for tok_id in accepted_seq:
                if len(out) >= max_new_tokens:
                    break
                if cancelled is not None and cancelled():
                    was_cancelled = True
                    break
                out.append(tok_id)
                emitted += 1
                stats.tokens_generated += 1
                if on_token is not None:
                    on_token(tok_id)
                if tok_id == eos:
                    hit_eos = True
                    break

            committed = emitted
            accepted_emitted = min(a, emitted)
            stats.verify_steps += 1
            stats.draft_proposed += cur_k_eff
            stats.draft_accepted += accepted_emitted
            stats.tier2_proposed += cur_k_eff
            stats.tier2_accepted += accepted_emitted

            cache.length = anchor_pos + committed
            if committed < B_eff:
                self._rb.rollback_after_verify(cache, committed)

            if hit_eos or was_cancelled or len(out) >= max_new_tokens:
                break
            anchor_tok = preds[a]

        _sync_if_cuda(self.device)
        stats.total_sec = time.perf_counter() - t_start
        return out, cache, stats


class TwoTierDrafter:
    """Two-Tier Speculative Decoding: DSpark Tier-1 -> 2-pass Loop Tier-2 -> 3-pass Full Verify.

    When `dspark` is None (e.g. `mtp.safetensors` absent), falls back cleanly to `NativeLoopDrafter`.
    """

    def __init__(
        self,
        engine: Any,
        dspark: DSparkDrafter | Any | None = None,
        *,
        draft_passes: int = 2,
        k_mtp: int = 5,
        extra_loop_k: int = 0,
    ) -> None:
        if draft_passes not in (1, 2):
            raise ValueError(f"draft_passes must be 1 or 2, got {draft_passes}")
        self.eng = engine
        self.cfg = engine.cfg
        self.device = torch.device(getattr(engine, "device", "cpu"))
        self.dspark = dspark
        self.draft_passes = int(draft_passes)
        self.k_mtp = k_mtp
        self.extra_loop_k = max(0, int(extra_loop_k))
        self.loop_fallback = NativeLoopDrafter(engine, draft_passes=draft_passes)
        self._rb = self.loop_fallback._rb

    @torch.no_grad()
    def _run_batch(
        self,
        token_ids: list[int],
        cache: Box12KVCache,
        *,
        passes: int,
        capture: bool,
        taps_out: torch.Tensor | None = None,
        prepared_plan: Any = None,
        use_graph: bool = False,
        capture_eager: bool = False,
    ) -> list[int]:
        B = len(token_ids)
        _prepare_speculative_write(self.eng, cache, B)
        if hasattr(self.eng, "_run_48_visits_core") and self.device.type == "cuda":
            return self._rb.run_native_batch(
                token_ids,
                cache,
                passes=passes,
                capture=capture,
                taps_out=taps_out,
                prepared_plan=prepared_plan,
                use_graph=use_graph,
                capture_eager=capture_eager,
            )

        # Generic / CPU-mock path
        taps_list: list[torch.Tensor] | None = [] if taps_out is not None else None
        lg = self.eng.forward_tokens(
            torch.tensor(token_ids, dtype=torch.long),
            cache,
            num_passes=passes,
            return_all_logits=True,
            dspark_taps_out=taps_list,
            capture_dict=self._rb.capture_dict if capture else None,
        )
        if taps_out is not None and taps_list:
            taps_out[:B].copy_(taps_list[0][:B])
        return torch.argmax(lg[:B], dim=-1).tolist()

    @torch.no_grad()
    def generate_greedy(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 128,
        K: int | None = None,
        kv_mode: str = "tq",
        use_graph: bool | None = None,
        cache: Box12KVCache | None = None,
        eos_token_id: int | None = None,
        on_token: Any = None,
        cancelled: Any = None,
    ) -> tuple[list[int], Box12KVCache, TwoTierStats]:
        """Exact lossless greedy generation via DSpark Tier-1 -> 2-pass Loop Tier-2 -> 3-pass Verify."""
        k_mtp = self.k_mtp if K is None else K
        if type(k_mtp) is not int or not 1 <= k_mtp <= DSPARK_K_MAX:
            raise ValueError(f"k_mtp must be in 1..{DSPARK_K_MAX}, got {k_mtp}")
        eos = self.cfg.end_of_sequence_token if eos_token_id is None else int(eos_token_id)
        has_dspark_prefix = (
            self.dspark is not None
            and cache is not None
            and cache.length > 0
            and hasattr(self.dspark, "has_restored_prefix")
            and self.dspark.has_restored_prefix(cache)
            and cache.length < len(prompt_ids)
        )
        if self.dspark is None or (cache is not None and cache.length and not has_dspark_prefix):
            # Target-only prefix hits contain target KV and conv state, not DSpark KV.
            return self.loop_fallback.generate_greedy(
                prompt_ids,
                max_new_tokens=max_new_tokens,
                K=k_mtp,
                kv_mode=kv_mode,
                use_graph=use_graph,
                cache=cache,
                eos_token_id=eos,
                on_token=on_token,
                cancelled=cancelled,
            )

        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")
        _check_verify_batch(self.eng, k_mtp + 1)
        max_verify_b = min(DSPARK_BLOCK, self.eng.ws.max_batch)
        if use_graph is None:
            use_graph = bool(getattr(self.eng, "can_graph", False))
        elif use_graph and not getattr(self.eng, "can_graph", False):
            use_graph = False

        # Tail blocks shrink via `cur_k1 = min(..., rem - 1)` and `max_t3_draft = min(..., rem - 1)`,
        # so total writes never exceed `len(prompt_ids) + max(0, max_new_tokens - 1)`.
        needed_seq = len(prompt_ids) + max(0, max_new_tokens - 1)
        dspark_limit = getattr(self.dspark, "max_seq_len", needed_seq + 32)
        if needed_seq > dspark_limit:
            raise ValueError(f"Requested sequence length {needed_seq} exceeds DSpark limit {dspark_limit}")
        if cache is None:
            cache = Box12KVCache(self.cfg, max_seq_len=max(dspark_limit, needed_seq + 32), kv_mode=kv_mode, device=self.device)

        stats = TwoTierStats()
        if max_new_tokens <= 0 or (cancelled is not None and cancelled()):
            return [], cache, stats
        if has_dspark_prefix:
            start_pos = cache.length
            self.dspark.clear_restored_prefix()
            lg, last_taps = _prefill_with_taps(self.eng, self.dspark, prompt_ids, cache, start_pos=start_pos)
        else:
            self.dspark.reset()
            lg, last_taps = _prefill_with_taps(self.eng, self.dspark, prompt_ids, cache, start_pos=0)
        if cancelled is not None and cancelled():
            return [], cache, stats
        anchor_tok = int(torch.argmax(lg[0]).item())
        out = [anchor_tok]
        if on_token is not None:
            on_token(anchor_tok)
        if max_new_tokens <= 1 or anchor_tok == eos:
            return out, cache, stats

        prepared_plan = self._rb.ensure_plan(cache)
        verify_taps = getattr(self.dspark, "verify_taps", None)
        if verify_taps is None:
            verify_taps = torch.empty((max_verify_b, 4, self.cfg.hidden_size), dtype=torch.float32, device=self.device)

        _sync_if_cuda(self.device)
        t_start = time.perf_counter()

        while len(out) < max_new_tokens and anchor_tok != eos:
            if cancelled is not None and cancelled():
                break
            rem = max_new_tokens - len(out)
            cur_k1 = min(k_mtp, max_verify_b - 1, rem - 1) if rem > 1 else 0
            if cur_k1 == 0:
                _prepare_speculative_write(self.eng, cache, 1)
                if hasattr(self.eng, "_decode_step_eager") and self.device.type == "cuda":
                    nxt = self.eng._decode_step_eager(anchor_tok, cache, passes=self.cfg.loop_passes)
                else:
                    lg1 = self.eng.forward_tokens(
                        torch.tensor([anchor_tok], dtype=torch.long),
                        cache,
                        num_passes=self.cfg.loop_passes,
                        return_all_logits=False,
                    )
                    nxt = int(torch.argmax(lg1[0]).item())
                out.append(nxt)
                stats.tokens_generated += 1
                stats.verify_steps += 1
                if on_token is not None:
                    on_token(nxt)
                break

            anchor_pos = cache.length
            # Include the possible Tier-2 bonus and extension. No target page
            # may become writable for the first time inside a graph warmup.
            reserve = min(max_verify_b, rem, cur_k1 + 2 + self.extra_loop_k)
            with self._rb.speculative_draft(cache, reserve):
                # Tier 1: DSpark fast draft (touches ZERO target KV/conv)
                t1_0 = time.perf_counter()
                t1_toks = self.dspark.draft_k(
                    anchor_tok, anchor_pos, last_taps, K=cur_k1, use_graph=(use_graph and cur_k1 == k_mtp)
                )
                t1_1 = time.perf_counter()
                stats.tier1_sec += t1_1 - t1_0
                stats.draft_sec += t1_1 - t1_0

                # Tier 2: 2-pass Loop batched verification of `[anchor_tok] + t1_toks`
                t2_0 = time.perf_counter()
                t2_preds = self._run_batch(
                    [anchor_tok] + t1_toks,
                    cache,
                    passes=self.draft_passes,
                    capture=False,
                    use_graph=use_graph,
                    capture_eager=(cur_k1 == k_mtp),
                )
                a1 = 0
                while a1 < cur_k1 and t2_preds[a1] == t1_toks[a1]:
                    a1 += 1
                stats.tier1_proposed += cur_k1
                stats.tier1_accepted += a1

                # Tier-2 accepted prefix + Tier-2 bonus/corrected token
                t2_cand: list[int] = t1_toks[:a1] + [t2_preds[a1]]
                # Stop candidate right at first EOS if Tier 2 predicted EOS
                if eos in t2_cand:
                    eos_i = t2_cand.index(eos)
                    t2_cand = t2_cand[: eos_i + 1]
                # Optional extra 2-pass extension when Tier 1 was 100% accepted and room remains
                elif a1 == cur_k1 and self.extra_loop_k > 0:
                    ext_room = min(self.extra_loop_k, max_verify_b - 1 - len(t2_cand), rem - 1 - len(t2_cand))
                    ext_tok = t2_cand[-1]
                    for _ in range(max(0, ext_room)):
                        nxt_t2 = self._run_batch([ext_tok], cache, passes=self.draft_passes, capture=False)[0]
                        t2_cand.append(nxt_t2)
                        ext_tok = nxt_t2
                        if nxt_t2 == eos:
                            break
                t2_1 = time.perf_counter()
                stats.tier2_sec += t2_1 - t2_0
                stats.draft_sec += t2_1 - t2_0

            # Cap Tier-3 draft length to fit `max_verify_b` and remaining output budget (`rem - 1`)
            max_t3_draft = min(max_verify_b - 1, rem - 1)
            t2_cand = t2_cand[:max_t3_draft]
            k3 = len(t2_cand)
            B3 = k3 + 1
            if anchor_pos + B3 > dspark_limit:
                raise ValueError(f"TwoTier sequence limit exceeded: {anchor_pos} + {B3} > {dspark_limit}")

            # Tier 3: Full 3-pass lossless verification with conv capture & DSpark tap capture
            prepared_plan = self._rb.ensure_plan(cache)
            t3_0 = time.perf_counter()
            t3_preds = self._run_batch(
                [anchor_tok] + t2_cand,
                cache,
                passes=self.cfg.loop_passes,
                capture=True,
                taps_out=verify_taps,
                prepared_plan=prepared_plan,
                use_graph=use_graph,
                capture_eager=(B3 == k_mtp + 1),
            )
            t3_1 = time.perf_counter()
            stats.verify_sec += t3_1 - t3_0

            a3 = 0
            while a3 < k3 and t3_preds[a3] == t2_cand[a3]:
                a3 += 1

            accepted_seq = t2_cand[:a3] + [t3_preds[a3]]
            hit_eos = False
            was_cancelled = False
            emitted = 0
            for tok_id in accepted_seq:
                if len(out) >= max_new_tokens:
                    break
                if cancelled is not None and cancelled():
                    was_cancelled = True
                    break
                out.append(tok_id)
                emitted += 1
                stats.tokens_generated += 1
                if on_token is not None:
                    on_token(tok_id)
                if tok_id == eos:
                    hit_eos = True
                    break

            committed = emitted
            accepted_emitted = min(a3, emitted)
            stats.verify_steps += 1
            stats.draft_proposed += k3
            stats.draft_accepted += accepted_emitted
            stats.tier2_proposed += k3
            stats.tier2_accepted += accepted_emitted

            cache.length = anchor_pos + committed
            if committed < B3:
                self._rb.rollback_after_verify(cache, committed)

            if hit_eos or was_cancelled or len(out) >= max_new_tokens:
                break

            self.dspark.ingest_taps(verify_taps[:committed], anchor_pos)
            last_taps = verify_taps[committed - 1 : committed].clone()
            anchor_tok = t3_preds[a3]

        _sync_if_cuda(self.device)
        stats.total_sec = time.perf_counter() - t_start
        return out, cache, stats

    @torch.no_grad()
    def generate_sampled(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 128,
        temperature: float = 1.0,
        top_p: float = 1.0,
        seed: int | None = None,
        generator: torch.Generator | None = None,
        K: int | None = None,
        kv_mode: str = "tq",
        use_graph: bool | None = None,
        cache: Box12KVCache | None = None,
        eos_token_id: int | None = None,
        on_token: Any = None,
        cancelled: Any = None,
    ) -> tuple[list[int], Box12KVCache, TwoTierStats]:
        """Lossless sampled generation delegating to DSpark rejection sampling when available."""
        if temperature == 0.0:
            return self.generate_greedy(
                prompt_ids, max_new_tokens=max_new_tokens, K=K, kv_mode=kv_mode,
                use_graph=use_graph, cache=cache,
                eos_token_id=eos_token_id, on_token=on_token, cancelled=cancelled,
            )

        if self.dspark is not None and hasattr(self.dspark, "generate_sampled"):
            k_eff = self.k_mtp if K is None else K
            out, cache, ds_stats = self.dspark.generate_sampled(
                prompt_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                generator=generator,
                K=k_eff,
                kv_mode=kv_mode,
                use_graph=use_graph,
                cache=cache,
                eos_token_id=eos_token_id,
                on_token=on_token,
                cancelled=cancelled,
            )
            self._last_gen_dspark_synced = bool(getattr(self.dspark, "_last_gen_dspark_synced", False))
            stats = TwoTierStats(
                tokens_generated=ds_stats.tokens_generated,
                verify_steps=ds_stats.verify_steps,
                draft_accepted=ds_stats.draft_accepted,
                draft_proposed=ds_stats.draft_proposed,
                draft_sec=ds_stats.draft_sec,
                verify_sec=ds_stats.verify_sec,
                total_sec=ds_stats.total_sec,
                tier1_proposed=ds_stats.draft_proposed,
                tier1_accepted=ds_stats.draft_accepted,
            )
            return out, cache, stats

        # No DSpark drafter loaded: exact bare target sampling.
        from .dspark import sample_from_probs, sampling_probs_from_logits

        self._last_gen_dspark_synced = False
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")
        eos = self.cfg.end_of_sequence_token if eos_token_id is None else int(eos_token_id)
        if cache is None:
            needed = len(prompt_ids) + max(1, max_new_tokens) + 32
            cache = Box12KVCache(self.cfg, max_seq_len=max(2048, needed), kv_mode=kv_mode, device=self.device)
        if max_new_tokens <= 0 or (cancelled is not None and cancelled()):
            return [], cache, TwoTierStats()
        rng = generator
        if rng is None and seed is not None:
            rng = torch.Generator(device=self.device).manual_seed(int(seed))
        t_start = time.perf_counter()
        lg = self.eng.forward_tokens(torch.tensor(prompt_ids[cache.length:], dtype=torch.long), cache)
        if cancelled is not None and cancelled():
            return [], cache, TwoTierStats()
        tok = sample_from_probs(sampling_probs_from_logits(lg[0], temperature, top_p), rng)
        out = [tok]
        if on_token is not None:
            on_token(tok)
        stats = TwoTierStats()
        while len(out) < max_new_tokens and out[-1] != eos:
            if cancelled is not None and cancelled():
                break
            lg = self.eng.decode_batch_step(torch.tensor([out[-1]], device=cache.device), cache)
            tok = sample_from_probs(sampling_probs_from_logits(lg[0], temperature, top_p), rng)
            out.append(tok)
            stats.tokens_generated += 1
            stats.verify_steps += 1
            if on_token is not None:
                on_token(tok)
        _sync_if_cuda(self.device)
        stats.total_sec = time.perf_counter() - t_start
        return out, cache, stats


def create_drafter(
    engine: Any,
    *,
    draft_mode: DraftMode = "none",
    mtp_path: str | Path | None = None,
    max_seq_len: int = 16384,
    draft_global_cap: int | None = None,
    draft_passes: int = 2,
    k_mtp: int = 5,
    extra_loop_k: int = 0,
) -> DSparkDrafter | NativeLoopDrafter | TwoTierDrafter | None:
    """Unified factory for `draft_mode in {'none', 'dspark', 'loop', 'two_tier'}`."""
    if draft_mode not in DRAFT_MODES:
        raise ValueError(f"Unsupported draft_mode={draft_mode!r}; expected one of {DRAFT_MODES}")
    if draft_mode == "none":
        return None
    if draft_mode == "loop":
        return NativeLoopDrafter(engine, draft_passes=draft_passes)

    mtp_file = Path(mtp_path) if mtp_path is not None else None
    has_mtp = mtp_file is not None and mtp_file.exists()
    if draft_mode == "dspark":
        if not has_mtp:
            raise FileNotFoundError(f"draft_mode='dspark' requires mtp.safetensors (missing: {mtp_file})")
        return DSparkDrafter(engine, mtp_file, max_seq_len=max_seq_len, draft_global_cap=draft_global_cap)

    # draft_mode == "two_tier": cleanly falls back to pure loop drafting when mtp.safetensors is absent
    dspark = (
        DSparkDrafter(engine, mtp_file, max_seq_len=max_seq_len, draft_global_cap=draft_global_cap)
        if has_mtp
        else None
    )
    return TwoTierDrafter(
        engine,
        dspark,
        draft_passes=draft_passes,
        k_mtp=k_mtp,
        extra_loop_k=extra_loop_k,
    )

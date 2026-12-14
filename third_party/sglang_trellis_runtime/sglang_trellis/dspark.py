# SPDX-License-Identifier: Apache-2.0
"""Native Wave32 3-Layer DSpark / DFlare MTP Speculative Drafter for NativeBox12Engine.

Dual-target CUDA (sm_120) + ROCm HIP (gfx1200) exact lossless speculative decoding:
  - Uses Inkling-2-Mini's official `mtp.safetensors` (3 DFlare layers + recurrent Markov head).
  - Precomputes the exact Folded Q8-g32 Markov `lm_head` (`unembed @ hidden_out_w`, 54 MB VRAM)
    directly against the loaded Box-12 `b5c` unembed in ~20 ms at load time.
  - Drafts K in 1..7 tokens in ONE zero-host-sync GPU pass (~3-4 ms on RX 9060 XT, <1 ms on RTX PRO 6000).
  - Verifies B = K + 1 tokens in ONE batched NativeBox12Engine pass with exact 48-visit 3-tap
    conv history rollback, staying within the target's small-batch Split-K policy.
"""

from __future__ import annotations

import math
import os
import time
import weakref
from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from . import native_backend, native_plan
from .kv_cache import Box12KVCache
from .native_backend import NativeBox12Engine, enforce_vram_budget

DSPARK_D = 2304
DSPARK_Q_DIM = 3072
DSPARK_K_DIM = 1024
DSPARK_INTER = 9216
DSPARK_BLOCK = 8
DSPARK_K_MAX = 7
DSPARK_RANK = 256
DSPARK_LOCAL_EXTENT = 1024


def _check_verify_batch(engine: Any, batch: int) -> None:
    # Above B=8 the native single-stream Split-K policy changes. Check before
    # indexing fixed-size tap/embedding buffers, not just at the core launch.
    ws = engine.ws
    limit = min(DSPARK_BLOCK, ws.max_batch)
    if type(batch) is not int or not 1 <= batch <= limit:
        raise ValueError(f"Speculative batch B={batch} outside 1..{limit} (max_batch={ws.max_batch})")
    # The core chooses and checks the actual adaptive split count. Even one
    # split has to fit, including for graph replay (which bypasses the core).
    if batch > getattr(ws, "part_bs_cap", batch):
        raise ValueError(f"Speculative batch B={batch} exceeds attention workspace")


def _prepare_speculative_write(engine: Any, cache: Box12KVCache, batch: int) -> None:
    _check_verify_batch(engine, batch)
    start = cache.length
    cache.check_capacity(start, batch)
    cache.ensure_stream_pages(0, start + batch, write_start=start)


class _DraftTaps(list[torch.Tensor]):
    """Consume the target's append-only tap output without retaining the full prompt."""

    def __init__(self, drafter: Any, length: int, chunk_size: int, *, start_pos: int = 0) -> None:
        super().__init__()
        self.drafter = drafter
        self.length = length
        self.chunk_size = chunk_size
        self.first_needed = length - max(getattr(drafter, "kv_cap", [length]))
        self.position = int(start_pos)

    def append(self, taps: torch.Tensor) -> None:
        start = self.position
        self.position += taps.size(0)
        if self.position != min(start + self.chunk_size, self.length):
            raise RuntimeError("Target taps do not match the canonical prefill schedule")
        if self.position > self.first_needed:
            self.drafter.ingest_taps(taps, start)
        if self.position == self.length:
            super().append(taps[-1:].clone())


def _prefill_with_taps(
    engine: Any, drafter: Any, prompt_ids: list[int], cache: Box12KVCache, *, start_pos: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Use the target's exact chunk boundaries; keep only live draft history."""
    if start_pos == 0:
        if cache.length:
            raise ValueError("Cannot rebuild draft history from a target-only suffix")
        tokens = prompt_ids
    else:
        if cache.length != start_pos or not (0 < start_pos < len(prompt_ids)):
            raise ValueError(f"Invalid suffix prefill start_pos={start_pos} for cache.length={cache.length}, prompt={len(prompt_ids)}")
        tokens = prompt_ids[start_pos:]
    # A single forward lets the engine skip unembedding all nonfinal chunks.
    last = _DraftTaps(drafter, len(prompt_ids), native_backend.prefill_chunk_size(engine), start_pos=start_pos)
    logits = engine.forward_tokens(
        torch.tensor(tokens, dtype=torch.long), cache, num_passes=engine.cfg.loop_passes,
        return_all_logits=False, dspark_taps_out=last,
    )
    if not last:
        raise RuntimeError("Missing final target taps")
    if hasattr(drafter, "last_taps_dev") and isinstance(drafter.last_taps_dev, torch.Tensor):
        drafter.last_taps_dev.copy_(last[0])
    return logits, last[0]


def _draft_capacity(max_seq_len: int, draft_global_cap: int | None) -> int:
    if max_seq_len <= 0:
        raise ValueError("max_seq_len must be positive")
    if draft_global_cap is None:
        return max_seq_len
    if type(draft_global_cap) is not int or draft_global_cap <= 0:
        raise ValueError("draft_global_cap must be a positive integer or None")
    return min(max_seq_len, draft_global_cap)


def _draft_resident_bytes(cap: int) -> int:
    # Original fixed-weight/scratch allowance, plus BF16 K and V in all three layers.
    return 720_000_000 + (2 * DSPARK_LOCAL_EXTENT + cap) * DSPARK_K_DIM * 2 * 2


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def sampling_probs_from_logits(
    logits: torch.Tensor, temperature: float, top_p: float = 1.0,
) -> torch.Tensor:
    """Normalized FP32 sampling PMF matching `continuous_batch.py` stable-sort + searchsorted nucleus."""
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    if not math.isfinite(top_p) or not 0.0 < top_p <= 1.0:
        raise ValueError(f"top_p must be finite and in (0, 1], got {top_p}")
    orig_shape = logits.shape
    scores = logits.float().reshape(-1, orig_shape[-1])
    tiny = float(torch.finfo(torch.float32).tiny)
    temp = max(float(temperature), tiny)
    if top_p < 1.0:
        # Sort logits before scaling so ties break stably and extreme low temperatures never NaN.
        scores, order = scores.sort(dim=-1, descending=True, stable=True)
        scores = scores - scores.amax(dim=-1, keepdim=True)
        sorted_p = torch.softmax(scores / temp, dim=-1)
        cdf = sorted_p.cumsum(dim=-1)
        vocab = cdf.size(-1)
        top_p_t = torch.full((cdf.size(0), 1), float(top_p), dtype=cdf.dtype, device=cdf.device)
        # Keep the smallest prefix whose CDF reaches top_p (always at least top-1 token, zero
        # cumsum - p cancellation error; matches continuous_batch.py:306-315).
        cutoff = torch.searchsorted(cdf, top_p_t).clamp_max_(vocab - 1)
        idx = torch.arange(vocab, device=cdf.device).unsqueeze(0)
        filtered = sorted_p.masked_fill(idx > cutoff, 0.0)
        denom = filtered.sum(dim=-1, keepdim=True).clamp_min(tiny)
        filtered = filtered / denom
        probs = torch.zeros_like(sorted_p)
        probs.scatter_(-1, order, filtered)
    else:
        scores = scores - scores.amax(dim=-1, keepdim=True)
        probs = torch.softmax(scores / temp, dim=-1)
    return probs.reshape(orig_shape)


def sample_from_probs(probs: torch.Tensor, generator: torch.Generator | None = None) -> int:
    return int(torch.multinomial(probs, 1, generator=generator).item())


def speculative_reject_sample(
    target_probs: torch.Tensor,
    draft_tokens: list[int],
    draft_probs: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
) -> tuple[list[int], int]:
    """Exact Leviathan et al. / Chen et al. lossless speculative rejection sampling.

    Given normalized target PMFs `p[0..K]` (`target_probs`, shape `[K+1, V]`), drafted tokens
    `d[0..K-1]` sampled from normalized draft PMFs `q[0..K-1]` (`draft_probs`, shape `[K, V]`),
    returns `(accepted_draft_tokens, next_token)` whose joint distribution is mathematically
    identical to autoregressive sampling from `p` for any draft distribution `q`.
    """
    cur_k = len(draft_tokens)
    if target_probs.shape[0] < cur_k + 1 or draft_probs.shape[0] < cur_k:
        raise ValueError(
            f"Incompatible shapes for speculative_reject_sample: "
            f"target={tuple(target_probs.shape)}, draft={tuple(draft_probs.shape)}, K={cur_k}"
        )
    dev = target_probs.device
    accepted: list[int] = []
    u_vals = torch.rand((cur_k,), device=dev, dtype=torch.float32, generator=generator)
    rejected_at: int | None = None
    for i in range(cur_k):
        tok = int(draft_tokens[i])
        px = float(target_probs[i, tok].item())
        qx = float(draft_probs[i, tok].item())
        u = float(u_vals[i].item())
        # Strict `<` prevents wrongly accepting a zero-probability target token when u == 0.0.
        if px > 0.0 and (px >= qx or u * qx < px):
            accepted.append(tok)
        else:
            rejected_at = i
            break
    if rejected_at is not None:
        res = torch.clamp(target_probs[rejected_at] - draft_probs[rejected_at], min=0.0)
        res_sum = float(res.sum().item())
        if res_sum > 0.0 and math.isfinite(res_sum):
            next_tok = sample_from_probs(res / res_sum, generator=generator)
        else:
            next_tok = sample_from_probs(target_probs[rejected_at], generator=generator)
    else:
        next_tok = sample_from_probs(target_probs[cur_k], generator=generator)
    return accepted, next_tok


@dataclass
class DSparkStats:
    tokens_generated: int = 0
    verify_steps: int = 0
    draft_accepted: int = 0
    draft_proposed: int = 0
    draft_sec: float = 0.0
    verify_sec: float = 0.0
    total_sec: float = 0.0

    @property
    def accept_rate(self) -> float:
        return self.draft_accepted / max(1, self.draft_proposed)

    @property
    def tok_per_verify(self) -> float:
        return self.tokens_generated / max(1, self.verify_steps)

    @property
    def tok_per_s(self) -> float:
        return self.tokens_generated / max(1e-9, self.total_sec)


def _quantize_fold_q8g32(mat_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[V, 256]` FP32 matrix to Wave32 coalesced Q8-g32 in low-VRAM 4096-row tiles."""
    V, R = mat_f32.shape
    assert R == DSPARK_RANK
    rgs = (V + 31) // 32
    dev = mat_f32.device
    fold_words = torch.empty((rgs, 8, 8, 32), dtype=torch.uint32, device=dev)
    fold_scales = torch.empty((rgs, 8, 32), dtype=torch.float16, device=dev)
    rg_tile = 128  # 4096 rows/tile -> ~4 MB peak temporary memory (instead of ~410 MB int64!)
    for rg0 in range(0, rgs, rg_tile):
        rg1 = min(rgs, rg0 + rg_tile)
        nr = rg1 - rg0
        r0 = rg0 * 32
        r1 = min(V, rg1 * 32)
        if r1 - r0 < nr * 32:
            sub = torch.zeros((nr * 32, R), dtype=torch.float32, device=dev)
            sub[: r1 - r0].copy_(mat_f32[r0:r1])
        else:
            sub = mat_f32[r0:r1]
        g = sub.view(nr, 32, 8, 32)
        amax = g.abs().amax(dim=-1, keepdim=True)  # [nr, 32, 8, 1]
        sc_f16 = (amax / 127.0).to(torch.float16)
        sc_f32 = sc_f16.float()
        # Safe division when amax is zero or subnormal-zero in FP16
        q = torch.where(sc_f32 > 0.0, torch.round(g / sc_f32.clamp(min=1e-12)).clamp(-127.0, 127.0), 0.0).to(torch.int8)
        # Pack 4 consecutive int8 bytes into 1 uint32 directly via view (zero int64 allocation!)
        packed = q.contiguous().view(torch.int32).view(nr, 32, 8, 8)
        fold_words[rg0:rg1].copy_(packed.permute(0, 2, 3, 1).contiguous().view(torch.uint32))
        fold_scales[rg0:rg1].copy_(sc_f16.squeeze(-1).permute(0, 2, 1).contiguous())
    return fold_words, fold_scales


class DSparkDrafter:
    """Native Wave32 3-layer DSpark/DFlare drafter coupled to NativeBox12Engine.

    ``draft_global_cap`` limits L1 to the most recent committed tokens (default:
    full sequence). This can change proposal acceptance, not target verification.
    """

    def __init__(
        self,
        engine: NativeBox12Engine,
        mtp_path: str | Path,
        *,
        max_seq_len: int = 4096,
        draft_global_cap: int | None = None,
    ) -> None:
        self.eng = engine
        self.lib = engine.lib
        self.device = engine.device
        self.vocab = engine.w.unembed.rows
        self.max_seq_len = int(max_seq_len)
        self.draft_global_cap = _draft_capacity(self.max_seq_len, draft_global_cap)

        # The folded-head build peaks before the draft KV allocations.
        peak_bytes = max(980_000_000, _draft_resident_bytes(self.draft_global_cap))
        enforce_vram_budget(self.device, projected_bytes=peak_bytes, label="DSparkDrafter")

        with safe_open(str(mtp_path), framework="pt", device="cpu") as sf:
            fw = sf.get_tensor("fuse_weight").float()
            self.fuse_alpha = torch.softmax(fw, dim=-1).tolist()  # [4][4]

            def load_bf16(key: str) -> torch.Tensor:
                return sf.get_tensor(key).to(dtype=torch.bfloat16, device=self.device).contiguous()

            def stack_bf16(*keys: str) -> torch.Tensor:
                return torch.cat([sf.get_tensor(k).to(torch.bfloat16) for k in keys], dim=0).to(self.device).contiguous()

            self.mask_embed = load_bf16("mask_embed")
            self.final_norm = load_bf16("norm.weight")
            self.markov_dflare_norm = load_bf16("markov_head.dflare_norm.weight")
            self.markov_rnn_bias = load_bf16("markov_head.rnn_proj.bias")
            self.markov_hidden_out_w = load_bf16("markov_head.hidden_out.weight")  # [2304, 256]
            self.markov_hidden_out_b = load_bf16("markov_head.hidden_out.bias")    # [2304]
            self.markov_w1 = sf.get_tensor("markov_head.markov_w1.weight")[: self.vocab].to(
                dtype=torch.bfloat16, device=self.device
            ).contiguous()

            # Split rnn_proj.weight [768, 5120] -> w_sp [768, 512] + w_hf [768, 4608]
            rp = sf.get_tensor("markov_head.rnn_proj.weight").to(torch.bfloat16)
            self.markov_w_sp = rp[:, : 2 * DSPARK_RANK].to(self.device).contiguous()
            self.markov_w_hf = rp[:, 2 * DSPARK_RANK :].to(self.device).contiguous()

            self.layers = []
            for l in range(3):
                p = f"layers.{l}."
                self.layers.append(
                    {
                        "dflare_norm": load_bf16(p + "dflare_norm.weight"),
                        "input_norm": load_bf16(p + "input_layernorm.weight"),
                        "post_attn_norm": load_bf16(p + "post_attention_layernorm.weight"),
                        "qkv_proj": stack_bf16(p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"),
                        "kv_ctx_proj": stack_bf16(p + "self_attn.k_proj_ctx.weight", p + "self_attn.v_proj_ctx.weight"),
                        "o_proj": load_bf16(p + "self_attn.o_proj.weight"),
                        "q_norm": load_bf16(p + "self_attn.q_norm.weight"),
                        "k_norm": load_bf16(p + "self_attn.k_norm.weight"),
                        "k_norm_ctx": load_bf16(p + "self_attn.k_norm_ctx.weight"),
                        "gu_proj": stack_bf16(p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"),
                        "down_proj": load_bf16(p + "mlp.down_proj.weight"),
                        "is_local": (l in (0, 2)),
                    }
                )

        # Fold exact Box-12 b5c unembed @ hidden_out_w -> [V, 256] -> Q8-g32 (~54 MB VRAM!)
        self.fold_words, self.fold_scales = self._build_folded_head()

        # Allocate once: the native plan and captured graphs retain these addresses and capacities.
        self.kv_k = []
        self.kv_v = []
        self.kv_cap = []
        for l in range(3):
            cap = DSPARK_LOCAL_EXTENT if self.layers[l]["is_local"] else self.draft_global_cap
            self.kv_cap.append(cap)
            self.kv_k.append(torch.zeros((cap, DSPARK_K_DIM), dtype=torch.bfloat16, device=self.device))
            self.kv_v.append(torch.zeros((cap, DSPARK_K_DIM), dtype=torch.bfloat16, device=self.device))

        # Fixed scratch buffers (~14 MB total, 100% Graph-capturable!)
        dev = self.device
        self.anchor_emb = torch.empty((DSPARK_D,), dtype=torch.bfloat16, device=dev)
        self.x_buf = torch.empty((DSPARK_BLOCK, DSPARK_D), dtype=torch.float32, device=dev)
        self.res_buf = torch.empty((DSPARK_BLOCK, DSPARK_D), dtype=torch.float32, device=dev)
        self.h_buf = torch.empty((DSPARK_BLOCK, DSPARK_D), dtype=torch.float32, device=dev)
        self.qkv_buf = torch.empty((DSPARK_BLOCK, DSPARK_Q_DIM + 2 * DSPARK_K_DIM), dtype=torch.float32, device=dev)
        self.attn_buf = torch.empty((DSPARK_BLOCK, DSPARK_Q_DIM), dtype=torch.float32, device=dev)
        self.gu_buf = torch.empty((DSPARK_BLOCK, 2 * DSPARK_INTER), dtype=torch.float32, device=dev)
        self.act_buf = torch.empty((DSPARK_BLOCK, DSPARK_INTER), dtype=torch.float32, device=dev)
        self.ctx_h_buf = torch.empty((DSPARK_BLOCK, DSPARK_D), dtype=torch.float32, device=dev)
        self.ctx_kv_buf = torch.empty((DSPARK_BLOCK, 2 * DSPARK_K_DIM), dtype=torch.float32, device=dev)
        self.f_rnn_buf = torch.empty((DSPARK_D,), dtype=torch.float32, device=dev)
        self.ctx_proj_buf = torch.empty((DSPARK_K_MAX, 3 * DSPARK_RANK), dtype=torch.float32, device=dev)
        self.rnn_state = torch.zeros((DSPARK_RANK,), dtype=torch.float32, device=dev)
        self.rnn_latent = torch.empty((DSPARK_RANK,), dtype=torch.float32, device=dev)
        self.h_base_bf16 = torch.empty((DSPARK_K_MAX, DSPARK_D), dtype=torch.bfloat16, device=dev)
        self.base_logits = torch.empty((DSPARK_K_MAX, self.vocab), dtype=torch.float32, device=dev)
        n_arg_blocks = (self.vocab + 127) // 128
        self.arg_vals = torch.empty((n_arg_blocks,), dtype=torch.float32, device=dev)
        self.arg_ids = torch.empty((n_arg_blocks,), dtype=torch.int32, device=dev)
        self.pos_dev = torch.zeros((1,), dtype=torch.int32, device=dev)
        self.prev_tok_dev = torch.zeros((1,), dtype=torch.int32, device=dev)
        self.draft_out_dev = torch.zeros((DSPARK_K_MAX,), dtype=torch.int32, device=dev)
        self.last_taps_dev = torch.empty((1, 4, DSPARK_D), dtype=torch.float32, device=dev)
        self.verify_preds_dev = torch.empty((DSPARK_BLOCK,), dtype=torch.int64, device=dev)
        # NVIDIA-only CUDA Graphs (NEVER enabled on ROCm gfx1200!)
        self._draft_graphs: dict[tuple[int, str], torch.cuda.CUDAGraph] = {}
        self._draft_prep_graphs: dict[tuple[int, str], torch.cuda.CUDAGraph] = {}
        self._verify_graphs: dict[tuple, torch.cuda.CUDAGraph] = {}
        self._verify_graph_finalizers: dict[int, weakref.finalize] = {}
        self._last_gen_dspark_synced: bool = False
        # Reusable verify-step buffers (ZERO per-step allocation!)
        self.verify_taps = torch.empty((DSPARK_BLOCK, 4, DSPARK_D), dtype=torch.float32, device=dev)
        self.capture_dict: dict[tuple[int, str], torch.Tensor] = {}
        for v_idx in range(48):
            self.capture_dict[(v_idx, "keys")] = torch.empty((DSPARK_BLOCK + 3, 1024), dtype=torch.float32, device=dev)
            self.capture_dict[(v_idx, "values")] = torch.empty((DSPARK_BLOCK + 3, 1024), dtype=torch.float32, device=dev)
            self.capture_dict[(v_idx, "attention_output")] = torch.empty((DSPARK_BLOCK + 3, DSPARK_D), dtype=torch.float32, device=dev)
            self.capture_dict[(v_idx, "expert_output")] = torch.empty((DSPARK_BLOCK + 3, DSPARK_D), dtype=torch.float32, device=dev)
        # Cached 192-entry device pointer table for single-launch 48x4 conv rollback
        self._draft_plan = native_plan.draft_plan(self)
        self._rb_plan = None
        self._rb_dst_ptrs: torch.Tensor | None = None
        self._rb_src_ptrs: torch.Tensor | None = None
        self._rb_widths: torch.Tensor | None = None
        self._restored_cache_ref: weakref.ReferenceType | None = None
        self._restored_length: int = 0

    def _ensure_rollback_table(self, cache: Box12KVCache) -> None:
        plan = native_plan.cache_plan(cache, self.capture_dict, DSPARK_BLOCK)
        if plan is self._rb_plan:
            return
        # Captured kernels also embed these addresses. Rebuild on replacement,
        # including when a cache id is reused after its previous owner died.
        for key in [key for key in self._verify_graphs if key[0][0] == id(cache)]:
            del self._verify_graphs[key]
        dsts: list[int] = []
        srcs: list[int] = []
        wds: list[int] = []
        for v_idx in range(48):
            vconv = cache.visits[v_idx].conv
            for hname, ch in (("keys", 1024), ("values", 1024), ("attention_output", DSPARK_D), ("expert_output", DSPARK_D)):
                dsts.append(int(vconv[hname].data_ptr()))
                srcs.append(int(self.capture_dict[(v_idx, hname)].data_ptr()))
                wds.append(ch)
        self._rb_dst_ptrs = torch.tensor(dsts, dtype=torch.uint64, device=self.device)
        self._rb_src_ptrs = torch.tensor(srcs, dtype=torch.uint64, device=self.device)
        self._rb_widths = torch.tensor(wds, dtype=torch.int32, device=self.device)
        self._rb_plan = plan

    @torch.no_grad()
    def _build_folded_head(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `fold_w = b5c_unembed @ hidden_out_w` [V, 256] using our native b5c unembed kernel."""
        x_cols = self.markov_hidden_out_w.T.contiguous()  # [256, 2304] bf16
        out_t = torch.empty((DSPARK_RANK, self.vocab), dtype=torch.float32, device=self.device)
        unembed = self.eng.w.unembed
        sp = self.eng._stream()
        # Run in B=16 chunks using native b5c_linear_launch (SK=1, softcap=0.0)
        for s0 in range(0, DSPARK_RANK, 16):
            B = min(16, DSPARK_RANK - s0)
            rc = self.lib.box12_b5c_linear_launch(
                unembed.words_ptr,
                unembed.scales_ptr,
                int(x_cols[s0 : s0 + B].data_ptr()),
                int(self.eng.ws.part_b5c.data_ptr()),
                0,
                int(out_t[s0 : s0 + B].data_ptr()),
                B,
                self.vocab,
                DSPARK_D,
                1,
                0.0,
                sp,
            )
            assert rc == 0, f"fold b5c failed rc={rc}"
        # Quantize directly from transposed view in 4096-row tiles (avoids full [V, 256] contiguous copy!)
        fold_words, fold_scales = _quantize_fold_q8g32(out_t.T)
        del out_t
        return fold_words, fold_scales

    def mark_restored_prefix(self, cache: Box12KVCache, length: int) -> None:
        """Record that DSpark KV/taps were restored in lockstep with `cache` at `length`."""
        self._restored_cache_ref = weakref.ref(cache)
        self._restored_length = int(length)

    def clear_restored_prefix(self) -> None:
        self._restored_cache_ref = None
        self._restored_length = 0

    def has_restored_prefix(self, cache: Box12KVCache | None) -> bool:
        ref = getattr(self, "_restored_cache_ref", None)
        length = getattr(self, "_restored_length", 0)
        return (
            cache is not None
            and ref is not None
            and ref() is cache
            and length == cache.length
            and cache.length > 0
        )

    @torch.no_grad()
    def prefill_prefix(self, prompt_ids: list[int], cache: Box12KVCache) -> torch.Tensor:
        """Prefill both target `cache` and DSpark context KV/taps for radix prefix insertion."""
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")
        if cache.length:
            raise ValueError("prefill_prefix requires an empty cache")
        self.reset()
        logits, _ = _prefill_with_taps(self.eng, self, prompt_ids, cache, start_pos=0)
        return logits

    def reset(self) -> None:
        for l in range(3):
            self.kv_k[l].zero_()
            self.kv_v[l].zero_()
        self.rnn_state.zero_()
        self.clear_restored_prefix()

    @torch.no_grad()
    def ingest_taps(self, taps_f32: torch.Tensor, start_pos: int) -> None:
        """Ingest `[N, 4, 2304]` FP32 committed target taps into all 3 DSpark context KV caches."""
        self.clear_restored_prefix()
        N = int(taps_f32.shape[0])
        sp = self.eng._stream()
        for off in range(0, N, DSPARK_BLOCK):
            P = min(DSPARK_BLOCK, N - off)
            sub = taps_f32[off : off + P].contiguous()
            self.pos_dev.fill_(start_pos + off)
            for l in range(3):
                lw = self.layers[l]
                a0, a1, a2, a3 = self.fuse_alpha[l]
                rc = self.lib.box12_dspark_mix_rmsnorm_launch(
                    int(sub.data_ptr()), a0, a1, a2, a3,
                    int(lw["dflare_norm"].data_ptr()), int(self.ctx_h_buf.data_ptr()), P, sp,
                )
                if rc:
                    raise RuntimeError(f"DSpark mix_rmsnorm launch failed layer={l} rc={rc}")
                rc = self.lib.box12_dspark_bf16_gemm_launch(
                    int(lw["kv_ctx_proj"].data_ptr()), int(self.ctx_h_buf.data_ptr()),
                    int(self.ctx_kv_buf.data_ptr()), P, 2 * DSPARK_K_DIM, DSPARK_D, sp,
                )
                if rc:
                    raise RuntimeError(f"DSpark kv_ctx_proj launch failed layer={l} rc={rc}")
                rc = self.lib.box12_dspark_ctx_kv_write_launch(
                    int(self.ctx_kv_buf.data_ptr()), int(lw["k_norm_ctx"].data_ptr()),
                    int(self.pos_dev.data_ptr()), int(self.kv_k[l].data_ptr()), int(self.kv_v[l].data_ptr()),
                    P, self.kv_cap[l], 1 if lw["is_local"] else 0, sp,
                )
                if rc:
                    raise RuntimeError(f"DSpark ctx_kv_write launch failed layer={l} rc={rc}")

    @torch.no_grad()
    def _draft_k_body(self, K: int) -> None:
        rc = self.lib.box12_dspark_draft_k_launch(self._draft_plan, K, self.eng._stream())
        if rc:
            raise RuntimeError(f"DSpark draft launch failed rc={rc}")

    @torch.no_grad()
    def _draft_prep_body(self, K: int) -> None:
        rc = self.lib.box12_dspark_draft_prep_launch(self._draft_plan, K, self.eng._stream())
        if rc:
            raise RuntimeError(f"DSpark draft prep launch failed rc={rc}")

    @torch.no_grad()
    def draft_k_sample(
        self,
        anchor_tok: int,
        anchor_pos: int,
        last_taps_f32: torch.Tensor,
        *,
        K: int = 5,
        temperature: float = 1.0,
        top_p: float = 1.0,
        generator: torch.Generator | None = None,
        use_graph: bool = False,
    ) -> tuple[list[int], torch.Tensor]:
        """Draft K tokens from DSpark's normalized sampling distribution `(q_0..q_{K-1})`.

        Overwrites `self.base_logits[:K]` in-place with draft probabilities (zero extra VRAM)
        and CUDA-graphs the 3-layer DFlare + base-unembed prep on NVIDIA.
        """
        if type(K) is not int or not 1 <= K <= DSPARK_K_MAX:
            raise ValueError(f"K must be in 1..{DSPARK_K_MAX}, got {K}")
        _check_verify_batch(self.eng, K)
        if self.eng.w.embed_on_gpu:
            self.anchor_emb.copy_(self.eng.w.embed_weight[anchor_tok])
        else:
            self.anchor_emb.copy_(self.eng.w.embed_weight[anchor_tok], non_blocking=True)
        self.pos_dev.fill_(anchor_pos)
        self.prev_tok_dev.fill_(anchor_tok)
        self.last_taps_dev.copy_(last_taps_f32)

        if use_graph and self.eng.can_graph:
            prep_graphs = getattr(self, "_draft_prep_graphs", None)
            if prep_graphs is None:
                prep_graphs = {}
                self._draft_prep_graphs = prep_graphs
            prep_key = (K, os.environ.get("SGLANG_TRELLIS_DISABLE_MEGAKERNEL", ""))
            g = prep_graphs.get(prep_key)
            if g is None:
                s = torch.cuda.Stream(self.device)
                s.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(s):
                    for _ in range(2):
                        self._draft_prep_body(K)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=s, capture_error_mode="thread_local"):
                        self._draft_prep_body(K)
                torch.cuda.current_stream(self.device).wait_stream(s)
                prep_graphs[prep_key] = g
                self.prev_tok_dev.fill_(anchor_tok)
            g.replay()
        else:
            self._draft_prep_body(K)

        logit_cap = float(getattr(self.eng.cfg, "final_logit_cap", 0.0) or 0.0)
        sp = self.eng._stream()
        draft_toks: list[int] = []
        for s_idx in range(K):
            rc = self.lib.box12_dspark_markov_step_logits_launch(self._draft_plan, s_idx, logit_cap, sp)
            if rc:
                raise RuntimeError(f"DSpark markov logits launch failed step={s_idx} rc={rc}")
            q_s = sampling_probs_from_logits(self.base_logits[s_idx], temperature, top_p)
            self.base_logits[s_idx].copy_(q_s)
            tok_t = torch.multinomial(q_s, 1, generator=generator)
            self.prev_tok_dev.copy_(tok_t.to(torch.int32))
            draft_toks.append(int(tok_t.item()))
        return draft_toks, self.base_logits[:K]

    @torch.no_grad()
    def draft_k(self, anchor_tok: int, anchor_pos: int, last_taps_f32: torch.Tensor, K: int = 5, *, use_graph: bool = False) -> list[int]:
        """Draft K in 1..7 tokens on GPU with zero intermediate host syncs (CUDA Graph captured on NVIDIA!)."""
        if type(K) is not int or not 1 <= K <= DSPARK_K_MAX:
            raise ValueError(f"K must be in 1..{DSPARK_K_MAX}, got {K}")
        # The draft plan borrows the target's part_b5c workspace, even when
        # draft_k is called outside the generate_greedy verifier.
        _check_verify_batch(self.eng, K)
        if self.eng.w.embed_on_gpu:
            self.anchor_emb.copy_(self.eng.w.embed_weight[anchor_tok])
        else:
            self.anchor_emb.copy_(self.eng.w.embed_weight[anchor_tok], non_blocking=True)
        self.pos_dev.fill_(anchor_pos)
        self.prev_tok_dev.fill_(anchor_tok)
        self.last_taps_dev.copy_(last_taps_f32)

        if use_graph and self.eng.can_graph:
            draft_key = (K, os.environ.get("SGLANG_TRELLIS_DISABLE_MEGAKERNEL", ""))
            g = self._draft_graphs.get(draft_key)
            if g is None:
                s = torch.cuda.Stream(self.device)
                s.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(s):
                    for _ in range(2):
                        self._draft_k_body(K)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=s, capture_error_mode="thread_local"):
                        self._draft_k_body(K)
                torch.cuda.current_stream(self.device).wait_stream(s)
                self._draft_graphs[draft_key] = g
                # Warmups advance the recurrent token; replay must start at the anchor.
                self.prev_tok_dev.fill_(anchor_tok)
            g.replay()
        else:
            self._draft_k_body(K)

        return self.draft_out_dev[:K].tolist()

    @torch.no_grad()
    def _verify_step(
        self, cache: Box12KVCache, B: int, anchor_pos: int, *, use_graph: bool = False,
        prepared_plan: native_plan.Box12CachePlan | None = None,
    ) -> list[int]:
        """Verify B tokens (with NVIDIA-only CUDA Graph capture when use_graph=True)."""
        if anchor_pos != cache.length:
            raise ValueError("Verification anchor must match cache.length")
        _prepare_speculative_write(self.eng, cache, B)
        ws = self.eng.ws
        pool = getattr(cache, "_page_pool", None)
        pool_gen = getattr(pool, "pool_generation", 0) if pool is not None else 0
        if native_plan.is_plan_stale(cache, prepared_plan, batch=B):
            self._ensure_rollback_table(cache)
            prepared_plan = self._rb_plan
        if not (use_graph and self.eng.can_graph):
            self.eng._run_48_visits_core(
                B, cache, ws, passes=3, return_all_logits=True,
                dspark_taps=self.verify_taps, prepared_plan=prepared_plan,
            )
            cache.active_passes = 3
            torch.argmax(ws.logits[:B], dim=-1, out=self.verify_preds_dev[:B])
            return self.verify_preds_dev[:B].tolist()

        key = (
            self.eng._graph_key(cache, B),
            int(self.verify_taps.data_ptr()) if self.verify_taps is not None else 0,
            id(prepared_plan) if prepared_plan is not None else 0,
        )
        g = self._verify_graphs.get(key)
        if g is None:
            saved_conv = cache.snapshot_visits(range(48))
            s = torch.cuda.Stream(self.device)
            current = torch.cuda.current_stream(self.device)
            s.wait_stream(current)
            try:
                with torch.cuda.stream(s):
                    for _ in range(2):
                        self.eng._run_48_visits_core(
                            B, cache, ws, passes=3, return_all_logits=True,
                            dspark_taps=self.verify_taps, prepared_plan=prepared_plan,
                        )
                        torch.argmax(ws.logits[:B], dim=-1, out=self.verify_preds_dev[:B])
                    cache.restore_visits(range(48), saved_conv)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=s, capture_error_mode="thread_local"):
                        self.eng._run_48_visits_core(
                            B, cache, ws, passes=3, return_all_logits=True,
                            dspark_taps=self.verify_taps, prepared_plan=prepared_plan,
                        )
                        torch.argmax(ws.logits[:B], dim=-1, out=self.verify_preds_dev[:B])
            finally:
                current.wait_stream(s)
                cache.restore_visits(range(48), saved_conv)
                cache.length = anchor_pos
            cid = id(cache)
            for old_k in [k for k in self._verify_graphs if k[0][0] == cid and k[0][-1] != pool_gen]:
                self._verify_graphs.pop(old_k, None)
            self._verify_graphs[key] = g
            if cid not in self._verify_graph_finalizers:
                def _evict_vgraphs(gd=self._verify_graphs, fins=self._verify_graph_finalizers, tcid=cid) -> None:
                    for k in [k for k in gd if k[0][0] == tcid]:
                        gd.pop(k, None)
                    fins.pop(tcid, None)
                self._verify_graph_finalizers[cid] = weakref.finalize(cache, _evict_vgraphs)
        g.replay()
        cache.active_passes = 3
        return self.verify_preds_dev[:B].tolist()

    @torch.no_grad()
    def _verify_step_logits(
        self, cache: Box12KVCache, B: int, anchor_pos: int, *, use_graph: bool = False,
        prepared_plan: native_plan.Box12CachePlan | None = None,
    ) -> torch.Tensor:
        """Verify B tokens and return FP32 target logits `[B, vocab]` (reuses `_verify_graphs`)."""
        self._verify_step(cache, B, anchor_pos, use_graph=use_graph, prepared_plan=prepared_plan)
        return self.eng.ws.logits[:B]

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
        K: int = 5,
        kv_mode: str = "tq",
        use_graph: bool | None = None,
        cache: Box12KVCache | None = None,
        eos_token_id: int | None = None,
        on_token: Callable[[int], None] | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> tuple[list[int], Box12KVCache, DSparkStats]:
        """Exact lossless sampled generation (Leviathan/Chen rejection sampling) with DSpark.

        Distribution & seed contract:
        - Output distribution is mathematically identical to bare target sampling at
          `(temperature, top_p)` in both speculative and target-only fallback modes.
        - Fixed `seed` / `generator` is deterministic across runs in the same execution mode
          (cold or DSpark-restored speculative runs, or repeated target-only radix hits).
          A target-only radix hit has no DSpark KV state and falls back to bare autoregressive
          sampling, which consumes fewer RNG draws per token than speculative rejection sampling;
          it preserves exact target distribution parity rather than token-for-token replay of a
          speculative seed trace.
        """
        self._last_gen_dspark_synced = False
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")
        if not math.isfinite(temperature) or temperature < 0.0:
            raise ValueError(f"temperature must be finite and >= 0, got {temperature}")
        if not math.isfinite(top_p) or not 0.0 < top_p <= 1.0:
            raise ValueError(f"top_p must be finite and in (0, 1], got {top_p}")
        if temperature == 0.0:
            return self.generate_greedy(
                prompt_ids, max_new_tokens=max_new_tokens, K=K, kv_mode=kv_mode,
                use_graph=use_graph, cache=cache,
                eos_token_id=eos_token_id, on_token=on_token, cancelled=cancelled,
            )
        if type(K) is not int or not 1 <= K <= DSPARK_K_MAX:
            raise ValueError(f"K must be in 1..{DSPARK_K_MAX}, got {K}")
        _check_verify_batch(self.eng, K + 1)

        eos = self.eng.cfg.end_of_sequence_token if eos_token_id is None else int(eos_token_id)
        restored = (
            cache is not None
            and cache.length > 0
            and self.has_restored_prefix(cache)
            and cache.length < len(prompt_ids)
        )
        rng = generator
        if rng is None and seed is not None:
            rng = torch.Generator(device=self.device).manual_seed(int(seed))

        if cache is not None and cache.length and not restored:
            # Target-only radix snapshot has no DSpark history: fall back cleanly to exact bare
            # target sampling so we never zero-fill or corrupt DSpark state.
            self._last_gen_dspark_synced = False
            if max_new_tokens <= 0 or (cancelled is not None and cancelled()):
                return [], cache, DSparkStats()
            t_start = time.perf_counter()
            lg = self.eng.forward_tokens(
                torch.tensor(prompt_ids[cache.length:], dtype=torch.long), cache,
            )
            if cancelled is not None and cancelled():
                return [], cache, DSparkStats()
            tok = sample_from_probs(sampling_probs_from_logits(lg[0], temperature, top_p), rng)
            out = [tok]
            if on_token is not None:
                on_token(tok)
            stats = DSparkStats()
            while len(out) < max_new_tokens and out[-1] != eos:
                if cancelled is not None and cancelled():
                    break
                lg = self.eng.decode_batch_step(
                    torch.tensor([out[-1]], device=cache.device), cache,
                )
                tok = sample_from_probs(sampling_probs_from_logits(lg[0], temperature, top_p), rng)
                out.append(tok)
                stats.tokens_generated += 1
                stats.verify_steps += 1
                if on_token is not None:
                    on_token(tok)
            _sync_if_cuda(self.device)
            stats.total_sec = time.perf_counter() - t_start
            return out, cache, stats

        if use_graph is None:
            use_graph = bool(getattr(self.eng, "can_graph", False))
        elif use_graph and not getattr(self.eng, "can_graph", False):
            use_graph = False
        # Final verification blocks shrink via `cur_k = min(K, rem - 1)` so KV/DSpark writes never
        # exceed `len(prompt_ids) + max(0, max_new_tokens - 1)` (aligned with serve_openai.py:596).
        needed_seq = len(prompt_ids) + max(0, max_new_tokens - 1)
        if needed_seq > self.max_seq_len:
            raise ValueError(f"Requested sequence length {needed_seq} exceeds DSpark sequence limit {self.max_seq_len}")
        if cache is None:
            enforce_vram_budget(self.device, projected_bytes=250_000_000, label=f"Box12KVCache({kv_mode})")
            cache = Box12KVCache(self.eng.cfg, max_seq_len=max(self.max_seq_len, needed_seq + 32), kv_mode=kv_mode, device=self.device)
        if max_new_tokens <= 0 or (cancelled is not None and cancelled()):
            self._last_gen_dspark_synced = False
            return [], cache, DSparkStats()

        if restored:
            start_pos = cache.length
            self.clear_restored_prefix()
            lg, last_taps = _prefill_with_taps(self.eng, self, prompt_ids, cache, start_pos=start_pos)
        else:
            self.reset()
            lg, last_taps = _prefill_with_taps(self.eng, self, prompt_ids, cache, start_pos=0)

        if cancelled is not None and cancelled():
            self._last_gen_dspark_synced = False
            return [], cache, DSparkStats()

        dspark_synced = True
        anchor_tok = sample_from_probs(sampling_probs_from_logits(lg[0], temperature, top_p), rng)
        out = [anchor_tok]
        if on_token is not None:
            on_token(anchor_tok)
        stats = DSparkStats()
        if max_new_tokens <= 1 or anchor_tok == eos:
            self._last_gen_dspark_synced = dspark_synced
            return out, cache, stats

        self._ensure_rollback_table(cache)
        _sync_if_cuda(self.device)
        t_start = time.perf_counter()
        ws = getattr(self.eng, "ws", None)
        has_native_weights = ws is not None and hasattr(self.eng, "w") and getattr(self.eng, "w", None) is not None

        while len(out) < max_new_tokens and anchor_tok != eos:
            if cancelled is not None and cancelled():
                dspark_synced = False
                break
            rem = max_new_tokens - len(out)
            cur_k = min(K, rem - 1) if rem > 1 else 0
            anchor_pos = cache.length
            if cur_k == 0:
                _prepare_speculative_write(self.eng, cache, 1)
                self._ensure_rollback_table(cache)
                if has_native_weights:
                    sub_t = torch.tensor([anchor_tok], dtype=torch.long)
                    if self.eng.w.embed_on_gpu:
                        ws.embed_in[:1].copy_(self.eng.w.embed_weight[sub_t.to(self.device)])
                    else:
                        ws.embed_in[:1].copy_(self.eng.w.embed_weight[sub_t], non_blocking=True)
                    self.eng._positions(ws, anchor_pos, 1)
                lg_last = self._verify_step_logits(
                    cache, 1, anchor_pos, use_graph=False, prepared_plan=getattr(self, "_rb_plan", None),
                )
                cache.length = anchor_pos + 1
                nxt = sample_from_probs(sampling_probs_from_logits(lg_last[0], temperature, top_p), rng)
                out.append(nxt)
                stats.tokens_generated += 1
                stats.verify_steps += 1
                if on_token is not None:
                    on_token(nxt)
                if getattr(self, "verify_taps", None) is not None:
                    self.ingest_taps(self.verify_taps[:1], anchor_pos)
                    last_taps = self.verify_taps[:1].clone()
                    if hasattr(self, "last_taps_dev") and isinstance(self.last_taps_dev, torch.Tensor):
                        self.last_taps_dev.copy_(last_taps)
                else:
                    dspark_synced = False
                break

            B = cur_k + 1
            _prepare_speculative_write(self.eng, cache, B)
            self._ensure_rollback_table(cache)
            step_graph = use_graph and (cur_k == K)
            td0 = time.perf_counter()
            draft_toks, draft_probs = self.draft_k_sample(
                anchor_tok, anchor_pos, last_taps,
                K=cur_k, temperature=temperature, top_p=top_p,
                generator=rng, use_graph=step_graph,
            )
            td1 = time.perf_counter()
            stats.draft_sec += td1 - td0

            verify_ids = [anchor_tok] + draft_toks
            tv0 = time.perf_counter()
            if has_native_weights:
                sub_t = torch.tensor(verify_ids, dtype=torch.long)
                if self.eng.w.embed_on_gpu:
                    ws.embed_in[:B].copy_(self.eng.w.embed_weight[sub_t.to(self.device)])
                else:
                    ws.embed_in[:B].copy_(self.eng.w.embed_weight[sub_t], non_blocking=True)
                self.eng._positions(ws, anchor_pos, B)
            verify_logits = self._verify_step_logits(
                cache, B, anchor_pos, use_graph=step_graph, prepared_plan=getattr(self, "_rb_plan", None),
            )
            tv1 = time.perf_counter()
            stats.verify_sec += tv1 - tv0

            target_probs = sampling_probs_from_logits(verify_logits[:B], temperature, top_p)
            accepted_drafts, next_tok = speculative_reject_sample(
                target_probs, draft_toks, draft_probs[:cur_k], generator=rng,
            )
            a = len(accepted_drafts)
            accepted_seq = accepted_drafts + [next_tok]

            hit_eos = False
            was_cancelled = False
            emitted = 0
            for tok_id in accepted_seq:
                if len(out) >= max_new_tokens:
                    break
                if cancelled is not None and cancelled():
                    was_cancelled = True
                    dspark_synced = False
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
            accepted_drafts_emitted = min(a, emitted)
            stats.verify_steps += 1
            stats.draft_proposed += cur_k
            stats.draft_accepted += accepted_drafts_emitted

            cache.length = anchor_pos + committed
            if committed < B:
                rc = self.lib.box12_dspark_conv_rollback_launch(
                    int(self._rb_dst_ptrs.data_ptr()),
                    int(self._rb_src_ptrs.data_ptr()),
                    int(self._rb_widths.data_ptr()),
                    192, committed, self.eng._stream(),
                )
                if rc:
                    raise RuntimeError(f"Conv rollback failed rc={rc}")

            # Always ingest committed taps before exiting so DSpark KV + last_taps_dev stay
            # synchronized with `cache.length` for radix persistence.
            if committed > 0:
                if getattr(self, "verify_taps", None) is not None:
                    self.ingest_taps(self.verify_taps[:committed], anchor_pos)
                    last_taps = self.verify_taps[committed - 1 : committed].clone()
                    if hasattr(self, "last_taps_dev") and isinstance(self.last_taps_dev, torch.Tensor):
                        self.last_taps_dev.copy_(last_taps)
                else:
                    dspark_synced = False

            if hit_eos or was_cancelled or len(out) >= max_new_tokens:
                break
            anchor_tok = next_tok

        _sync_if_cuda(self.device)
        self._last_gen_dspark_synced = dspark_synced
        stats.total_sec = time.perf_counter() - t_start
        return out, cache, stats

    @torch.no_grad()
    def generate_greedy(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 128,
        K: int = 5,
        kv_mode: str = "tq",
        use_graph: bool | None = None,
        cache: Box12KVCache | None = None,
        eos_token_id: int | None = None,
        on_token: Any = None,
        cancelled: Any = None,
    ) -> tuple[list[int], Box12KVCache, DSparkStats]:
        """Exact lossless greedy generation accelerated by 3-layer DSpark speculative drafting."""
        self._last_gen_dspark_synced = False
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")
        if type(K) is not int or not 1 <= K <= DSPARK_K_MAX:
            raise ValueError(f"K must be in 1..{DSPARK_K_MAX}, got {K}")
        _check_verify_batch(self.eng, K + 1)
        eos = self.eng.cfg.end_of_sequence_token if eos_token_id is None else int(eos_token_id)
        restored = (
            cache is not None
            and cache.length > 0
            and self.has_restored_prefix(cache)
            and cache.length < len(prompt_ids)
        )
        if cache is not None and cache.length and not restored:
            # A target-only radix snapshot owns only target state. Never zero-fill the
            # missing DSpark history or apply its length limit to a Loop hit.
            from .loop_draft import NativeLoopDrafter

            if not hasattr(self, "_loop_fallback"):
                self._loop_fallback = NativeLoopDrafter(self.eng)
            out, cache, stats = self._loop_fallback.generate_greedy(
                prompt_ids, max_new_tokens=max_new_tokens, K=K, kv_mode=kv_mode,
                use_graph=use_graph, cache=cache,
                eos_token_id=eos, on_token=on_token, cancelled=cancelled,
            )
            return out, cache, DSparkStats(**{f.name: getattr(stats, f.name) for f in fields(DSparkStats)})
        if use_graph is None:
            use_graph = bool(getattr(self.eng, "can_graph", False))
        elif use_graph and not getattr(self.eng, "can_graph", False):
            use_graph = False
        # Final verification blocks shrink via `cur_k = min(K, rem - 1)` so KV/DSpark writes never
        # exceed `len(prompt_ids) + max(0, max_new_tokens - 1)` (aligned with generate_sampled).
        needed_seq = len(prompt_ids) + max(0, max_new_tokens - 1)
        if needed_seq > self.max_seq_len:
            raise ValueError(f"Requested sequence length {needed_seq} exceeds DSpark sequence limit {self.max_seq_len}")
        if cache is None:
            enforce_vram_budget(self.device, projected_bytes=250_000_000, label=f"Box12KVCache({kv_mode})")
            cache = Box12KVCache(self.eng.cfg, max_seq_len=max(self.max_seq_len, needed_seq + 32), kv_mode=kv_mode, device=self.device)
        if max_new_tokens <= 0 or (cancelled is not None and cancelled()):
            return [], cache, DSparkStats()
        if restored:
            start_pos = cache.length
            self.clear_restored_prefix()
            lg, last_taps = _prefill_with_taps(self.eng, self, prompt_ids, cache, start_pos=start_pos)
        else:
            self.reset()
            lg, last_taps = _prefill_with_taps(self.eng, self, prompt_ids, cache, start_pos=0)
        if cancelled is not None and cancelled():
            return [], cache, DSparkStats()
        anchor_tok = int(torch.argmax(lg[0]).item())
        out = [anchor_tok]
        if on_token is not None:
            on_token(anchor_tok)
        stats = DSparkStats()
        if max_new_tokens <= 1 or anchor_tok == eos:
            return out, cache, stats

        self._ensure_rollback_table(cache)
        _sync_if_cuda(self.device)
        t_start = time.perf_counter()
        ws = getattr(self.eng, "ws", None)
        has_native_weights = ws is not None and hasattr(self.eng, "w") and getattr(self.eng, "w", None) is not None

        while len(out) < max_new_tokens and anchor_tok != eos:
            if cancelled is not None and cancelled():
                break
            rem = max_new_tokens - len(out)
            cur_k = min(K, rem - 1) if rem > 1 else 0
            if cur_k == 0:
                # No later draft consumes taps for the final token.
                _prepare_speculative_write(self.eng, cache, 1)
                if has_native_weights and hasattr(self.eng, "_decode_step_eager"):
                    nxt = self.eng._decode_step_eager(anchor_tok, cache, passes=3)
                else:
                    lg1 = self.eng.forward_tokens(
                        torch.tensor([anchor_tok], dtype=torch.long), cache, return_all_logits=False,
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
            _prepare_speculative_write(self.eng, cache, B)
            self._ensure_rollback_table(cache)
            # Only use CUDA Graph for the steady-state full-K steps (tail steps with cur_k < K run eager)
            step_graph = use_graph and (cur_k == K)
            td0 = time.perf_counter()
            draft_toks = self.draft_k(anchor_tok, anchor_pos, last_taps, K=cur_k, use_graph=step_graph)
            td1 = time.perf_counter()
            stats.draft_sec += (td1 - td0)

            # Verify B = cur_k + 1 tokens `[anchor_tok, d_0, ..., d_{cur_k-1}]` in ONE native pass!
            verify_ids = [anchor_tok] + draft_toks
            tv0 = time.perf_counter()
            if has_native_weights:
                sub_t = torch.tensor(verify_ids, dtype=torch.long)
                if self.eng.w.embed_on_gpu:
                    ws.embed_in[:B].copy_(self.eng.w.embed_weight[sub_t.to(self.device)])
                else:
                    ws.embed_in[:B].copy_(self.eng.w.embed_weight[sub_t], non_blocking=True)
                self.eng._positions(ws, anchor_pos, B)
                preds = self._verify_step(cache, B, anchor_pos, use_graph=step_graph, prepared_plan=self._rb_plan)
            else:
                verify_logits = self._verify_step_logits(
                    cache, B, anchor_pos, use_graph=step_graph, prepared_plan=getattr(self, "_rb_plan", None),
                )
                preds = torch.argmax(verify_logits[:B], dim=-1).tolist()
            tv1 = time.perf_counter()
            stats.verify_sec += (tv1 - tv0)

            # Find longest exact greedy match prefix `a` in 0..cur_k
            a = 0
            while a < cur_k and preds[a] == draft_toks[a]:
                a += 1

            # Emit accepted draft tokens + bonus/corrected token `preds[a]` (stop on EOS / cancel / max_new_tokens)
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

            # Committed KV/conv count matches actual emitted tokens (never commits past EOS or cancel!)
            committed = emitted
            accepted_drafts_emitted = min(a, emitted)
            stats.verify_steps += 1
            stats.draft_proposed += cur_k
            stats.draft_accepted += accepted_drafts_emitted

            # Exact rollback of KV length + single-kernel 48x4 3-tap conv histories!
            cache.length = anchor_pos + committed
            if committed < B:
                rc = self.lib.box12_dspark_conv_rollback_launch(
                    int(self._rb_dst_ptrs.data_ptr()),
                    int(self._rb_src_ptrs.data_ptr()),
                    int(self._rb_widths.data_ptr()),
                    192, committed, self.eng._stream(),
                )
                if rc:
                    raise RuntimeError(f"Conv rollback failed rc={rc}")

            if hit_eos or was_cancelled or len(out) >= max_new_tokens:
                break

            # Only now write the committed prefix. Writing all B rows before rollback
            # could evict still-live history when a draft is rejected at a wrap.
            if committed > 0 and getattr(self, "verify_taps", None) is not None:
                self.ingest_taps(self.verify_taps[:committed], anchor_pos)
                last_taps = self.verify_taps[committed - 1 : committed].clone()
            anchor_tok = preds[a]

        _sync_if_cuda(self.device)
        stats.total_sec = time.perf_counter() - t_start
        return out, cache, stats

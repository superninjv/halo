# SPDX-License-Identifier: Apache-2.0
"""Box-12 Trellis Inkling-2-Mini Runtime with Pluggable `DecodeStepBackend` & Loop Drafting."""

from __future__ import annotations

import math
from dataclasses import dataclass
import torch
import torch.nn.functional as F

from .backend import DecodeStepBackend, TritonPortableBackend
from .config import L2_CLIP_NORM_EPSILON, ROUTER_WEIGHT_SUM_EPSILON, Inkling2Config
from .kernels.tq_attention import tq_paged_global_decode_attention
from .kv_cache import Box12KVCache, VisitKVState
from .loader import LayerRuntimeWeights, LoadedBox12Model

PREFILL_CHUNK_TOKENS: int = 64


def _softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.tanh(x / cap) * cap


def _unweighted_rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (weight.float() * (xf * inv)).to(torch.bfloat16)


def _l2_clip(heads: torch.Tensor, threshold: float) -> torch.Tensor:
    hf = heads.float()
    norm = torch.linalg.vector_norm(hf, dim=-1, keepdim=True)
    return (hf * (threshold / (norm + L2_CLIP_NORM_EPSILON)).clamp(max=1.0)).to(torch.bfloat16)


@dataclass
class LoopDraftStats:
    tokens_generated: int = 0
    draft_proposals: int = 0
    draft_accepted: int = 0
    verify_steps: int = 0

    @property
    def acceptance_rate(self) -> float:
        return self.draft_accepted / max(self.draft_proposals, 1)

    @property
    def mean_tokens_per_verify(self) -> float:
        return self.tokens_generated / max(self.verify_steps, 1)


class TritonDecodeBackend:
    """Full 48-visit Inkling-2-Mini Box-12 + `glob8_k4_v3_pk8` engine delegating ops to `DecodeStepBackend`."""

    def __init__(self, weights: LoadedBox12Model, backend: DecodeStepBackend | None = None) -> None:
        self.w = weights
        self.cfg: Inkling2Config = weights.config
        self.device = weights.model_arena.arena.device
        self.backend: DecodeStepBackend = backend or TritonPortableBackend(weights.model_arena)

    def _log_scale(self, positions: torch.Tensor) -> torch.Tensor:
        ratio = ((positions + 1).float() / self.cfg.log_scaling_floor).clamp(min=1.0)
        return 1.0 + self.cfg.log_scaling_alpha * torch.log(ratio)

    def _depth_mix(self, query: torch.Tensor, sources: list[torch.Tensor]) -> torch.Tensor:
        d = self.cfg.hidden_size
        stacked = torch.stack(sources, dim=1).float()
        normed = _unweighted_rms_norm(stacked, self.cfg.rms_norm_epsilon)
        q = query.float().view(-1, d)
        sc = torch.einsum("qd,nsd->nqs", q, normed) * (d ** -0.5)
        w = torch.softmax(sc, dim=-1)
        return torch.einsum("nqs,nsd->qnd", w, normed)

    def _message_gate(
        self, lw: LayerRuntimeWeights, tag: str, x: torch.Tensor, msg: torch.Tensor
    ) -> torch.Tensor:
        w_dn, w_fg, w_gg = lw.controllers[tag]
        eps = self.cfg.rms_norm_epsilon
        cat = torch.cat([_unweighted_rms_norm(x, eps), _unweighted_rms_norm(msg, eps)], dim=-1).to(torch.bfloat16)
        lr = F.linear(cat, w_dn)
        fg = torch.tanh(F.linear(lr, w_fg).float())
        gg = torch.tanh(F.linear(lr, w_gg).float())
        return (1.0 - fg) * x.float() + gg * msg.float()

    def _short_conv(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        hist_name: str,
        vstate: VisitKVState,
        conv_capture: dict[tuple[int, str], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        taps = int(weight.shape[-1])
        xf = x.float()
        hist = vstate.conv.get(hist_name)
        if hist is None:
            hist = torch.zeros((taps - 1, xf.shape[1]), dtype=torch.float32, device=xf.device)
        ctx = torch.cat([hist, xf], dim=0)
        if conv_capture is not None:
            conv_capture[(vstate.visit_idx, hist_name)] = ctx
        vstate.conv[hist_name] = ctx[-(taps - 1) :].detach().clone()
        win = ctx.unfold(0, taps, 1)
        conv = (win * weight.float().view(1, -1, taps)).sum(dim=-1)
        return ((conv + xf) / math.sqrt(taps + 1)).to(torch.bfloat16)

    def _dynamic_conv(
        self,
        x: torch.Tensor,
        tap_in: torch.Tensor,
        static_w: torch.Tensor,
        weight_proj: torch.Tensor,
        hist_name: str,
        vstate: VisitKVState,
        conv_capture: dict[tuple[int, str], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        npos, ch = x.shape
        nkv = self.cfg.key_value_heads
        taps = int(static_w.shape[0])
        xf = x.float()
        dyn = F.linear(tap_in.to(torch.bfloat16), weight_proj).float().view(npos, nkv, 1, taps)
        tw = static_w.float().T.reshape(1, nkv, ch // nkv, taps) + dyn
        hist = vstate.conv.get(hist_name)
        if hist is None:
            hist = torch.zeros((taps - 1, ch), dtype=torch.float32, device=xf.device)
        ctx = torch.cat([hist, xf], dim=0)
        if conv_capture is not None:
            conv_capture[(vstate.visit_idx, hist_name)] = ctx
        vstate.conv[hist_name] = ctx[-(taps - 1) :].detach().clone()
        win = ctx.unfold(0, taps, 1).flip(-1).view(npos, nkv, ch // nkv, taps)
        conv = (win * tw).sum(dim=-1).reshape(npos, ch)
        return ((conv + xf) / math.sqrt(2 * taps + 1)).to(torch.bfloat16)

    def _attention_exact_chunked(
        self,
        q: torch.Tensor,
        k_all: torch.Tensor,
        v_all: torch.Tensor,
        k_first_pos: int,
        positions: torch.Tensor,
        bias_tbl: torch.Tensor,
        sinks: torch.Tensor,
        is_sliding: bool,
    ) -> torch.Tensor:
        cfg = self.cfg
        n, nq, hd = q.shape
        rep = cfg.gqa_group
        extent = int(bias_tbl.shape[-1])
        ks = k_all.repeat_interleave(rep, dim=1)
        vs = v_all.repeat_interleave(rep, dim=1)
        kpos = torch.arange(k_first_pos, k_first_pos + ks.shape[0], device=q.device)

        chunks = []
        chunk_q = 64
        for s0 in range(0, n, chunk_q):
            sl = slice(s0, min(s0 + chunk_q, n))
            sc = torch.einsum("qhd,khd->hqk", q[sl].float(), ks.float()) * (hd ** -0.5)
            dist = positions[sl, None] - kpos[None, :]
            gidx = dist.clamp(0, extent - 1).expand(nq, -1, -1)
            rb = bias_tbl[sl].float().transpose(0, 1).gather(-1, gidx)
            rb = rb.masked_fill((dist < 0) | (dist >= extent), 0.0)
            sc = sc + rb
            vis = dist >= 0
            if is_sliding:
                vis = vis & (dist < cfg.sliding_window)
            sc = sc.masked_fill(~vis, float("-inf"))
            with_sink = torch.cat([sc, sinks[sl].float().T[:, :, None]], dim=-1)
            probs = torch.softmax(with_sink, dim=-1)[..., :-1]
            chunks.append(torch.einsum("hqk,khd->qhd", probs, vs.float()).to(torch.bfloat16))
        return torch.cat(chunks, dim=0)

    def _attention(
        self,
        lw: LayerRuntimeWeights,
        visit_idx: int,
        qi: torch.Tensor,
        ki: torch.Tensor,
        vi: torch.Tensor,
        start_pos: int,
        positions: torch.Tensor,
        cache: Box12KVCache,
        conv_capture: dict[tuple[int, str], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        cfg = self.cfg
        n = int(qi.shape[0])
        nq, nkv, hd = cfg.query_heads, cfg.key_value_heads, cfg.head_size
        vstate = cache.visits[visit_idx]
        end_pos = start_pos + n

        q = self.backend.dense_linear(qi, lw.wq_du).view(n, nq, hd)
        q = _l2_clip(q.float() * lw.q_l2_clip_scale.float(), cfg.query_key_clip)
        tau = None
        if not lw.is_sliding:
            tau = self._log_scale(positions)
            q = (q.float() * tau[:, None, None]).to(torch.bfloat16)

        k = self.backend.dense_linear(ki, lw.wk_dv)
        v = self.backend.dense_linear(vi, lw.wv_dv)
        if lw.is_sliding:
            k = self._short_conv(k, lw.k_sconv_weight, "keys", vstate, conv_capture)
            v = self._short_conv(v, lw.v_sconv_weight, "values", vstate, conv_capture)
        else:
            k = self._dynamic_conv(k, ki, lw.k_sconv_static_w, lw.k_sconv_weight_proj, "keys", vstate, conv_capture)
            v = self._dynamic_conv(v, vi, lw.v_sconv_static_w, lw.v_sconv_weight_proj, "values", vstate, conv_capture)
        k = _l2_clip(k.view(n, nkv, hd), cfg.query_key_clip)
        v = _unweighted_rms_norm(v.view(n, nkv, hd), cfg.rms_norm_epsilon).to(torch.bfloat16)

        layer_signs = self.w.tq_signs[lw.layer_idx] if (not lw.is_sliding and vstate.kv_mode == "tq") else None
        cache.append_kv(visit_idx, k, v, start_pos, layer_signs=layer_signs)

        rel = self.backend.dense_linear(qi, lw.wr_du).view(n, nq, cfg.relative_state_size)
        rel = _l2_clip(rel.float() * lw.rel_l2_clip_scale.float(), cfg.relative_clip)
        if tau is not None:
            rel = (rel.float() * tau[:, None, None]).to(torch.bfloat16)
        bias_tbl = F.linear(rel.to(torch.bfloat16), lw.rel_logits_proj.to(torch.bfloat16).T)
        sinks = F.linear(qi.to(torch.bfloat16), lw.attn_sink_proj.to(torch.bfloat16))
        gate = self.backend.dense_linear(qi, lw.gate_attn)

        if lw.is_sliding:
            k_win, v_win, first_pos = cache.get_sliding_kv(visit_idx, start_pos, end_pos)
            out = self._attention_exact_chunked(q, k_win, v_win, first_pos, positions, bias_tbl, sinks, True)
            gated = (out.reshape(n, nq * hd).float() * torch.sigmoid(gate.float())).to(torch.bfloat16)
        elif vstate.kv_mode == "tq":
            outs = []
            for ti in range(n):
                cur_len = start_pos + ti + 1
                max_splits = 16 if cur_len <= 4096 else (32 if cur_len <= 65536 else 64)
                num_splits = min(max_splits, (cur_len + cache.page_size - 1) // cache.page_size)
                sl_t = torch.tensor([cur_len], dtype=torch.int32, device=self.device)
                qp_t = torch.tensor([start_pos + ti], dtype=torch.int32, device=self.device)
                o_i = tq_paged_global_decode_attention(
                    q[ti : ti + 1],
                    vstate.k_pages,
                    vstate.v_pages,
                    cache.page_table,
                    sl_t,
                    layer_signs,
                    q_pos=qp_t,
                    pk_k_rot=vstate.pk_k_rot,
                    pk_v_rot=vstate.pk_v_rot,
                    rel_bias=bias_tbl[ti : ti + 1],
                    sinks=sinks[ti : ti + 1],
                    gate=gate[ti : ti + 1].view(1, nq, hd),
                    num_splits=num_splits,
                )
                outs.append(o_i.reshape(1, nq * hd))
            gated = torch.cat(outs, dim=0)
        else:
            out = self._attention_exact_chunked(
                q, vstate.k_bf16[:end_pos], vstate.v_bf16[:end_pos], 0, positions, bias_tbl, sinks, False
            )
            gated = (out.reshape(n, nq * hd).float() * torch.sigmoid(gate.float())).to(torch.bfloat16)

        return self.backend.dense_linear(gated, lw.wo_ud)

    def _experts(self, lw: LayerRuntimeWeights, x: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        x_bf16 = x.to(torch.bfloat16)
        logits = F.linear(x_bf16, lw.router_weight.to(torch.bfloat16)).float()
        scores = torch.sigmoid(logits)
        chosen = torch.topk(scores + lw.router_bias.float(), cfg.experts_per_token, dim=-1).indices
        rw = scores.gather(1, chosen)
        rw = (rw / (rw.sum(dim=-1, keepdim=True) + ROUTER_WEIGHT_SUM_EPSILON)) * cfg.route_scale

        n_tok, k_top = chosen.shape
        x_rep = x_bf16.unsqueeze(1).expand(n_tok, k_top, cfg.hidden_size).reshape(n_tok * k_top, cfg.hidden_size)
        e_flat = chosen.reshape(n_tok * k_top).to(torch.int32)
        gu = self.backend.moe_part(x_rep, e_flat, lw.moe_gu)
        # P0 #1 FIX: Box-12 gate-up stores INTERLEAVED [g0, u0, g1, u1, ...] (`cut/gptaq.py:398-400`)!
        g = gu[:, 0::2].float()
        u = gu[:, 1::2].float()
        act = (_softcap(g, cfg.gate_cap) * torch.sigmoid(g) * _softcap(u, cfg.up_cap)).to(torch.bfloat16)
        dn = self.backend.moe_part(act, e_flat, lw.moe_dn)
        out = (dn.view(n_tok, k_top, cfg.hidden_size).float() * rw.unsqueeze(-1)).sum(dim=1)
        return out.to(torch.bfloat16)

    def _layer_visit(
        self,
        layer_idx: int,
        visit_idx: int,
        hidden: torch.Tensor,
        blocks: list[torch.Tensor],
        messages: torch.Tensor | None,
        start_pos: int,
        positions: torch.Tensor,
        cache: Box12KVCache,
        conv_capture: dict[tuple[int, str], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        cfg = self.cfg
        lw = self.w.layers[layer_idx]
        vstate = cache.visits[visit_idx]
        block_in = hidden

        if layer_idx == 0:
            mixed = [hidden, hidden, hidden]
        else:
            q = self.w.attn_queries[layer_idx - 1]
            mixed_t = self._depth_mix(q, blocks + [hidden])
            if lw.is_sliding:
                mixed = [mixed_t[0], mixed_t[0], mixed_t[0]]
            else:
                mixed = [mixed_t[0], mixed_t[1], mixed_t[2]]

        if messages is not None:
            mixed = [
                self._message_gate(lw, tag, m_in, msg)
                for tag, m_in, msg in zip(("attn", "k", "v"), mixed, messages[:3])
            ]

        if lw.is_sliding:
            normed = [_rms_norm(m_in, lw.attn_norm, cfg.rms_norm_epsilon) for m_in in mixed]
        else:
            normed = [
                _rms_norm(mixed[0], lw.q_input_norm, cfg.rms_norm_epsilon),
                _rms_norm(mixed[1], lw.k_input_norm, cfg.rms_norm_epsilon),
                _rms_norm(mixed[2], lw.v_input_norm, cfg.rms_norm_epsilon),
            ]

        att = self._attention(lw, visit_idx, normed[0], normed[1], normed[2], start_pos, positions, cache, conv_capture)
        att = self._short_conv(att, lw.attn_sconv, "attention_output", vstate, conv_capture)

        if cfg.is_block_boundary(layer_idx):
            blocks.append(block_in)
            res = att.float()
        else:
            res = block_in.float() + att.float()

        mlp_in = self._depth_mix(self.w.mlp_queries[layer_idx], blocks + [res])[0]
        if messages is not None:
            mlp_in = self._message_gate(lw, "mlp", mlp_in, messages[3])
        exp_out = self._experts(lw, _rms_norm(mlp_in, lw.mlp_norm, cfg.rms_norm_epsilon))
        exp_out = self._short_conv(exp_out, lw.mlp_sconv, "expert_output", vstate, conv_capture)
        return (res + exp_out.float()).to(torch.bfloat16)

    def _loop_messages(
        self, prev_blocks: list[torch.Tensor], prev_hidden: torch.Tensor, loop_layer: int
    ) -> torch.Tensor:
        qm = self.w.cross_pass_queries.view(-1, 2, self.cfg.hidden_size)[loop_layer]
        kv = self.w.cross_pass_kv_queries.view(-1, 2, self.cfg.hidden_size)[loop_layer]
        qs = torch.stack([qm[0], kv[0], kv[1], qm[1]], dim=0)
        return self._depth_mix(qs, prev_blocks + [prev_hidden])

    def _unembed(self, final_hidden: torch.Tensor) -> torch.Tensor:
        normed = _rms_norm(final_hidden, self.w.final_norm, self.cfg.rms_norm_epsilon)
        raw = self.backend.dense_linear(normed, self.w.unembed).float()
        return _softcap(raw, self.cfg.final_logit_cap)

    @torch.no_grad()
    def _forward_chunk(
        self,
        token_ids: torch.Tensor,
        cache: Box12KVCache,
        *,
        passes: int,
        return_all_logits: bool,
    ) -> torch.Tensor:
        cfg = self.cfg
        n = int(token_ids.shape[0])
        start_pos = cache.length
        cache.check_capacity(start_pos, n)

        positions = torch.arange(start_pos, start_pos + n, dtype=torch.int64, device=self.device)
        rows = self.w.embed_weight_host[token_ids.to("cpu")].to(self.device, non_blocking=True)
        hidden = _rms_norm(rows, self.w.embed_norm, cfg.rms_norm_epsilon)
        blocks: list[torch.Tensor] = []

        for layer_idx in range(cfg.loop_start):
            hidden = self._layer_visit(layer_idx, layer_idx, hidden, blocks, None, start_pos, positions, cache)

        pre_hidden, pre_nblk = hidden, len(blocks)
        pre_blocks = list(blocks)
        prev_pass: tuple[list[torch.Tensor], torch.Tensor] | None = None

        for p in range(passes):
            hidden, blocks = pre_hidden, list(pre_blocks)
            v_base = cfg.loop_start + p * (cfg.loop_end - cfg.loop_start)
            for rel_i, layer_idx in enumerate(range(cfg.loop_start, cfg.loop_end)):
                msgs = None if prev_pass is None else self._loop_messages(prev_pass[0], prev_pass[1], rel_i)
                hidden = self._layer_visit(layer_idx, v_base + rel_i, hidden, blocks, msgs, start_pos, positions, cache)
            prev_pass = (blocks[pre_nblk + 1 :], hidden)

        coda_base = cfg.loop_start + cfg.loop_passes * (cfg.loop_end - cfg.loop_start)
        for ci, layer_idx in enumerate(range(cfg.loop_end, cfg.num_layers)):
            hidden = self._layer_visit(layer_idx, coda_base + ci, hidden, blocks, None, start_pos, positions, cache)

        final = self._depth_mix(self.w.output_query, blocks + [hidden])[0]
        cache.length = start_pos + n
        if return_all_logits:
            return self._unembed(final)
        return self._unembed(final[-1:])

    @torch.no_grad()
    def forward_tokens(
        self,
        token_ids: torch.Tensor,
        cache: Box12KVCache,
        *,
        num_passes: int | None = None,
        return_all_logits: bool = False,
    ) -> torch.Tensor:
        cfg = self.cfg
        passes = cfg.loop_passes if num_passes is None else int(num_passes)
        if passes < 1 or passes > cfg.loop_passes:
            raise ValueError(f"num_passes must be in 1..{cfg.loop_passes}, got {passes}")
        if cache.active_passes is not None and cache.active_passes != passes and cache.length > 0:
            raise RuntimeError(f"Cannot switch live cache from num_passes={cache.active_passes} to {passes}")
        n = int(token_ids.shape[0])
        if n == 0:
            raise ValueError("token_ids must be non-empty")
        if cache.length + n > cache.max_seq_len:
            raise ValueError(f"KV capacity exceeded: {cache.length} + {n} > max_seq_len={cache.max_seq_len}")
        cache.active_passes = passes

        if n <= PREFILL_CHUNK_TOKENS:
            return self._forward_chunk(token_ids, cache, passes=passes, return_all_logits=return_all_logits)

        out_chunks = []
        for s0 in range(0, n, PREFILL_CHUNK_TOKENS):
            s1 = min(s0 + PREFILL_CHUNK_TOKENS, n)
            is_last = (s1 == n)
            lg = self._forward_chunk(
                token_ids[s0:s1], cache, passes=passes, return_all_logits=(return_all_logits or False)
            )
            if return_all_logits or is_last:
                out_chunks.append(lg)
        return torch.cat(out_chunks, dim=0) if return_all_logits else out_chunks[-1]

    @torch.no_grad()
    def _draft_step_save_mid(
        self,
        tok_id: int,
        cache: Box12KVCache,
        draft_passes: int,
    ) -> tuple[int, torch.Tensor, list[torch.Tensor], tuple[list[torch.Tensor], torch.Tensor]]:
        cfg = self.cfg
        start_pos = cache.length
        cache.check_capacity(start_pos, 1)
        pos = torch.tensor([start_pos], dtype=torch.int64, device=self.device)
        row = self.w.embed_weight_host[tok_id : tok_id + 1].to(self.device, non_blocking=True)
        hidden = _rms_norm(row, self.w.embed_norm, cfg.rms_norm_epsilon)
        blocks: list[torch.Tensor] = []

        for layer_idx in range(cfg.loop_start):
            hidden = self._layer_visit(layer_idx, layer_idx, hidden, blocks, None, start_pos, pos, cache)

        pre_hidden, pre_nblk = hidden, len(blocks)
        pre_blocks = list(blocks)
        prev_pass: tuple[list[torch.Tensor], torch.Tensor] | None = None

        for p in range(draft_passes):
            hidden, blocks = pre_hidden, list(pre_blocks)
            v_base = cfg.loop_start + p * (cfg.loop_end - cfg.loop_start)
            for rel_i, layer_idx in enumerate(range(cfg.loop_start, cfg.loop_end)):
                msgs = None if prev_pass is None else self._loop_messages(prev_pass[0], prev_pass[1], rel_i)
                hidden = self._layer_visit(layer_idx, v_base + rel_i, hidden, blocks, msgs, start_pos, pos, cache)
            prev_pass = (blocks[pre_nblk + 1 :], hidden)

        coda_base = cfg.loop_start + cfg.loop_passes * (cfg.loop_end - cfg.loop_start)
        for ci, layer_idx in enumerate(range(cfg.loop_end, cfg.num_layers)):
            hidden = self._layer_visit(layer_idx, coda_base + ci, hidden, blocks, None, start_pos, pos, cache)

        final = self._depth_mix(self.w.output_query, blocks + [hidden])[0]
        logits = self._unembed(final)
        next_tok = int(torch.argmax(logits[0]).item())
        cache.length = start_pos + 1
        return next_tok, pre_hidden, pre_blocks, prev_pass

    @torch.no_grad()
    def generate_loop_draft_greedy(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 64,
        draft_k: int = 3,
        draft_passes: int = 1,
        kv_mode: str = "tq",
        cache: Box12KVCache | None = None,
    ) -> tuple[list[int], LoopDraftStats, Box12KVCache]:
        if draft_passes not in (1, 2):
            raise ValueError(f"draft_passes must be 1 or 2, got {draft_passes}")
        if draft_k < 1 or draft_k > PREFILL_CHUNK_TOKENS - 1:
            raise ValueError(f"draft_k must be in 1..{PREFILL_CHUNK_TOKENS - 1}, got {draft_k}")
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")
        cfg = self.cfg
        if cache is None:
            cache = Box12KVCache(
                cfg,
                max_seq_len=len(prompt_ids) + max_new_tokens + draft_k + 8,
                kv_mode=kv_mode,
                device=self.device,
            )
        if max_new_tokens <= 0:
            return [], LoopDraftStats(), cache

        logits = self.forward_tokens(torch.tensor(prompt_ids, dtype=torch.long), cache, return_all_logits=False)
        cur_tok = int(torch.argmax(logits[0]).item())
        generated: list[int] = [cur_tok]
        stats = LoopDraftStats(tokens_generated=1)

        early_visits = list(range(0, cfg.loop_start + draft_passes * (cfg.loop_end - cfg.loop_start)))
        late_visits = list(range(cfg.loop_start + draft_passes * (cfg.loop_end - cfg.loop_start), 48))

        while len(generated) < max_new_tokens and cur_tok != cfg.end_of_sequence_token:
            k_step = min(draft_k, max_new_tokens - len(generated))
            base_len = cache.length
            batch_n = k_step + 1
            cache.check_capacity(base_len, batch_n)

            late_snap = cache.snapshot_visits(late_visits)
            early_snaps = [cache.snapshot_visits(early_visits)]

            draft_out_toks: list[int] = []
            pre_h_list: list[torch.Tensor] = []
            pre_b_list: list[list[torch.Tensor]] = []
            prev_p_list: list[tuple[list[torch.Tensor], torch.Tensor]] = []

            tok = cur_tok
            for _ in range(k_step):
                nxt, ph, pb, pp = self._draft_step_save_mid(tok, cache, draft_passes)
                draft_out_toks.append(nxt)
                pre_h_list.append(ph)
                pre_b_list.append(pb)
                prev_p_list.append(pp)
                early_snaps.append(cache.snapshot_visits(early_visits))
                tok = nxt

            pos_last_i = cache.length
            pos_last = torch.tensor([pos_last_i], dtype=torch.int64, device=self.device)
            row_last = self.w.embed_weight_host[tok : tok + 1].to(self.device, non_blocking=True)
            h_last = _rms_norm(row_last, self.w.embed_norm, cfg.rms_norm_epsilon)
            b_last: list[torch.Tensor] = []
            for layer_idx in range(cfg.loop_start):
                h_last = self._layer_visit(layer_idx, layer_idx, h_last, b_last, None, pos_last_i, pos_last, cache)
            ph_l, pn_l = h_last, len(b_last)
            pb_l = list(b_last)
            pp_l = None
            for p in range(draft_passes):
                h_last, b_last = ph_l, list(pb_l)
                v_base = cfg.loop_start + p * (cfg.loop_end - cfg.loop_start)
                for rel_i, layer_idx in enumerate(range(cfg.loop_start, cfg.loop_end)):
                    msgs = None if pp_l is None else self._loop_messages(pp_l[0], pp_l[1], rel_i)
                    h_last = self._layer_visit(layer_idx, v_base + rel_i, h_last, b_last, msgs, pos_last_i, pos_last, cache)
                pp_l = (b_last[pn_l + 1 :], h_last)
            pre_h_list.append(ph_l)
            pre_b_list.append(pb_l)
            prev_p_list.append(pp_l)
            early_snaps.append(cache.snapshot_visits(early_visits))

            cache.restore_visits(late_visits, late_snap)
            verify_positions = torch.arange(base_len, base_len + batch_n, dtype=torch.int64, device=self.device)
            pre_hidden_b = torch.cat(pre_h_list, dim=0)
            pre_blocks_b = [torch.cat([pb[bi] for pb in pre_b_list], dim=0) for bi in range(len(pre_b_list[0]))]
            prev_pass_b = (
                [torch.cat([pp[0][bi] for pp in prev_p_list], dim=0) for bi in range(len(prev_p_list[0][0]))],
                torch.cat([pp[1] for pp in prev_p_list], dim=0),
            )
            pre_nblk = len(pre_blocks_b)

            saved_late_ctx: dict[tuple[int, str], torch.Tensor] = {}
            prev_pass = prev_pass_b
            for p in range(draft_passes, cfg.loop_passes):
                hidden, blocks = pre_hidden_b, list(pre_blocks_b)
                v_base = cfg.loop_start + p * (cfg.loop_end - cfg.loop_start)
                for rel_i, layer_idx in enumerate(range(cfg.loop_start, cfg.loop_end)):
                    msgs = self._loop_messages(prev_pass[0], prev_pass[1], rel_i)
                    hidden = self._layer_visit(
                        layer_idx, v_base + rel_i, hidden, blocks, msgs, base_len, verify_positions, cache, saved_late_ctx
                    )
                prev_pass = (blocks[pre_nblk + 1 :], hidden)

            coda_base = cfg.loop_start + cfg.loop_passes * (cfg.loop_end - cfg.loop_start)
            for ci, layer_idx in enumerate(range(cfg.loop_end, cfg.num_layers)):
                hidden = self._layer_visit(
                    layer_idx, coda_base + ci, hidden, blocks, None, base_len, verify_positions, cache, saved_late_ctx
                )

            final = self._depth_mix(self.w.output_query, blocks + [hidden])[0]
            verify_logits = self._unembed(final)
            verify_toks = torch.argmax(verify_logits, dim=-1).tolist()

            n_acc = 0
            for i in range(k_step):
                if verify_toks[i] == draft_out_toks[i]:
                    n_acc += 1
                else:
                    break

            committed = verify_toks[: n_acc + 1]
            keep_cnt = 0
            for t_id in committed:
                if len(generated) < max_new_tokens:
                    generated.append(t_id)
                    keep_cnt += 1
                    cur_tok = t_id
                    if t_id == cfg.end_of_sequence_token:
                        break

            if keep_cnt < batch_n:
                cache.restore_visits(early_visits, early_snaps[keep_cnt])
                for (v_idx, hname), ctx in saved_late_ctx.items():
                    taps_m1 = cache.visits[v_idx].conv[hname].shape[0]
                    cache.visits[v_idx].conv[hname] = ctx[keep_cnt : keep_cnt + taps_m1].detach().clone()
            cache.length = base_len + keep_cnt

            stats.draft_proposals += k_step
            stats.draft_accepted += n_acc
            stats.tokens_generated += keep_cnt
            stats.verify_steps += 1

        return generated, stats, cache

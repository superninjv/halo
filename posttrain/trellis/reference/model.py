# SPDX-License-Identifier: FSL-1.1-ALv2
"""Exact FP32/BF16 PyTorch forward pass for Inkling-2-Mini (24 layers, 3x middle loop, 48 visits)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import torch
from safetensors import safe_open

from . import expert_formats
from .config import L2_CLIP_NORM_EPSILON, ROUTER_WEIGHT_SUM_EPSILON, TextConfig, read_text_config

CHECKPOINT_FILE = "model-00001-of-00001.safetensors"
TEXT_PREFIX = "model.llm."
ATTENTION_QUERY_CHUNK = 512


@dataclass
class Settings:
    round_expert_inputs: bool = True
    round_to_bfloat16: bool = False
    reversed_expert_sum_layers: tuple[int, ...] = ()


@dataclass
class VisitCache:
    keys: torch.Tensor | None = None
    values: torch.Tensor | None = None
    convolution_history: dict[str, torch.Tensor] = field(default_factory=dict)


class Cache:
    def __init__(self, visit_count: int):
        self.visits = [VisitCache() for _ in range(visit_count)]
        self.length = 0


class ExpertLayer:
    def __init__(self, packed: dict[str, torch.Tensor], byte_table: torch.Tensor):
        self.packed = packed
        self.byte_table = byte_table
        self.weight_format = "nvfp4" if "w13_weight_amax" in packed else "mxfp8"
        self.input_format = self.weight_format
        if self.weight_format == "nvfp4":
            self.expert_factors = {
                k: packed[f"{k}_weight_amax"].float() / packed[f"{k}_weight_outer_scale_denominator"].float()
                for k in ("w13", "w2")
            }

    def unpack(self, name: str, expert: int) -> torch.Tensor:
        w = self.packed[f"{name}_weight"][expert]
        s = self.packed[f"{name}_weight_scale"][expert]
        if self.weight_format == "nvfp4":
            return expert_formats.unpack_nvfp4(w, s, self.expert_factors[name][expert : expert + 1], self.byte_table)
        return expert_formats.unpack_mxfp8(w, s)

    def matrices(self, expert: int) -> tuple[torch.Tensor, torch.Tensor]:
        return expert_formats.split_gate_and_up(self.unpack("w13", expert)), self.unpack("w2", expert)

    def round_input(self, rows: torch.Tensor) -> torch.Tensor:
        if self.input_format == "nvfp4":
            return expert_formats.round_rows_to_nvfp4_fouroversix(rows)
        return expert_formats.round_rows_to_mxfp8(rows)


def softcap(values: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.tanh(values / cap) * cap


class Model:
    def __init__(
        self,
        config: TextConfig,
        weights: dict[str, torch.Tensor],
        expert_layers: list[ExpertLayer],
        device: torch.device | str,
    ):
        self.config = config
        self.weights = weights
        self.expert_layers = expert_layers
        self.device = device
        self.settings = Settings()
        self.visits = config.visit_order()
        self.routing_observer: Callable | None = None
        self.attention_observer: Callable | None = None
        self.route_chooser: Callable | None = None

    @classmethod
    def load(cls, checkpoint_directory: Path, device: torch.device | str = "cuda") -> "Model":
        cfg = read_text_config(checkpoint_directory)
        weights: dict[str, torch.Tensor] = {}
        packed: list[dict[str, torch.Tensor]] = [{} for _ in range(cfg.num_layers)]
        with safe_open(Path(checkpoint_directory) / CHECKPOINT_FILE, framework="pt", device=str(device)) as f:
            for key in f.keys():
                if not key.startswith(TEXT_PREFIX):
                    continue
                short = key[len(TEXT_PREFIX) :]
                if ".mlp.experts." in short:
                    layer_idx = int(short.split(".")[1])
                    packed[layer_idx][short.split(".mlp.experts.")[1]] = f.get_tensor(key)
                else:
                    weights[short] = f.get_tensor(key).float()
        weights["unembed.weight"] = weights["unembed.weight"][: cfg.unpadded_vocabulary_size].contiguous()
        bt = expert_formats.nvfp4_byte_table(device)
        return cls(cfg, weights, [ExpertLayer(p, bt) for p in packed], device)

    def bf16(self, x: torch.Tensor) -> torch.Tensor:
        return x.to(torch.bfloat16).float() if self.settings.round_to_bfloat16 else x

    def bf16_linear(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return self.bf16(self.bf16(x) @ w.T)

    def rms_norm(self, x: torch.Tensor, weight_name: str) -> torch.Tensor:
        inv = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.config.rms_norm_epsilon)
        return self.bf16(self.weights[weight_name] * (x * inv))

    def unweighted_rms_norm(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.config.rms_norm_epsilon)

    @staticmethod
    def l2_clip(heads: torch.Tensor, threshold: float) -> torch.Tensor:
        norm = torch.linalg.vector_norm(heads, dim=-1, keepdim=True)
        return heads * (threshold / (norm + L2_CLIP_NORM_EPSILON)).clamp(max=1.0)

    def log_scale(self, positions: torch.Tensor) -> torch.Tensor:
        ratio = ((positions + 1).float() / self.config.log_scaling_floor).clamp(min=1.0)
        return 1.0 + self.config.log_scaling_alpha * torch.log(ratio)

    def depth_mix(self, query: torch.Tensor, sources: list[torch.Tensor]) -> torch.Tensor:
        d = self.config.hidden_size
        normed = self.unweighted_rms_norm(torch.stack(sources, dim=1).float())
        q = query.view(-1, d)
        sc = torch.einsum("qd,psd->pqs", q, normed) * (d**-0.5)
        w = torch.softmax(sc, dim=-1)
        return torch.einsum("pqs,psd->qpd", w, normed)

    def message_gate(self, prefix: str, which: str, x: torch.Tensor, msg: torch.Tensor) -> torch.Tensor:
        ctrl = f"{prefix}controllers.{which}."
        cat = torch.cat([self.unweighted_rms_norm(x), self.unweighted_rms_norm(msg)], dim=-1)
        lr = self.bf16_linear(cat, self.weights[ctrl + "down_weight"])
        fg = torch.tanh(lr @ self.weights[ctrl + "forget_weight"].T)
        gg = torch.tanh(lr @ self.weights[ctrl + "gain_weight"].T)
        return (1.0 - fg) * x + gg * msg

    def short_convolution(
        self, x: torch.Tensor, weight: torch.Tensor, history_name: str, vcache: VisitCache
    ) -> torch.Tensor:
        taps = weight.shape[-1]
        hist = vcache.convolution_history.get(history_name)
        if hist is None:
            hist = x.new_zeros(taps - 1, x.shape[1])
        ctx = torch.cat([hist, x], dim=0)
        vcache.convolution_history[history_name] = ctx[-(taps - 1) :]
        win = ctx.unfold(0, taps, 1)
        conv = (win * weight.view(-1, taps)).sum(dim=-1)
        return self.bf16((conv + x) / math.sqrt(taps + 1))

    def dynamic_convolution(
        self, x: torch.Tensor, tap_in: torch.Tensor, prefix: str, history_name: str, vcache: VisitCache
    ) -> torch.Tensor:
        npos, ch = x.shape
        nkv = self.config.key_value_heads
        static = self.weights[prefix + "static_w"]
        taps = static.shape[0]
        dyn = self.bf16_linear(tap_in, self.weights[prefix + "weight_proj"]).view(npos, nkv, 1, taps)
        tw = static.T.reshape(nkv, ch // nkv, taps) + dyn
        hist = vcache.convolution_history.get(history_name)
        if hist is None:
            hist = x.new_zeros(taps - 1, ch)
        ctx = torch.cat([hist, x], dim=0)
        vcache.convolution_history[history_name] = ctx[-(taps - 1) :]
        win = ctx.unfold(0, taps, 1).flip(-1).view(npos, nkv, ch // nkv, taps)
        conv = (win * tw).sum(dim=-1).reshape(npos, ch)
        return self.bf16((conv + x) / math.sqrt(2 * taps + 1))

    def attention(
        self,
        layer: int,
        qi: torch.Tensor,
        ki: torch.Tensor,
        vi: torch.Tensor,
        positions: torch.Tensor,
        vcache: VisitCache,
    ) -> torch.Tensor:
        cfg = self.config
        ap = f"layers.{layer}.attn."
        sliding = cfg.is_sliding(layer)
        n = qi.shape[0]
        nq, nkv, hd = cfg.query_heads, cfg.key_value_heads, cfg.head_size

        if self.attention_observer is not None:
            for tag, inp in (("query", qi), ("key", ki), ("value", vi)):
                self.attention_observer(tag, inp)

        q = self.bf16_linear(qi, self.weights[ap + "wq_du.weight"]).view(n, nq, hd)
        q = self.bf16(self.l2_clip(q * self.weights[ap + "q_l2_clip.scale"], cfg.query_key_clip))
        tau = None
        if not sliding:
            tau = self.log_scale(positions)
            q = self.bf16(q * tau[:, None, None])

        k = self.bf16_linear(ki, self.weights[ap + "wk_dv.weight"])
        v = self.bf16_linear(vi, self.weights[ap + "wv_dv.weight"])
        if sliding:
            k = self.short_convolution(k, self.weights[ap + "k_sconv.weight"], "keys", vcache)
            v = self.short_convolution(v, self.weights[ap + "v_sconv.weight"], "values", vcache)
        else:
            k = self.dynamic_convolution(k, ki, ap + "k_sconv.", "keys", vcache)
            v = self.dynamic_convolution(v, vi, ap + "v_sconv.", "values", vcache)
        k = self.bf16(self.l2_clip(k.view(n, nkv, hd), cfg.query_key_clip))
        v = self.bf16(self.unweighted_rms_norm(v.view(n, nkv, hd)))

        if vcache.keys is None:
            vcache.keys, vcache.values = k, v
        else:
            vcache.keys = torch.cat([vcache.keys, k], dim=0)
            vcache.values = torch.cat([vcache.values, v], dim=0)

        rel = self.bf16_linear(qi, self.weights[ap + "wr_du.weight"]).view(n, nq, -1)
        rel = self.bf16(self.l2_clip(rel * self.weights[ap + "rel_l2_clip.scale"], cfg.relative_clip))
        if tau is not None:
            rel = self.bf16(rel * tau[:, None, None])
        bias_tbl = self.bf16(rel @ self.weights[ap + "rel_logits_proj.proj"])
        extent = bias_tbl.shape[-1]

        sinks = self.bf16_linear(qi, self.weights[ap + "attn_sink_proj.weight"])
        rep = nq // nkv
        ks = vcache.keys.repeat_interleave(rep, dim=1)
        vs = vcache.values.repeat_interleave(rep, dim=1)
        kpos = torch.arange(ks.shape[0], device=ks.device)

        chunks = []
        for s0 in range(0, n, ATTENTION_QUERY_CHUNK):
            sl = slice(s0, s0 + ATTENTION_QUERY_CHUNK)
            sc = self.bf16(torch.einsum("qhd,khd->hqk", q[sl], ks))
            sc = self.bf16(sc * (hd**-0.5))
            dist = positions[sl, None] - kpos[None, :]
            gidx = dist.clamp(0, extent - 1).expand(nq, -1, -1)
            rb = bias_tbl[sl].transpose(0, 1).gather(-1, gidx)
            rb = rb.masked_fill((dist < 0) | (dist >= extent), 0.0)
            sc = self.bf16(sc + rb)
            vis = dist >= 0
            if sliding:
                vis &= dist < cfg.sliding_window
            sc = sc.masked_fill(~vis, float("-inf"))
            with_sink = torch.cat([sc, sinks[sl].T[:, :, None]], dim=-1)
            probs = self.bf16(torch.softmax(with_sink, dim=-1)[..., :-1])
            chunks.append(self.bf16(torch.einsum("hqk,khd->qhd", probs, vs)))

        out = torch.cat(chunks, dim=0).reshape(n, nq * hd)
        gate = torch.sigmoid(self.bf16_linear(qi, self.weights[ap + "gate_attn.weight"]))
        gated = self.bf16(out * gate)
        if self.attention_observer is not None:
            self.attention_observer("output", gated)
        return self.bf16_linear(gated, self.weights[ap + "wo_ud.weight"])

    def experts(self, layer: int, x: torch.Tensor) -> torch.Tensor:
        cfg = self.config
        gp = f"layers.{layer}.mlp.gate."
        el = self.expert_layers[layer]
        do_round = self.settings.round_expert_inputs

        scores = torch.sigmoid(x @ self.weights[gp + "weight"].T)
        chosen = torch.topk(scores + self.weights[gp + "bias"], cfg.experts_per_token, dim=-1).indices
        if self.route_chooser is not None:
            chosen = self.route_chooser(chosen)
        rw = scores.gather(1, chosen)
        rw = (rw / (rw.sum(dim=-1, keepdim=True) + ROUTER_WEIGHT_SUM_EPSILON)) * cfg.route_scale
        if self.routing_observer is not None:
            self.routing_observer(x, chosen, rw)

        total = torch.zeros_like(x)
        inter = cfg.expert_intermediate_size
        order = chosen.unique().tolist()
        if layer in self.settings.reversed_expert_sum_layers:
            order.reverse()
        for eid in order:
            rows, slot = torch.where(chosen == eid)
            w_gu, w_dn = el.matrices(eid)
            inp = el.round_input(x[rows]) if do_round else x[rows]
            w_r = rw[rows, slot][:, None]
            gu = self.bf16(inp @ w_gu.T)
            g, u = gu[:, :inter], gu[:, inter:]
            act = softcap(g, cfg.gate_cap) * torch.sigmoid(g) * softcap(u, cfg.up_cap)
            if do_round:
                act = el.round_input(self.bf16(act * w_r))
                y = self.bf16(act @ w_dn.T)
            else:
                y = self.bf16(self.bf16(act) @ w_dn.T) * w_r
            total.index_add_(0, rows, y)
        return self.bf16(total)

    def layer_visit(
        self,
        layer: int,
        hidden: torch.Tensor,
        blocks: list[torch.Tensor],
        messages: torch.Tensor | None,
        positions: torch.Tensor,
        vcache: VisitCache,
    ) -> torch.Tensor:
        cfg = self.config
        p = f"layers.{layer}."
        sliding = cfg.is_sliding(layer)
        block_in = hidden

        if layer == 0:
            mixed = [hidden, hidden, hidden]
        else:
            q = self.weights[f"attn_res.attn_queries.{layer - 1}"]
            mixed = list(self.depth_mix(q, blocks + [hidden]))
            if sliding:
                mixed = [mixed[0], mixed[0], mixed[0]]

        if messages is not None:
            mixed = [
                self.message_gate(p, tag, m_in, msg)
                for tag, m_in, msg in zip(("attn", "k", "v"), mixed, messages[:3])
            ]
        if sliding:
            normed = [self.rms_norm(m_in, p + "attn_norm.weight") for m_in in mixed]
        else:
            normed = [self.rms_norm(m_in, p + f"{c}_input_norm.weight") for c, m_in in zip("qkv", mixed)]

        att = self.attention(layer, normed[0], normed[1], normed[2], positions, vcache)
        att = self.short_convolution(att, self.weights[p + "attn_sconv.weight"], "attention_output", vcache)

        if cfg.is_block_boundary(layer):
            blocks.append(block_in)
            res = att
        else:
            res = block_in + att

        mlp_in = self.depth_mix(self.weights[f"attn_res.mlp_queries.{layer}"], blocks + [res])[0]
        if messages is not None:
            mlp_in = self.message_gate(p, "mlp", mlp_in, messages[3])
        exp_out = self.experts(layer, self.rms_norm(mlp_in, p + "mlp_norm.weight"))
        exp_out = self.short_convolution(exp_out, self.weights[p + "mlp_sconv.weight"], "expert_output", vcache)
        return self.bf16(res + exp_out)

    def loop_messages(
        self, prev_blocks: list[torch.Tensor], prev_hidden: torch.Tensor, loop_layer: int
    ) -> torch.Tensor:
        qm = self.weights["middle_cycle_cross_pass_queries"].unflatten(0, (-1, 2))[loop_layer]
        kv = self.weights["middle_cycle_cross_pass_kv_queries"].unflatten(0, (-1, 2))[loop_layer]
        qs = torch.stack([qm[0], kv[0], kv[1], qm[1]], dim=0)
        return self.depth_mix(qs, prev_blocks + [prev_hidden])

    def unembed(self, final: torch.Tensor) -> torch.Tensor:
        return softcap(self.bf16_linear(final, self.weights["unembed.weight"]), self.config.final_logit_cap)

    @torch.no_grad()
    def forward(self, token_ids: torch.Tensor, cache: Cache, visit_states: list[torch.Tensor] | None = None) -> torch.Tensor:
        gen = self.forward_visits(token_ids, cache, visit_states)
        while True:
            try:
                next(gen)
            except StopIteration as done:
                return self.unembed(done.value)

    def forward_visits(self, token_ids: torch.Tensor, cache: Cache, visit_states: list[torch.Tensor] | None = None):
        cfg = self.config
        positions = torch.arange(cache.length, cache.length + token_ids.shape[0], device=self.device)
        emb_tbl = self.weights["embed.weight"]
        rows = emb_tbl[token_ids.to(emb_tbl.device)].to(self.device, torch.float32)
        hidden = self.rms_norm(rows, "embed_norm.weight")
        blocks: list[torch.Tensor] = []
        v_idx = 0

        def step(layer: int, h: torch.Tensor, blks: list[torch.Tensor], msgs: torch.Tensor | None) -> torch.Tensor:
            nonlocal v_idx
            out = self.layer_visit(layer, h, blks, msgs, positions, cache.visits[v_idx])
            if visit_states is not None:
                visit_states.append(out[-1].clone())
            v_idx += 1
            return out

        for layer in range(cfg.loop_start):
            yield layer
            hidden = step(layer, hidden, blocks, None)

        pre_hidden, pre_nblk = hidden, len(blocks)
        pre_blocks = list(blocks)
        prev_pass = None
        for _ in range(cfg.loop_passes):
            hidden, blocks = pre_hidden, list(pre_blocks)
            for rel_i, layer in enumerate(range(cfg.loop_start, cfg.loop_end)):
                yield layer
                msgs = None if prev_pass is None else self.loop_messages(prev_pass[0], prev_pass[1], rel_i)
                hidden = step(layer, hidden, blocks, msgs)
            prev_pass = (blocks[pre_nblk + 1 :], hidden)

        for layer in range(cfg.loop_end, cfg.num_layers):
            yield layer
            hidden = step(layer, hidden, blocks, None)

        final = self.depth_mix(self.weights["attn_res.output_query"], blocks + [hidden])[0]
        cache.length += token_ids.shape[0]
        return self.rms_norm(final, "norm.weight")

    def new_cache(self) -> Cache:
        return Cache(len(self.visits))

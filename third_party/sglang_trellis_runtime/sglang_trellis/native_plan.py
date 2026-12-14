# SPDX-License-Identifier: Apache-2.0
"""Host-only descriptors for csrc/box12_plan.cuh. No tensor storage is owned here."""

import ctypes as ct

import torch

P, I, F = ct.c_void_p, ct.c_int, ct.c_float


def _ptrs(names):
    return [(name, P) for name in names.split()]


class Box12Projection(ct.Structure):
    _fields_ = [
        ("words", P),
        ("scales", P),
        ("rows", I),
        ("cols", I),
    ]


class Box12LayerPlan(ct.Structure):
    _fields_ = [
        *_ptrs("attn_norm q_input_norm k_input_norm v_input_norm mlp_norm"),
        ("wq_du", Box12Projection),
        ("wk_dv", Box12Projection),
        ("wv_dv", Box12Projection),
        ("wr_du", Box12Projection),
        ("gate_attn", Box12Projection),
        ("wo_ud", Box12Projection),
        *_ptrs("q_l2_clip_scale rel_l2_clip_scale"),
        *_ptrs("k_sconv_weight v_sconv_weight"),
        *_ptrs("k_sconv_weight_proj v_sconv_weight_proj k_sconv_static_w v_sconv_static_w"),
        *_ptrs("rel_logits_proj attn_sink_proj"),
        *_ptrs("attn_sconv mlp_sconv"),
        ("controllers", (P * 3) * 4),
        ("router_weight", P),
        ("router_bias", P),
        *_ptrs("gu_metas dn_metas"),
        ("tq_signs", P),
        ("is_sliding", I),
        ("is_block_boundary", I),
    ]


class Box12ModelPlan(ct.Structure):
    _fields_ = [
        ("layers", Box12LayerPlan * 24),
        *_ptrs("embed_norm final_norm"),
        ("output_query", P),
        ("attn_queries", P * 23),
        ("mlp_queries", P * 24),
        ("cross_pass_queries_4", P * 12),
        ("unembed", Box12Projection),
        ("tbl_ptrs", P * 4),
        ("hidden_size", I),
        ("query_heads", I),
        ("sliding_window", I),
        ("loop_start", I),
        ("loop_end", I),
        ("loop_passes", I),
        ("num_layers", I),
        ("rms_norm_epsilon", F),
        ("query_key_clip", F),
        ("relative_clip", F),
        ("log_scaling_floor", F),
        ("log_scaling_alpha", F),
        ("route_scale", F),
        ("final_logit_cap", F),
        ("sk_b5c_b1", I),
        ("sk_gu_b1", I),
        ("sk_dn_b1", I),
    ]


class Box12VisitCachePlan(ct.Structure):
    _fields_ = [
        *_ptrs("k_bf16 v_bf16"),
        *_ptrs("k_i8 v_i8 kv_scales"),
        *_ptrs("k_pages v_pages"),
        *_ptrs("pk_k_rot pk_v_rot"),
        *_ptrs("conv_keys conv_values conv_attn_out conv_exp_out"),
        *_ptrs("cap_keys cap_values cap_attn_out cap_exp_out"),
        ("is_tq", I),
        ("is_int8_sliding", I),
    ]


class Box12CachePlan(ct.Structure):
    _fields_ = [
        ("visits", Box12VisitCachePlan * 48),
        ("page_table", P),
        ("slot_indices", P),
        ("ring_cap", I),
        ("max_seq_len", I),
        ("page_size", I),
        ("num_streams", I),
        ("max_pages_per_stream", I),
    ]


class Box12WorkspacePlan(ct.Structure):
    _fields_ = [
        ("embed_in", P),
        ("hidden", P),
        ("pre_hidden", P),
        ("prev_hidden", P),
        ("blocks", P * 12),
        ("prev_blocks", P * 6),
        *_ptrs("res_f32 dm_f32 msgs_f32"),
        *_ptrs("mg_cat mg_lr"),
        ("mg_out", P),
        *_ptrs("normed_bf16 q_buf k_buf v_buf rel_buf gate_buf"),
        *_ptrs("k_dyn v_dyn k_conv v_conv bias_tbl sinks"),
        *_ptrs("part_m part_l part_o"),
        *_ptrs("gated_buf att_out"),
        *_ptrs("router_scores router_keys"),
        ("exp_ids", P),
        ("route_w", P),
        ("dedup_plan", P),
        ("part_gu", P),
        ("act_bf16", P),
        ("part_dn", P),
        *_ptrs("exp_out final_normed"),
        *_ptrs("part_b5c logits"),
        *_ptrs("pos_i32 seq_len_i32"),
        ("max_batch", I), ("part_bs_cap", I),
    ]


class Box12DraftLayer(ct.Structure):
    _fields_ = [
        *_ptrs("input_norm post_attn_norm qkv_proj o_proj q_norm k_norm gu_proj down_proj"),
        *_ptrs("kv_k kv_v"),
        ("kv_cap", I),
        ("is_local", I),
    ]


class Box12DraftPlan(ct.Structure):
    _fields_ = [
        ("layers", Box12DraftLayer * 3),
        *_ptrs("anchor_emb embed_norm mask_embed final_norm"),
        *_ptrs("markov_dflare_norm markov_w_hf markov_rnn_bias markov_hidden_out_b"),
        *_ptrs("markov_w_sp markov_w1"),
        ("fold_words", P),
        ("fold_scales", P),
        *_ptrs("x_buf res_buf h_buf qkv_buf attn_buf gu_buf act_buf"),
        *_ptrs("last_taps_dev f_rnn_buf ctx_proj_buf rnn_state rnn_latent"),
        ("h_base_bf16", P),
        *_ptrs("base_logits arg_vals part_b5c"),
        *_ptrs("arg_ids pos_dev prev_tok_dev draft_out_dev"),
        ("unembed", Box12Projection),
        ("alpha", F * 4),
    ]


def bind(lib):
    u64 = ct.c_uint64
    lib.box12_check_plan_sizes.argtypes = [I] * 4
    plans = (Box12ModelPlan, Box12CachePlan, Box12WorkspacePlan, Box12DraftPlan)
    if not lib.box12_check_plan_sizes(*map(ct.sizeof, plans)):
        raise RuntimeError("Box12 plan ABI mismatch; rebuild libbox12_native")
    lib.box12_forward_48_visits_launch.argtypes = [
        ct.POINTER(Box12ModelPlan), ct.POINTER(Box12CachePlan), ct.POINTER(Box12WorkspacePlan),
        I, I, I, I, u64, I, u64,
    ]
    lib.box12_forward_48_visits_mma_launch.argtypes = [
        ct.POINTER(Box12ModelPlan), ct.POINTER(Box12CachePlan), ct.POINTER(Box12WorkspacePlan),
        I, I, I, I, u64, I, u64,
    ]
    lib.box12_forward_48_visits_probe_launch.argtypes = [
        ct.POINTER(Box12ModelPlan), ct.POINTER(Box12CachePlan), ct.POINTER(Box12WorkspacePlan),
        I, I, I, I, u64, u64, u64, u64, u64, u64,
    ]
    lib.box12_positions_launch.argtypes = [ct.POINTER(Box12WorkspacePlan), I, I, u64]
    lib.box12_dspark_draft_k_launch.argtypes = [ct.POINTER(Box12DraftPlan), I, u64]
    lib.box12_dspark_draft_prep_launch.argtypes = [ct.POINTER(Box12DraftPlan), I, u64]
    lib.box12_dspark_markov_step_logits_launch.argtypes = [ct.POINTER(Box12DraftPlan), I, F, u64]


def _projection(w):
    return Box12Projection(w.words_ptr, w.scales_ptr, w.rows, w.cols)


def _ptr(t):
    return t.data_ptr() if t is not None else None


def model_plan(engine):
    model, cfg = engine.w, engine.cfg
    if (cfg.num_layers, cfg.loop_end - cfg.loop_start, cfg.loop_passes) != (24, 12, 3):
        raise ValueError("Native Box12 requires 24 layers and a 3-pass 12-layer core")
    p = Box12ModelPlan()
    for name, typ in p._fields_:
        if typ in (I, F):
            setattr(p, name, getattr(engine if name.startswith("sk_") else cfg, name))
        elif typ is P:
            setattr(p, name, _ptr(getattr(model, name)))
    p.unembed = _projection(model.unembed)
    p.tbl_ptrs[:] = engine._tbl_ptrs
    for name in ("attn_queries", "mlp_queries", "cross_pass_queries_4"):
        getattr(p, name)[:] = [_ptr(t) for t in getattr(model, name)]
    for i, lw in enumerate(model.layers):
        l = p.layers[i]
        for name, typ in l._fields_:
            if typ is Box12Projection:
                setattr(l, name, _projection(getattr(lw, name)))
            elif typ is P and name != "tq_signs":
                setattr(l, name, _ptr(getattr(lw, name)))
        l.tq_signs = model.tq_signs[i].data_ptr()
        l.is_sliding = lw.is_sliding
        l.is_block_boundary = cfg.is_block_boundary(i)
        if lw.is_loop:
            for j, tag in enumerate(("attn", "k", "v", "mlp")):
                l.controllers[j][:] = [_ptr(t) for t in lw.controllers[tag]]
    return p


def workspace_plan(ws):
    p = Box12WorkspacePlan()
    for name, typ in p._fields_:
        if typ is I:
            setattr(p, name, getattr(ws, name))
        elif typ is P:
            setattr(p, name, _ptr(getattr(ws, name)))
        else:
            slots = getattr(ws, name)
            getattr(p, name)[:len(slots)] = [_ptr(t) for t in slots]
    return p


def draft_plan(d):
    p = Box12DraftPlan()
    p.embed_norm = d.eng.w.embed_norm.data_ptr()
    p.part_b5c = d.eng.ws.part_b5c.data_ptr()
    p.unembed = _projection(d.eng.w.unembed)
    p.alpha[:] = d.fuse_alpha[3]
    for name, typ in p._fields_:
        if typ is P and name not in ("embed_norm", "part_b5c"):
            setattr(p, name, _ptr(getattr(d, name)))
    for i, lw in enumerate(d.layers):
        l = p.layers[i]
        for name, typ in l._fields_:
            if typ is P and name not in ("kv_k", "kv_v"):
                setattr(l, name, _ptr(lw[name]))
        l.kv_k, l.kv_v = d.kv_k[i].data_ptr(), d.kv_v[i].data_ptr()
        l.kv_cap, l.is_local = d.kv_cap[i], lw["is_local"]
    return p


_HISTORIES = ("keys", "values", "attention_output", "expert_output")
_CAPTURE_KEYS = tuple((v, name) for v in range(48) for name in _HISTORIES)


def _base_cache_plan(cache):
    p = Box12CachePlan()
    p.page_table = cache.page_table.data_ptr()
    slots = getattr(cache, 'slot_indices', None)
    if slots is not None:
        if (slots.device != cache.page_table.device or slots.dtype != torch.int32
                or slots.shape != (cache.num_streams,) or not slots.is_contiguous()):
            raise ValueError('expected one contiguous int32 physical slot per logical row')
        p.slot_indices = slots.data_ptr()
    p.num_streams, p.max_pages_per_stream = cache.num_streams, cache.max_pages
    p.ring_cap, p.max_seq_len, p.page_size = cache.ring_cap, cache.max_seq_len, cache.page_size
    for i, state in enumerate(cache.visits):
        v = p.visits[i]
        for name in ("k_bf16", "v_bf16", "k_i8", "v_i8", "kv_scales", "k_pages", "v_pages", "pk_k_rot", "pk_v_rot"):
            setattr(v, name, _ptr(getattr(state, name, None)))
        v.conv_keys, v.conv_values, v.conv_attn_out, v.conv_exp_out = (
            state.conv[name].data_ptr() for name in _HISTORIES
        )
        v.is_tq = not state.is_sliding and state.kv_mode == "tq"
        v.is_int8_sliding = int(state.is_sliding and getattr(state, "sliding_kv_mode", "bf16") == "int8")
    return p


def cache_plan(cache, capture_dict=None, batch=1):
    if cache.num_streams > 1 and (batch != cache.num_streams or capture_dict is not None):
        raise ValueError("Multi-stream decode needs one token per stream and no conv capture")
    # Cache storage never moves on reset/rollback, but an opt-in growable SharedTQPagePool can
    # reallocate k_pages/v_pages and bump pool_generation; rebuild the base descriptor when it does.
    pool = getattr(cache, "_page_pool", None)
    pool_gen = getattr(pool, "pool_generation", 0) if pool is not None else 0
    if not hasattr(cache, "_native_plan") or getattr(cache, "_native_plan_pool_gen", None) != pool_gen:
        p_base = _base_cache_plan(cache)
        p_base._plan_cache_id = id(cache)
        p_base._plan_pool_gen = pool_gen
        p_base._plan_capture_dict = None
        p_base._plan_capture_batch = 1
        p_base._plan_capture_addresses = None
        cache._native_plan = p_base
        cache._native_plan_pool_gen = pool_gen
        cache._native_capture = None
    if capture_dict is None:
        return cache._native_plan

    # A caller can replace, resize or clear entries in a regular dict in place.
    # Compare addresses in visit order, not dict id or insertion order. Keep just
    # the most recent capture variant alongside the ordinary decode plan.
    addresses = []
    device = cache.page_table.device
    for key in _CAPTURE_KEYS:
        buf = capture_dict.get(key)
        width = cache.config.hidden_size if key[1] in ("attention_output", "expert_output") else 1024
        if (buf is None or buf.ndim != 2 or buf.size(0) < batch + 3 or buf.size(1) != width
                or buf.dtype != torch.float32 or buf.device != device or not buf.is_contiguous()):
            buf = torch.empty((batch + 3, width), dtype=torch.float32, device=device)
            capture_dict[key] = buf
        addresses.append(buf.data_ptr())
    if (
        cache._native_capture is not None
        and cache._native_capture[0] == addresses
        and getattr(cache._native_capture[1], "_plan_capture_dict", None) is capture_dict
    ):
        p_cached = cache._native_capture[1]
        p_cached._plan_capture_batch = max(getattr(p_cached, "_plan_capture_batch", 1), batch)
        return p_cached
    p = Box12CachePlan.from_buffer_copy(cache._native_plan)
    for i, v in enumerate(p.visits):
        v.cap_keys, v.cap_values, v.cap_attn_out, v.cap_exp_out = addresses[4 * i:4 * i + 4]
    p._plan_cache_id = id(cache)
    p._plan_pool_gen = pool_gen
    p._plan_capture_dict = capture_dict
    p._plan_capture_batch = batch
    p._plan_capture_addresses = tuple(addresses)
    cache._native_capture = addresses, p
    return p


def is_plan_stale(cache, prepared_plan, capture_dict=None, batch: int = 1) -> bool:
    """True if `prepared_plan` is missing or invalidated by cache, pool, batch-width, or capture-buffer changes."""
    if prepared_plan is None:
        return True
    if cache.num_streams > 1 and (
        batch != cache.num_streams
        or capture_dict is not None
        or getattr(prepared_plan, "_plan_capture_dict", None) is not None
    ):
        # Force resolve_cache_plan through cache_plan() so its multi-stream ValueError guard is never bypassed.
        return True
    pool = getattr(cache, "_page_pool", None)
    pool_gen = getattr(pool, "pool_generation", 0) if pool is not None else 0
    stamped_id = getattr(prepared_plan, "_plan_cache_id", None)
    stamped_gen = getattr(prepared_plan, "_plan_pool_gen", None)
    if stamped_id is None and stamped_gen is None:
        # Unstamped hand-constructed plans cannot prove capture-buffer validity and remain valid
        # only for non-capture execution while the pool has never grown.
        return pool_gen > 0 or capture_dict is not None
    if stamped_id != id(cache) or stamped_gen != pool_gen:
        return True
    if capture_dict is not None and getattr(prepared_plan, "_plan_capture_dict", None) is not capture_dict:
        return True
    eff_cap = capture_dict if capture_dict is not None else getattr(prepared_plan, "_plan_capture_dict", None)
    if eff_cap is not None:
        expected_addrs = getattr(prepared_plan, "_plan_capture_addresses", None)
        if expected_addrs is None or len(expected_addrs) != len(_CAPTURE_KEYS):
            return True
        device = cache.page_table.device
        h_dim = cache.config.hidden_size
        min_rows = batch + 3
        for key, expected_addr in zip(_CAPTURE_KEYS, expected_addrs):
            buf = eff_cap.get(key)
            width = h_dim if key[1] in ("attention_output", "expert_output") else 1024
            if (
                buf is None
                or buf.ndim != 2
                or buf.size(0) < min_rows
                or buf.size(1) != width
                or buf.dtype != torch.float32
                or buf.device != device
                or not buf.is_contiguous()
                or buf.data_ptr() != expected_addr
            ):
                return True
    return False


def resolve_cache_plan(cache, prepared_plan=None, capture_dict=None, batch=1):
    """Return `prepared_plan` if it still matches `cache`, `pool_generation`, `batch`, and capture buffers."""
    if not is_plan_stale(cache, prepared_plan, capture_dict=capture_dict, batch=batch):
        return prepared_plan
    if prepared_plan is not None and capture_dict is None:
        capture_dict = getattr(prepared_plan, "_plan_capture_dict", None)
        batch = max(batch, getattr(prepared_plan, "_plan_capture_batch", batch))
    return cache_plan(cache, capture_dict, batch)

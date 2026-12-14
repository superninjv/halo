# SPDX-License-Identifier: Apache-2.0
"""Flat-Arena Box-12 Trellis + Healed b5c Checkpoint Loader.

Two-pass (`reserve` -> `commit`) loader into ONE contiguous 256B-aligned `ByteArena`:
  - Verifies `table_sha256` metadata on every Box-12 expert file (`b2/b3/b4/b5`).
  - Packs all 291 `b5c` matrices (`6/layer * 24 + unembed`) from `int8` -> 5-bit `uint8` (`5.0 bpw`).
  - Packs all 152 Box-12 expert files into plane-major `Box12BucketView` + zero-sync `[128]`
    device-LUT `MixedBox12Part` descriptors per layer.
  - Applies all `.raw` healed overrides (controllers, sconv, attn_res, cross-pass queries) and
    loads `turboquant_kv.signs [24, 128]`.
  - Keeps `embed.weight` (`0.926 GB` BF16) in host RAM so VRAM weight footprint stays <= 9.45 GB.
"""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass, field
from pathlib import Path

import torch
from safetensors import safe_open

from .arena import Box12BucketView, Box12ModelArena, ByteArena, DenseB5CView
from .config import Inkling2Config
from .kernels.dense_b5c import pack_b5c_int8
from .kernels.trellis_moe import MixedBox12Part, build_mixed_box12_part


def _read_st_header(path: Path) -> dict:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def _sha256_table_bytes(path: Path) -> str:
    with safe_open(path, framework="pt", device="cpu") as tf:
        t = tf.get_tensor("table").contiguous()
    return hashlib.sha256(t.numpy().tobytes()).hexdigest()


@dataclass
class LayerRuntimeWeights:
    layer_idx: int
    is_sliding: bool
    is_loop: bool
    wq_du: DenseB5CView
    wk_dv: DenseB5CView
    wv_dv: DenseB5CView
    wr_du: DenseB5CView
    gate_attn: DenseB5CView
    wo_ud: DenseB5CView
    attn_sink_proj: torch.Tensor
    q_l2_clip_scale: torch.Tensor
    rel_l2_clip_scale: torch.Tensor
    rel_logits_proj: torch.Tensor
    attn_sconv: torch.Tensor
    mlp_sconv: torch.Tensor
    mlp_norm: torch.Tensor
    router_weight: torch.Tensor
    router_bias: torch.Tensor
    attn_norm: torch.Tensor | None = None
    q_input_norm: torch.Tensor | None = None
    k_input_norm: torch.Tensor | None = None
    v_input_norm: torch.Tensor | None = None
    k_sconv_weight: torch.Tensor | None = None
    v_sconv_weight: torch.Tensor | None = None
    k_sconv_static_w: torch.Tensor | None = None
    k_sconv_weight_proj: torch.Tensor | None = None
    v_sconv_static_w: torch.Tensor | None = None
    v_sconv_weight_proj: torch.Tensor | None = None
    controllers: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    moe_gu: MixedBox12Part | None = None
    moe_dn: MixedBox12Part | None = None


@dataclass
class LoadedBox12Model:
    config: Inkling2Config
    model_arena: Box12ModelArena
    layers: list[LayerRuntimeWeights]
    unembed: DenseB5CView
    embed_weight_host: torch.Tensor
    embed_norm: torch.Tensor
    final_norm: torch.Tensor
    attn_queries: list[torch.Tensor]
    mlp_queries: list[torch.Tensor]
    output_query: torch.Tensor
    cross_pass_queries: torch.Tensor
    cross_pass_kv_queries: torch.Tensor
    tq_signs: torch.Tensor
    trellis_tables: dict[int, torch.Tensor]

    @property
    def vram_weight_bytes(self) -> int:
        return self.model_arena.vram_weight_bytes


def _detect_fit_tag_and_dense(fit_dir: Path, dense_file: str | None, fit_tag: str | None) -> tuple[str, Path]:
    if fit_tag is None:
        cands = sorted(fit_dir.glob("layer0.down.fit-*.b*.safetensors"))
        if not cands:
            raise FileNotFoundError(f"No Box-12 expert files found in {fit_dir}")
        fit_tag = cands[0].name.split(".fit-")[1].rsplit(".b", 1)[0]
    if dense_file is not None:
        dp = Path(dense_file)
        if not dp.is_absolute():
            dp = fit_dir / dp
    else:
        healed = fit_dir / "dense.fit-attn-b5c-out-b5c-healed.safetensors"
        plain = fit_dir / "dense.fit-attn-b5c-out-b5c.safetensors"
        dp = healed if healed.exists() else plain
    if not dp.exists():
        raise FileNotFoundError(f"Dense file not found: {dp}")
    return fit_tag, dp


def _st_dtype(name: str) -> torch.dtype:
    return {
        "F32": torch.float32,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "I8": torch.int8,
        "U8": torch.uint8,
        "I32": torch.int32,
    }[name]


def load_box12_checkpoint(
    base_dir: Path | str,
    fit_dir: Path | str,
    *,
    device: str | torch.device = "cuda",
    fit_tag: str | None = None,
    dense_file: str | None = None,
    tq_signs_path: Path | str | None = None,
    verify_table_sha: bool = True,
) -> LoadedBox12Model:
    """Two-pass flat-arena load of Box-12 Trellis + healed b5c Inkling-2-Mini (<= 9.45 GB VRAM)."""
    base_dir = Path(base_dir)
    fit_dir = Path(fit_dir)
    dev = torch.device(device)
    cfg = Inkling2Config.from_json_file(base_dir / "config.json")
    fit_tag, dense_path = _detect_fit_tag_and_dense(fit_dir, dense_file, fit_tag)
    base_st_path = base_dir / "model-00001-of-00001.safetensors"

    base_hdr = _read_st_header(base_st_path)
    dense_hdr = _read_st_header(dense_path)

    # 1. Verify & inspect tables and expert headers (Pass 1: reserve exact 256B-aligned slices)
    arena = ByteArena(device=dev)
    table_shas: dict[int, str] = {}
    for b in (2, 3, 4, 5):
        tp = fit_dir / f"trellis-table-{b}bit.safetensors"
        if verify_table_sha:
            table_shas[b] = _sha256_table_bytes(tp)
        thdr = _read_st_header(tp)
        tshape = thdr["table"]["shape"]
        arena.reserve(f"table.b{b}", (tshape[0] * tshape[1],), torch.float32)

    expert_plan: dict[tuple[int, str], list[tuple[int, Path, int, int, int]]] = {}
    for layer_idx in range(cfg.num_layers):
        for proj in ("gate-up", "down"):
            plist = []
            for b in (2, 3, 4, 5):
                ep = fit_dir / f"layer{layer_idx}.{proj}.fit-{fit_tag}.b{b}.safetensors"
                if not ep.exists():
                    continue
                ehdr = _read_st_header(ep)
                if verify_table_sha:
                    tsha = ehdr.get("__metadata__", {}).get("table_sha256", "")
                    if not tsha or tsha != table_shas[b]:
                        raise ValueError(f"table_sha256 missing or mismatch in {ep.name}: {tsha!r} != {table_shas[b]!r}")
                eb, n_out = ehdr["start_state"]["shape"]
                c_bytes = ehdr["plane.0"]["shape"][2]
                prefix = f"exp.L{layer_idx}.{proj}.b{b}"
                arena.reserve(f"{prefix}.experts", (eb,), torch.int32)
                arena.reserve(f"{prefix}.start_state", (eb, n_out), torch.uint8)
                arena.reserve(f"{prefix}.planes", (b, eb, n_out, c_bytes), torch.uint8)
                arena.reserve(f"{prefix}.scale", (eb,), torch.float32)
                plist.append((b, ep, eb, n_out, c_bytes))
            expert_plan[(layer_idx, proj)] = plist

    # Plan all b5c dense matrices
    b5c_names: list[str] = ["unembed.weight"]
    for layer_idx in range(cfg.num_layers):
        for sub in ("wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "wo_ud"):
            b5c_names.append(f"layers.{layer_idx}.attn.{sub}.weight")
    b5c_shapes: dict[str, tuple[int, int]] = {}
    for name in b5c_names:
        r, c = dense_hdr[f"{name}.numbers"]["shape"]
        b5c_shapes[name] = (r, c)
        arena.reserve(f"b5c.{name}.packed", (r, (c // 8) * 5), torch.uint8)
        arena.reserve(f"b5c.{name}.scales", (r, c // 32), torch.float16)

    # Plan all small/raw parameters
    raw_specs: list[tuple[str, torch.dtype | None]] = [
        ("embed_norm.weight", None),
        ("norm.weight", None),
        ("attn_res.output_query", torch.float32),
        ("middle_cycle_cross_pass_queries", torch.float32),
        ("middle_cycle_cross_pass_kv_queries", torch.float32),
    ]
    for i in range(cfg.num_layers - 1):
        raw_specs.append((f"attn_res.attn_queries.{i}", torch.float32))
    for i in range(cfg.num_layers):
        raw_specs.append((f"attn_res.mlp_queries.{i}", torch.float32))
    for layer_idx in range(cfg.num_layers):
        p = f"layers.{layer_idx}."
        raw_specs.extend([
            (f"{p}attn.attn_sink_proj.weight", None),
            (f"{p}attn.q_l2_clip.scale", None),
            (f"{p}attn.rel_l2_clip.scale", None),
            (f"{p}attn.rel_logits_proj.proj", None),
            (f"{p}attn_sconv.weight", torch.float32),
            (f"{p}mlp_sconv.weight", torch.float32),
            (f"{p}mlp_norm.weight", None),
            (f"{p}mlp.gate.weight", None),
            (f"{p}mlp.gate.bias", torch.float32),
        ])
        if cfg.is_sliding(layer_idx):
            raw_specs.extend([
                (f"{p}attn_norm.weight", None),
                (f"{p}attn.k_sconv.weight", torch.float32),
                (f"{p}attn.v_sconv.weight", torch.float32),
            ])
        else:
            raw_specs.extend([
                (f"{p}q_input_norm.weight", None),
                (f"{p}k_input_norm.weight", None),
                (f"{p}v_input_norm.weight", None),
                (f"{p}attn.k_sconv.static_w", None),
                (f"{p}attn.k_sconv.weight_proj", None),
                (f"{p}attn.v_sconv.static_w", None),
                (f"{p}attn.v_sconv.weight_proj", None),
            ])
        if cfg.is_loop_layer(layer_idx):
            for tag in ("attn", "k", "v", "mlp"):
                for part in ("down_weight", "forget_weight", "gain_weight"):
                    raw_specs.append((f"{p}controllers.{tag}.{part}", torch.bfloat16))

    for llm_key, forced_dt in raw_specs:
        raw_k = llm_key + ".raw"
        meta = dense_hdr[raw_k] if raw_k in dense_hdr else base_hdr["model.llm." + llm_key]
        dt = forced_dt if forced_dt is not None else _st_dtype(meta["dtype"])
        arena.reserve(f"raw.{llm_key}", tuple(meta["shape"]), dt)

    arena.reserve("tq_signs", (cfg.num_layers, cfg.head_size), torch.float32)

    # Pass 2: Commit ONE flat contiguous VRAM slab and populate in place!
    arena.commit(zero=False)

    tables: dict[int, torch.Tensor] = {}
    for b in (2, 3, 4, 5):
        with safe_open(fit_dir / f"trellis-table-{b}bit.safetensors", framework="pt", device="cpu") as tf:
            dst = arena.view(f"table.b{b}")
            dst.copy_(tf.get_tensor("table").float().reshape(-1), non_blocking=True)
            tables[b] = dst

    expert_buckets: dict[tuple[int, str], list[Box12BucketView]] = {}
    for (layer_idx, proj), plist in expert_plan.items():
        bviews: list[Box12BucketView] = []
        for b, ep, eb, n_out, c_bytes in plist:
            prefix = f"exp.L{layer_idx}.{proj}.b{b}"
            v_exp = arena.view(f"{prefix}.experts")
            v_st = arena.view(f"{prefix}.start_state")
            v_pl = arena.view(f"{prefix}.planes")
            v_sc = arena.view(f"{prefix}.scale")
            with safe_open(ep, framework="pt", device="cpu") as ef:
                v_exp.copy_(ef.get_tensor("experts").to(torch.int32), non_blocking=True)
                v_st.copy_(ef.get_tensor("start_state"), non_blocking=True)
                for pi in range(b):
                    v_pl[pi].copy_(ef.get_tensor(f"plane.{pi}"), non_blocking=True)
                v_sc.copy_(ef.get_tensor("scale").float(), non_blocking=True)
            bviews.append(Box12BucketView(bits=b, experts=v_exp, start_state=v_st, planes=v_pl, scale=v_sc))
        seen_e: set[int] = set()
        for bv in bviews:
            for eid in bv.experts.tolist():
                if eid < 0 or eid >= cfg.experts or eid in seen_e:
                    raise ValueError(f"Invalid/duplicate expert id {eid} in L{layer_idx}.{proj}")
                seen_e.add(eid)
        if len(seen_e) != cfg.experts:
            raise ValueError(f"Incomplete expert coverage in L{layer_idx}.{proj}: {len(seen_e)}/{cfg.experts}")
        expert_buckets[(layer_idx, proj)] = bviews

    dense_b5c: dict[str, DenseB5CView] = {}
    raw_tensors: dict[str, torch.Tensor] = {}
    with safe_open(base_st_path, framework="pt", device="cpu") as bf, safe_open(dense_path, framework="pt", device="cpu") as df:
        df_keys = set(df.keys())

        embed_weight_host = bf.get_tensor("model.llm.embed.weight").contiguous()
        if dev.type == "cuda":
            try:
                embed_weight_host = embed_weight_host.pin_memory()
            except RuntimeError:
                pass

        for name in b5c_names:
            r, c = b5c_shapes[name]
            packed_cpu = pack_b5c_int8(df.get_tensor(f"{name}.numbers"))
            scales_cpu = df.get_tensor(f"{name}.scales").to(torch.float16)
            vp = arena.view(f"b5c.{name}.packed")
            vs = arena.view(f"b5c.{name}.scales")
            vp.copy_(packed_cpu, non_blocking=True)
            vs.copy_(scales_cpu, non_blocking=True)
            dense_b5c[name] = DenseB5CView(packed=vp, scales=vs, rows=r, cols=c)

        for llm_key, forced_dt in raw_specs:
            raw_k = llm_key + ".raw"
            t = df.get_tensor(raw_k) if raw_k in df_keys else bf.get_tensor("model.llm." + llm_key)
            if forced_dt is not None and t.dtype != forced_dt:
                t = t.to(forced_dt)
            dst = arena.view(f"raw.{llm_key}")
            dst.copy_(t.contiguous(), non_blocking=True)
            raw_tensors[llm_key] = dst

        if "turboquant_kv.signs" in df_keys:
            signs_cpu = df.get_tensor("turboquant_kv.signs").float()
        elif tq_signs_path is not None:
            with safe_open(Path(tq_signs_path), framework="pt", device="cpu") as sf:
                signs_cpu = sf.get_tensor("turboquant_kv.signs").float()
        else:
            raise FileNotFoundError("turboquant_kv.signs missing from dense file and no tq_signs_path given")
        tq_signs = arena.view("tq_signs")
        tq_signs.copy_(signs_cpu.contiguous(), non_blocking=True)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

    model_arena = Box12ModelArena(
        arena=arena,
        tables=tables,
        expert_buckets=expert_buckets,
        dense_b5c=dense_b5c,
        raw_tensors=raw_tensors,
        host_embed=embed_weight_host,
        tq_signs=tq_signs,
        metadata={"fit_dir": str(fit_dir), "dense_file": dense_path.name, "fit_tag": fit_tag},
    )

    layers: list[LayerRuntimeWeights] = []
    for layer_idx in range(cfg.num_layers):
        p = f"layers.{layer_idx}."
        is_sl = cfg.is_sliding(layer_idx)
        is_lp = cfg.is_loop_layer(layer_idx)
        lw = LayerRuntimeWeights(
            layer_idx=layer_idx,
            is_sliding=is_sl,
            is_loop=is_lp,
            wq_du=dense_b5c[f"{p}attn.wq_du.weight"],
            wk_dv=dense_b5c[f"{p}attn.wk_dv.weight"],
            wv_dv=dense_b5c[f"{p}attn.wv_dv.weight"],
            wr_du=dense_b5c[f"{p}attn.wr_du.weight"],
            gate_attn=dense_b5c[f"{p}attn.gate_attn.weight"],
            wo_ud=dense_b5c[f"{p}attn.wo_ud.weight"],
            attn_sink_proj=raw_tensors[f"{p}attn.attn_sink_proj.weight"],
            q_l2_clip_scale=raw_tensors[f"{p}attn.q_l2_clip.scale"],
            rel_l2_clip_scale=raw_tensors[f"{p}attn.rel_l2_clip.scale"],
            rel_logits_proj=raw_tensors[f"{p}attn.rel_logits_proj.proj"],
            attn_sconv=raw_tensors[f"{p}attn_sconv.weight"],
            mlp_sconv=raw_tensors[f"{p}mlp_sconv.weight"],
            mlp_norm=raw_tensors[f"{p}mlp_norm.weight"],
            router_weight=raw_tensors[f"{p}mlp.gate.weight"],
            router_bias=raw_tensors[f"{p}mlp.gate.bias"],
            moe_gu=build_mixed_box12_part(expert_buckets[(layer_idx, "gate-up")], num_global_experts=cfg.experts),
            moe_dn=build_mixed_box12_part(expert_buckets[(layer_idx, "down")], num_global_experts=cfg.experts),
        )
        if is_sl:
            lw.attn_norm = raw_tensors[f"{p}attn_norm.weight"]
            lw.k_sconv_weight = raw_tensors[f"{p}attn.k_sconv.weight"]
            lw.v_sconv_weight = raw_tensors[f"{p}attn.v_sconv.weight"]
        else:
            lw.q_input_norm = raw_tensors[f"{p}q_input_norm.weight"]
            lw.k_input_norm = raw_tensors[f"{p}k_input_norm.weight"]
            lw.v_input_norm = raw_tensors[f"{p}v_input_norm.weight"]
            lw.k_sconv_static_w = raw_tensors[f"{p}attn.k_sconv.static_w"]
            lw.k_sconv_weight_proj = raw_tensors[f"{p}attn.k_sconv.weight_proj"]
            lw.v_sconv_static_w = raw_tensors[f"{p}attn.v_sconv.static_w"]
            lw.v_sconv_weight_proj = raw_tensors[f"{p}attn.v_sconv.weight_proj"]
        if is_lp:
            for tag in ("attn", "k", "v", "mlp"):
                lw.controllers[tag] = (
                    raw_tensors[f"{p}controllers.{tag}.down_weight"],
                    raw_tensors[f"{p}controllers.{tag}.forget_weight"],
                    raw_tensors[f"{p}controllers.{tag}.gain_weight"],
                )
        layers.append(lw)

    return LoadedBox12Model(
        config=cfg,
        model_arena=model_arena,
        layers=layers,
        unembed=dense_b5c["unembed.weight"],
        embed_weight_host=embed_weight_host,
        embed_norm=raw_tensors["embed_norm.weight"],
        final_norm=raw_tensors["norm.weight"],
        attn_queries=[raw_tensors[f"attn_res.attn_queries.{i}"] for i in range(cfg.num_layers - 1)],
        mlp_queries=[raw_tensors[f"attn_res.mlp_queries.{i}"] for i in range(cfg.num_layers)],
        output_query=raw_tensors["attn_res.output_query"],
        cross_pass_queries=raw_tensors["middle_cycle_cross_pass_queries"],
        cross_pass_kv_queries=raw_tensors["middle_cycle_cross_pass_kv_queries"],
        tq_signs=tq_signs,
        trellis_tables=tables,
    )

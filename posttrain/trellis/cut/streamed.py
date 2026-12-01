# SPDX-License-Identifier: FSL-1.1-ALv2
"""Streamed and resident checkpoint loaders with per-layer quantization hooks (`Cut`)."""

from __future__ import annotations

import os
import time
from pathlib import Path

import torch
from safetensors import safe_open

from reference import expert_formats
from reference.config import read_text_config
from reference.model import CHECKPOINT_FILE, TEXT_PREFIX, ExpertLayer, Model, VisitCache

CHECKPOINT_ENVIRONMENT = "INKLING_WEIGHTS_DIRECTORY_HERE"
CARD_MEMORY_ENVIRONMENT = "INKLING_CARD_MEMORY_GB"
DEFAULT_CARD_MEMORY_GB = 13.0
HOST_TABLES = ("embed.weight", "unembed.weight")
EXPERT_MARKER = ".mlp.experts."
UNPACK_EXPERTS_CHUNK = 16


def cap_card_memory() -> None:
    if torch.cuda.is_available():
        cap_bytes = float(os.environ.get(CARD_MEMORY_ENVIRONMENT, DEFAULT_CARD_MEMORY_GB)) * 1e9
        tot = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, cap_bytes / tot))


def checkpoint_directory() -> Path:
    val = os.environ.get(CHECKPOINT_ENVIRONMENT)
    if not val:
        raise SystemExit(f"set {CHECKPOINT_ENVIRONMENT} to the Inkling-2-Mini checkpoint directory")
    return Path(val)


class Cut:
    def experts(self, layer: int, gate_up: torch.Tensor, down: torch.Tensor) -> None:
        pass

    def dense(self, name: str, weight: torch.Tensor) -> torch.Tensor:
        return weight


def _unpack_batch(expert_layer: ExpertLayer, name: str, start: int, end: int) -> torch.Tensor:
    codes = expert_layer.packed[f"{name}_weight"][start:end]
    scales = expert_layer.packed[f"{name}_weight_scale"][start:end]
    cnt, nrows = codes.shape[0], codes.shape[1]
    if expert_layer.weight_format == "nvfp4":
        fac = expert_layer.expert_factors[name][start:end].view(cnt, 1, 1, 1)
        vals = expert_layer.byte_table[codes.to(torch.int64)].view(cnt, nrows, -1, expert_formats.NVFP4_BLOCK)
        return (vals * scales.float().unsqueeze(-1) * fac).reshape(cnt, nrows, -1)
    blks = codes.float().view(*scales.shape, expert_formats.MXFP8_BLOCK)
    sc = torch.exp2(scales.float() - float(expert_formats.MXFP8_EXPONENT_BIAS))
    return (blks * sc.unsqueeze(-1)).reshape(cnt, nrows, -1)


class UnpackedLayer(ExpertLayer):
    def __init__(self, layer: int, packed: dict[str, torch.Tensor], byte_table: torch.Tensor, cut: Cut):
        super().__init__(packed, byte_table)
        n_exp = packed["w13_weight"].shape[0]
        g0, d0 = self.unpack("w13", 0), self.unpack("w2", 0)
        gate_up = g0.new_empty((n_exp, *g0.shape))
        down = d0.new_empty((n_exp, *d0.shape))
        for i0 in range(0, n_exp, UNPACK_EXPERTS_CHUNK):
            i1 = min(i0 + UNPACK_EXPERTS_CHUNK, n_exp)
            gate_up[i0:i1] = _unpack_batch(self, "w13", i0, i1)
            down[i0:i1] = _unpack_batch(self, "w2", i0, i1)
        self.packed = None
        cut.experts(layer, gate_up, down)
        nrows, ncols = gate_up.shape[1], gate_up.shape[2]
        for i0 in range(0, n_exp, UNPACK_EXPERTS_CHUNK):
            i1 = min(i0 + UNPACK_EXPERTS_CHUNK, n_exp)
            gate_up[i0:i1] = (
                gate_up[i0:i1].view(i1 - i0, nrows // 2, 2, ncols).transpose(1, 2).reshape(i1 - i0, nrows, ncols)
            )
        self.gate_up = gate_up
        self.down = down

    def matrices(self, expert: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.gate_up[expert], self.down[expert]


class StreamedExperts:
    def __init__(self, directory: Path, device: torch.device | str, cut: Cut):
        cap_card_memory()
        self.path = directory / CHECKPOINT_FILE
        with safe_open(self.path, framework="pt", device="cpu") as f:
            self.names = [k for k in f.keys() if EXPERT_MARKER in k]
        self.device = device
        self.cut = cut
        self.byte_table = expert_formats.nvfp4_byte_table(device)
        self.loaded_index: int | None = None
        self.loaded: UnpackedLayer | None = None
        self.load_seconds = 0.0

    def load(self, layer: int) -> None:
        if self.loaded_index == layer:
            return
        t0 = time.time()
        self.loaded = self.loaded_index = None
        torch.cuda.empty_cache()
        pref = f"{TEXT_PREFIX}layers.{layer}{EXPERT_MARKER}"
        with safe_open(self.path, framework="pt", device="cpu") as f:
            packed = {k[len(pref) :]: f.get_tensor(k).to(self.device) for k in self.names if k.startswith(pref)}
        self.loaded = UnpackedLayer(layer, packed, self.byte_table, self.cut)
        self.loaded_index = layer
        torch.cuda.synchronize()
        self.load_seconds += time.time() - t0

    def drop(self) -> None:
        self.loaded = self.loaded_index = None
        torch.cuda.empty_cache()

    def __getitem__(self, layer: int) -> UnpackedLayer:
        if layer != self.loaded_index:
            raise RuntimeError(f"requested layer {layer} while layer {self.loaded_index} is resident")
        return self.loaded


class HalfLayer:
    def __init__(self, gate_up: torch.Tensor, down: torch.Tensor):
        self.gate_up = gate_up
        self.down = down

    def matrices(self, expert: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.gate_up[expert], self.down[expert]


class ResidentExperts:
    def __init__(self, directory: Path, device: torch.device | str, cut: Cut, layers: int):
        cap_card_memory()
        self.device = torch.device(device)
        self.layers: list[HalfLayer | None] = []
        self.cpu_layers: dict[int, HalfLayer] = {}
        self.scratch: HalfLayer | None = None
        self.scratch_layer: int | None = None
        self.load_seconds = 0.0
        # On 40 GB cards (e.g., Colab A100-40GB), all 24 BF16 layers (48.9 GB) exceed VRAM:
        # keep the 12 3x-looped middle layers (6..17, 24.5 GB) resident in GPU HBM and hold the
        # 12 single-visit outer layers (0..5, 18..23) in pinned host RAM, streaming into 1 scratch slot.
        tot_gb = (
            torch.cuda.get_device_properties(self.device).total_memory / 1e9
            if self.device.type == "cuda"
            else 1e9
        )
        gpu_set = set(range(6, min(18, layers))) if tot_gb < 56.0 else set(range(layers))

        def _store(layer: int, gu_bf: torch.Tensor, dn_bf: torch.Tensor) -> None:
            if layer in gpu_set:
                self.layers.append(HalfLayer(gu_bf, dn_bf))
            else:
                if self.scratch is None:
                    self.scratch = HalfLayer(
                        torch.empty_like(gu_bf, device=self.device),
                        torch.empty_like(dn_bf, device=self.device),
                    )
                self.cpu_layers[layer] = HalfLayer(
                    gu_bf.to("cpu", non_blocking=False).pin_memory(),
                    dn_bf.to("cpu", non_blocking=False).pin_memory(),
                )
                self.layers.append(None)

        if type(cut) is Cut:
            t0 = time.time()
            path = directory / CHECKPOINT_FILE
            bt = expert_formats.nvfp4_byte_table(device)
            with safe_open(path, framework="pt", device="cpu") as f:
                names = [k for k in f.keys() if EXPERT_MARKER in k]
            for layer in range(layers):
                pref = f"{TEXT_PREFIX}layers.{layer}{EXPERT_MARKER}"
                with safe_open(path, framework="pt", device="cpu") as f:
                    packed = {k[len(pref) :]: f.get_tensor(k).to(device) for k in names if k.startswith(pref)}
                el = ExpertLayer(packed, bt)
                n_exp = packed["w13_weight"].shape[0]
                g0, d0 = el.unpack("w13", 0), el.unpack("w2", 0)
                nrows, ncols = g0.shape
                gu_bf = torch.empty((n_exp, nrows, ncols), dtype=torch.bfloat16, device=device)
                dn_bf = torch.empty((n_exp, *d0.shape), dtype=torch.bfloat16, device=device)
                del g0, d0
                for i0 in range(0, n_exp, UNPACK_EXPERTS_CHUNK):
                    i1 = min(i0 + UNPACK_EXPERTS_CHUNK, n_exp)
                    gu = _unpack_batch(el, "w13", i0, i1)
                    gu = gu.view(i1 - i0, nrows // 2, 2, ncols).transpose(1, 2).reshape(i1 - i0, nrows, ncols)
                    gu_bf[i0:i1] = gu.to(torch.bfloat16)
                    dn_bf[i0:i1] = _unpack_batch(el, "w2", i0, i1).to(torch.bfloat16)
                _store(layer, gu_bf, dn_bf)
                del packed, el, gu_bf, dn_bf
                if layer not in gpu_set:
                    torch.cuda.empty_cache()
            torch.cuda.synchronize()
            self.load_seconds = time.time() - t0
        else:
            st = StreamedExperts(directory, device, cut)
            # Decode all layers to pinned CPU BF16 first when VRAM < 56 GB so FP32 decode scratch
            # never competes with the 24.5 GB resident loop layers (6..17) on 40 GB cards!
            stage_on_cpu = tot_gb < 56.0
            staged: list[tuple[torch.Tensor, torch.Tensor]] = []
            for layer in range(layers):
                st.load(layer)
                gu_bf = st.loaded.gate_up.to(torch.bfloat16)
                dn_bf = st.loaded.down.to(torch.bfloat16)
                st.drop()
                if stage_on_cpu:
                    staged.append((gu_bf.to("cpu").pin_memory(), dn_bf.to("cpu").pin_memory()))
                else:
                    _store(layer, gu_bf, dn_bf)
                del gu_bf, dn_bf
                if stage_on_cpu or layer not in gpu_set:
                    torch.cuda.empty_cache()
            if stage_on_cpu:
                for layer, (gu_cpu, dn_cpu) in enumerate(staged):
                    if layer in gpu_set:
                        self.layers.append(
                            HalfLayer(gu_cpu.to(self.device, non_blocking=False), dn_cpu.to(self.device, non_blocking=False))
                        )
                    else:
                        if self.scratch is None:
                            self.scratch = HalfLayer(
                                torch.empty_like(gu_cpu, device=self.device),
                                torch.empty_like(dn_cpu, device=self.device),
                            )
                        self.cpu_layers[layer] = HalfLayer(gu_cpu, dn_cpu)
                        self.layers.append(None)
                del staged
                torch.cuda.synchronize()
            self.load_seconds = st.load_seconds

    def load(self, layer: int) -> None:
        if self.layers[layer] is not None or self.scratch_layer == layer:
            return
        cpu_l = self.cpu_layers[layer]
        assert self.scratch is not None
        self.scratch.gate_up.copy_(cpu_l.gate_up, non_blocking=True)
        self.scratch.down.copy_(cpu_l.down, non_blocking=True)
        self.scratch_layer = layer

    def drop(self) -> None:
        self.layers.clear()
        self.cpu_layers.clear()
        self.scratch = None
        self.scratch_layer = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def __getitem__(self, layer: int) -> HalfLayer:
        hl = self.layers[layer]
        if hl is not None:
            return hl
        if self.scratch_layer != layer or self.scratch is None:
            self.load(layer)
        assert self.scratch is not None
        return self.scratch


def load_model(
    directory: Path,
    device: torch.device | str = "cuda",
    cut: Cut | None = None,
    resident: bool = False,
) -> Model:
    cut = cut or Cut()
    cfg = read_text_config(directory)
    weights: dict[str, torch.Tensor] = {}
    with safe_open(directory / CHECKPOINT_FILE, framework="pt", device="cpu") as f:
        for full in f.keys():
            if not full.startswith(TEXT_PREFIX) or EXPERT_MARKER in full:
                continue
            short = full[len(TEXT_PREFIX) :]
            t = f.get_tensor(full)
            weights[short] = t if short in HOST_TABLES else cut.dense(short, t.to(device).float())
    experts = ResidentExperts(directory, device, cut, cfg.num_layers) if resident else StreamedExperts(directory, device, cut)
    model = Model(cfg, weights, experts, device)
    model.host_unembedding = weights.pop("unembed.weight")[: cfg.unpadded_vocabulary_size]
    model.cut = cut
    return model


@torch.no_grad()
def final_states(model: Model, documents: list[list[int]]) -> list[torch.Tensor]:
    experts = model.expert_layers
    caches = [model.new_cache() for _ in documents]
    gens = [model.forward_visits(torch.tensor(d, device=model.device), c) for d, c in zip(documents, caches)]
    waiting = [next(g) for g in gens]
    finals: list[torch.Tensor | None] = [None] * len(documents)
    for v_idx, (layer, _) in enumerate(model.visits):
        if any(w != layer for w in waiting):
            raise RuntimeError(f"visit {v_idx}: misaligned layers {waiting} vs {layer}")
        experts.load(layer)
        for i, g in enumerate(gens):
            try:
                waiting[i] = next(g)
            except StopIteration as done:
                finals[i] = done.value
            caches[i].visits[v_idx] = VisitCache()
    experts.drop()
    return finals


@torch.no_grad()
def logits(model: Model, final: torch.Tensor) -> torch.Tensor:
    if "unembed.weight" not in model.weights:
        model.weights["unembed.weight"] = model.cut.dense(
            "unembed.weight", model.host_unembedding.to(model.device).float()
        )
    return model.unembed(final)

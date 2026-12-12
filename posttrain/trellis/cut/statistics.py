# SPDX-License-Identifier: FSL-1.1-ALv2
"""Calibration moment and Hessian statistics loader + streaming collector CLI."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from cut.grids import MemberCut
from cut.score import groups_of, read_documents
from cut.streamed import checkpoint_directory, load_model
from cut.trellis import cache_directory
from reference.config import read_text_config
from reference.model import Settings, VisitCache, softcap

DEFAULT_TOKENS = 262_144
SWEEP_DOCUMENTS = 32
DOCUMENT_POSITIONS = 1024
SHARED_RUN = 24
INPUT_TYPE, CHOSEN_TYPE, WEIGHT_TYPE = np.float16, np.int16, np.float32
ROWS_AT_A_TIME = 32_768
MANIFEST = "manifest.json"


def statistics_directory(name: str) -> Path:
    return cache_directory() / "statistics" / name


def add_to_file(path: Path, sums: dict[str, torch.Tensor]) -> None:
    if path.exists():
        for k, prev in load_file(path).items():
            sums[k] = sums[k] + prev
    tmp = path.with_suffix(".partial")
    save_file(sums, tmp)
    tmp.rename(path)


class Gatherer:
    def __init__(self, config, directory: Path) -> None:
        self.config = config
        self.directory = directory
        self.final = torch.zeros((config.hidden_size, config.hidden_size), dtype=torch.float64)
        fp = directory / "final.safetensors"
        if fp.exists():
            self.final += load_file(fp)["final"]
        self.files: dict[str, object] = {}
        self.attention_on_card: dict[str, torch.Tensor] | None = None

    def start_visit(self, visit_number: int) -> None:
        self.files = {
            kind: (self.directory / f"visit{visit_number:02d}.{kind}").open("ab")
            for kind in ("inputs", "chosen", "weights")
        }
        self.attention_on_card = {}

    def routing(self, inputs: torch.Tensor, chosen: torch.Tensor, routing_weights: torch.Tensor) -> None:
        self.files["inputs"].write(memoryview(inputs.to(torch.float16).cpu().numpy()))
        self.files["chosen"].write(chosen.cpu().numpy().astype(CHOSEN_TYPE).tobytes())
        self.files["weights"].write(routing_weights.cpu().numpy().astype(WEIGHT_TYPE).tobytes())

    def attention_input(self, which: str, inputs: torch.Tensor) -> None:
        if which not in self.attention_on_card:
            self.attention_on_card[which] = inputs.new_zeros((inputs.shape[1], inputs.shape[1]))
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            self.attention_on_card[which].addmm_(inputs.T, inputs)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    def final_state(self, final: torch.Tensor) -> None:
        self.final += (final.T @ final).double().cpu()

    def end_visit(self, layer: int) -> None:
        for fh in self.files.values():
            fh.close()
        sums = {k: v.double().cpu() for k, v in self.attention_on_card.items()}
        add_to_file(self.directory / f"layer{layer:02d}.attention.safetensors", sums)
        self.attention_on_card = None

    def save(
        self,
        documents: list[list[int]],
        settings: Settings,
        cut: list[str],
        note: str | None = None,
        made: dict | None = None,
    ) -> None:
        save_file({"final": self.final}, self.directory / "final.safetensors")
        joined = "\n".join(" ".join(map(str, d)) for d in documents)
        manifest: dict = {
            "tokens": sum(len(d) for d in documents),
            "documents": len(documents),
            "text_sha256": hashlib.sha256(joined.encode()).hexdigest(),
            "settings": asdict(settings),
            "cut": cut,
        }
        if note:
            manifest["note"] = note
        if made:
            manifest["made"] = made
        (self.directory / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n")


@torch.no_grad()
def sweep(model, documents: list[list[int]], gatherer: Gatherer) -> None:
    experts = model.expert_layers
    caches = [model.new_cache() for _ in documents]
    gens = [model.forward_visits(torch.tensor(doc, device=model.device), c) for doc, c in zip(documents, caches)]
    waiting = [next(g) for g in gens]
    model.routing_observer, model.attention_observer = gatherer.routing, gatherer.attention_input
    try:
        for v_idx, (layer, _) in enumerate(model.visits):
            if any(w != layer for w in waiting):
                raise RuntimeError(f"visit {v_idx}: misaligned layers {waiting} vs {layer}")
            experts.load(layer)
            gatherer.start_visit(v_idx)
            for i, g in enumerate(gens):
                try:
                    waiting[i] = next(g)
                except StopIteration as done:
                    waiting[i] = None
                    gatherer.final_state(done.value)
                caches[i].visits[v_idx] = VisitCache()
            gatherer.end_visit(layer)
    finally:
        model.routing_observer = model.attention_observer = None
        experts.drop()


def shares_a_run(document: list[int], runs: set[tuple[int, ...]]) -> bool:
    return any(tuple(document[i : i + SHARED_RUN]) in runs for i in range(len(document) - SHARED_RUN + 1))


def calibration_documents(
    ids_directory: Path, tokens: int, exclude: Path | None, whole: bool = False
) -> list[list[int]]:
    banned: set[tuple[int, ...]] = set()
    if exclude:
        for doc in read_documents(exclude):
            banned.update(tuple(doc[i : i + SHARED_RUN]) for i in range(len(doc) - SHARED_RUN + 1))
    docs: list[list[int]] = []
    dropped = 0
    tot = 0
    for p in sorted(ids_directory.glob("*.ids")):
        for doc in read_documents(p):
            if shares_a_run(doc, banned):
                dropped += 1
                continue
            item = doc[:-1] if whole else doc[:DOCUMENT_POSITIONS]
            docs.append(item)
            tot += len(item)
            if not whole and tot >= tokens:
                break
        else:
            continue
        break
    if not whole and tot < tokens:
        raise SystemExit(f"{ids_directory} holds only {tot} < {tokens} tokens")
    if not docs:
        raise SystemExit(f"{ids_directory} holds no usable documents")
    print(f"{len(docs)} documents, {tot} tokens; {dropped} excluded", flush=True)
    return docs


def documents_already_gathered(directory: Path, documents: list[list[int]], config) -> tuple[int, str | None]:
    mf = json.loads((directory / MANIFEST).read_text())
    done = int(mf["documents"])
    joined = "\n".join(" ".join(map(str, d)) for d in documents[:done])
    if hashlib.sha256(joined.encode()).hexdigest() != mf["text_sha256"]:
        raise SystemExit(f"{directory}: calibration text mismatch on --resume")
    specs = (
        ("inputs", INPUT_TYPE, config.hidden_size),
        ("chosen", CHOSEN_TYPE, config.experts_per_token),
        ("weights", WEIGHT_TYPE, config.experts_per_token),
    )
    for v_idx in range(len(config.visit_order())):
        for kind, dt, w in specs:
            p = directory / f"visit{v_idx:02d}.{kind}"
            expected = mf["tokens"] * w * np.dtype(dt).itemsize
            if p.stat().st_size != expected:
                raise SystemExit(f"{p}: size mismatch ({p.stat().st_size} != {expected})")
    return done, mf.get("note")


class Statistics:
    def __init__(self, name: str) -> None:
        self.directory = statistics_directory(name)
        self.config = read_text_config(checkpoint_directory())
        self.manifest = json.loads((self.directory / MANIFEST).read_text())
        self.tokens = int(self.manifest["tokens"])
        self.visits_of: dict[int, list[int]] = {}
        for v_idx, (layer, _) in enumerate(self.config.visit_order()):
            self.visits_of.setdefault(layer, []).append(v_idx)

    def visit(self, visit_number: int, device: torch.device | str, kinds=("inputs", "chosen", "weights")):
        cfg = self.config
        stem = self.directory / f"visit{visit_number:02d}"
        specs = {
            "inputs": (INPUT_TYPE, cfg.hidden_size),
            "chosen": (CHOSEN_TYPE, cfg.experts_per_token),
            "weights": (WEIGHT_TYPE, cfg.experts_per_token),
        }
        return tuple(
            torch.from_numpy(np.fromfile(f"{stem}.{k}", specs[k][0]).reshape(self.tokens, specs[k][1])).to(device)
            for k in kinds
        )

    def expert_rows(self, layer: int, device: torch.device | str):
        for v_idx in self.visits_of[layer]:
            inp, ch, wt = self.visit(v_idx, device)
            for eid in range(self.config.experts):
                rows, slot = torch.where(ch == eid)
                for r0 in range(0, len(rows), ROWS_AT_A_TIME):
                    sl = slice(r0, r0 + ROWS_AT_A_TIME)
                    yield eid, inp[rows[sl]].float(), wt[rows[sl], slot[sl]].unsqueeze(1)
            del inp

    @torch.no_grad()
    def gate_up_moments(self, layer: int, device: torch.device | str) -> torch.Tensor:
        packed = self.directory / f"layer{layer:02d}.moments.safetensors"
        if packed.exists():
            from cut.fast_bf16 import unpack_upper_triangle

            return unpack_upper_triangle(load_file(packed)["gate_up_triu"].to(device), self.config.hidden_size)
        cfg = self.config
        m = torch.zeros((cfg.experts, cfg.hidden_size, cfg.hidden_size), device=device)
        for eid, x, w in self.expert_rows(layer, device):
            xw = x * w
            m[eid].addmm_(xw.T, xw)
        return m

    @torch.no_grad()
    def down_moments(self, layer: int, gate_up: torch.Tensor) -> torch.Tensor:
        packed = self.directory / f"layer{layer:02d}.moments.safetensors"
        if packed.exists():
            from cut.fast_bf16 import unpack_upper_triangle

            return unpack_upper_triangle(
                load_file(packed)["down_triu"].to(gate_up.device), self.config.expert_intermediate_size
            )
        cfg = self.config
        inter = cfg.expert_intermediate_size
        m = torch.zeros((cfg.experts, inter, inter), device=gate_up.device)
        for eid, x, w in self.expert_rows(layer, gate_up.device):
            g = x @ gate_up[eid, 0::2].T
            u = x @ gate_up[eid, 1::2].T
            act = softcap(g, cfg.gate_cap) * torch.sigmoid(g) * softcap(u, cfg.up_cap) * w
            m[eid].addmm_(act.T, act)
        return m

    def counts(self, layer: int) -> dict[str, torch.Tensor]:
        packed = self.directory / f"layer{layer:02d}.moments.safetensors"
        if packed.exists():
            d = load_file(packed)
            out = {k: d[k].double() for k in ("tokens", "weight", "weight_squared")}
            for k in ("union_k2", "union_k3", "union_k4"):
                if k in d:
                    out[k] = d[k].double()
            return out
        n_exp = self.config.experts
        out = {k: torch.zeros(n_exp, dtype=torch.float64) for k in ("tokens", "weight", "weight_squared")}
        for v_idx in self.visits_of[layer]:
            ch, wt = self.visit(v_idx, "cpu", ("chosen", "weights"))
            ch = ch.reshape(-1).to(torch.int64)
            wt = wt.reshape(-1).double()
            out["tokens"].index_add_(0, ch, torch.ones_like(wt))
            out["weight"].index_add_(0, ch, wt)
            out["weight_squared"].index_add_(0, ch, wt.square())
        return out

    def union_batches(self, k: int) -> int:
        ub = self.manifest.get("union_batches")
        if isinstance(ub, dict) and str(k) in ub:
            return int(ub[str(k)])
        return 0

    def attention(self, layer: int) -> dict[str, torch.Tensor]:
        return load_file(self.directory / f"layer{layer:02d}.attention.safetensors")

    def final(self) -> torch.Tensor:
        return load_file(self.directory / "final.safetensors")["final"]


def _sha256_file_stream(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _is_positive_triangular(val: int) -> bool:
    if val <= 0:
        return False
    disc = 8 * val + 1
    rt = math.isqrt(disc)
    return rt * rt == disc and (rt - 1) % 2 == 0 and (rt - 1) // 2 > 0


EXPECTED_V2_UNION_WIDTHS: tuple[str, ...] = ("2", "3", "4")
RECEIPT_PROVENANCE_KEYS: tuple[str, ...] = (
    "run_id",
    "shared_fit_id",
    "model_repo",
    "resolved_model_sha",
    "checkpoint_sha256",
    "active_checkpoint_sha256",
    "active_config_sha256",
    "sculpt_t3",
)


def _is_sha256_hex(val: object) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(c in "0123456789abcdefABCDEF" for c in val)


def merge(
    name: str,
    parts: list[str],
    *,
    retire_sources: bool = True,
    allow_unprovenanced_legacy: bool = False,
) -> None:
    if not parts:
        raise SystemExit("merge requires at least one source statistics part")
    dst = statistics_directory(name)
    if dst.exists() and any(dst.iterdir()):
        raise SystemExit(f"{dst} already exists and is non-empty")
    srcs = [statistics_directory(p) for p in parts]
    if len({s.resolve() for s in srcs}) != len(srcs):
        raise SystemExit("merge source parts must be distinct")
    for p, s in zip(parts, srcs, strict=True):
        if not (s / MANIFEST).is_file():
            raise SystemExit(f"{p}: missing {s / MANIFEST}")
    mfs = [json.loads((s / MANIFEST).read_text()) for s in srcs]

    if not allow_unprovenanced_legacy:
        for p, mf in zip(parts, mfs, strict=True):
            if not _is_sha256_hex(mf.get("checkpoint_sha256")) or not _is_sha256_hex(mf.get("config_sha256")):
                raise SystemExit(
                    f"{p}: manifest missing valid 64-hex checkpoint_sha256/config_sha256 provenance "
                    f"(refusing to treat missing hashes as identical checkpoints)"
                )

    def _provenance_key(mf: dict) -> tuple:
        return (
            mf.get("format", "legacy"),
            bool(mf.get("dense_only", False)),
            bool(mf.get("yaqa_weighted", False)),
            mf.get("num_layers"),
            mf.get("num_experts"),
            mf.get("intermediate_size"),
            mf.get("checkpoint_sha256"),
            mf.get("config_sha256"),
            mf.get("checkpoint_size"),
            mf.get("settings"),
            mf.get("cut"),
        )

    base_key = _provenance_key(mfs[0])
    fmt = str(mfs[0].get("format", "legacy"))
    dense_only = bool(mfs[0].get("dense_only", False))
    ignored_meta = {MANIFEST, "STATS_RECEIPT.json", ".refit_staging_owner"}

    # Validate source STATS_RECEIPT.json provenance consistency (no mixing receipted/unreceipted or different checkpoints!).
    has_receipt = [(s / "STATS_RECEIPT.json").is_file() for s in srcs]
    if any(has_receipt) and not all(has_receipt):
        raise SystemExit("merge refuses mixing parts with and without STATS_RECEIPT.json")
    src_receipts: list[dict] | None = None
    if all(has_receipt):
        src_receipts = []
        for p, s, mf in zip(parts, srcs, mfs, strict=True):
            try:
                rec_obj = json.loads((s / "STATS_RECEIPT.json").read_text())
            except Exception as exc:
                raise SystemExit(f"{p}: unreadable STATS_RECEIPT.json ({exc})") from exc
            if not isinstance(rec_obj, dict):
                raise SystemExit(f"{p}: STATS_RECEIPT.json must be a JSON object")
            for ck_field in ("checkpoint_sha256", "active_checkpoint_sha256"):
                if ck_field in rec_obj and rec_obj[ck_field] is not None and mf.get("checkpoint_sha256") is not None:
                    if rec_obj[ck_field] != mf["checkpoint_sha256"]:
                        raise SystemExit(
                            f"{p}: STATS_RECEIPT.json {ck_field} disagrees with manifest checkpoint_sha256"
                        )
            if (
                "active_config_sha256" in rec_obj
                and rec_obj["active_config_sha256"] is not None
                and mf.get("config_sha256") is not None
                and rec_obj["active_config_sha256"] != mf["config_sha256"]
            ):
                raise SystemExit(f"{p}: STATS_RECEIPT.json active_config_sha256 disagrees with manifest config_sha256")
            src_receipts.append(rec_obj)
        ref_rkey = tuple(src_receipts[0].get(k) for k in RECEIPT_PROVENANCE_KEYS)
        for p, rec_obj in zip(parts, src_receipts, strict=True):
            if tuple(rec_obj.get(k) for k in RECEIPT_PROVENANCE_KEYS) != ref_rkey:
                raise SystemExit(f"{p}: STATS_RECEIPT.json checkpoint/run provenance mismatch vs {parts[0]}")

    def _data_files(d: Path) -> list[str]:
        return sorted(
            x.name
            for x in d.iterdir()
            if x.is_file() and x.name not in ignored_meta and not x.name.endswith(".partial")
        )

    base_files = _data_files(srcs[0])
    if any(fn.endswith(".json") for fn in base_files):
        raise SystemExit(f"{parts[0]}: unexpected JSON file(s) in stats directory: {[f for f in base_files if f.endswith('.json')]}")

    n_experts_mf: int | None = None
    inter_size_mf: int | None = None
    if fmt in ("packed_moments_v1", "packed_moments_v2"):
        n_layers_mf = mfs[0].get("num_layers")
        if not isinstance(n_layers_mf, int) or isinstance(n_layers_mf, bool) or n_layers_mf <= 0:
            raise SystemExit(f"{parts[0]}: {fmt} manifest missing valid positive integer num_layers")
        if not dense_only:
            ne = mfs[0].get("num_experts")
            if not isinstance(ne, int) or isinstance(ne, bool) or ne <= 0:
                raise SystemExit(f"{parts[0]}: {fmt} manifest missing valid positive integer num_experts")
            n_experts_mf = ne
            raw_is = mfs[0].get("intermediate_size")
            if raw_is is not None:
                if not isinstance(raw_is, int) or isinstance(raw_is, bool) or raw_is <= 0:
                    raise SystemExit(f"{parts[0]}: invalid intermediate_size={raw_is!r} in manifest")
                inter_size_mf = raw_is
            elif fmt == "packed_moments_v2":
                # Resolve from configured model directory if available; otherwise require manifest intermediate_size.
                try:
                    cfg_m = read_text_config(checkpoint_directory())
                    if cfg_m.num_layers == n_layers_mf and cfg_m.experts == n_experts_mf:
                        inter_size_mf = int(cfg_m.expert_intermediate_size)
                except Exception:
                    inter_size_mf = None
                if inter_size_mf is None:
                    raise SystemExit(
                        f"{parts[0]}: packed_moments_v2 manifest missing positive integer intermediate_size"
                    )
        expected_v_files = {"final.safetensors"}
        for li in range(n_layers_mf):
            expected_v_files.add(f"layer{li:02d}.attention.safetensors")
            if not dense_only:
                expected_v_files.add(f"layer{li:02d}.moments.safetensors")
        if set(base_files) != expected_v_files:
            missing = sorted(expected_v_files - set(base_files))
            extra = sorted(set(base_files) - expected_v_files)
            raise SystemExit(f"{parts[0]}: incomplete/unexpected {fmt} file set (missing={missing[:4]}, extra={extra[:4]})")

    # Verify live SHA-256 of EVERY source file against its source STATS_RECEIPT.json BEFORE merging or re-issuing receipts!
    if src_receipts is not None:
        required_receipt_files = set(base_files) | {MANIFEST}
        for p, s, rec_obj in zip(parts, srcs, src_receipts, strict=True):
            fmap = rec_obj.get("files_sha256") or rec_obj.get("files")
            if not isinstance(fmap, dict):
                raise SystemExit(f"{p}: STATS_RECEIPT.json missing files_sha256 map")
            missing_rf = sorted(required_receipt_files - set(fmap.keys()))
            if missing_rf:
                raise SystemExit(f"{p}: STATS_RECEIPT.json missing file digests for {missing_rf[:4]}")
            for fn in sorted(required_receipt_files):
                want_sha = fmap[fn]
                if not _is_sha256_hex(want_sha):
                    raise SystemExit(f"{p}: invalid digest in STATS_RECEIPT.json for {fn}")
                live_sha = _sha256_file_stream(s / fn)
                if live_sha != want_sha:
                    raise SystemExit(
                        f"{p}/{fn}: live SHA-256 mismatch vs source STATS_RECEIPT.json "
                        f"(disk={live_sha[:12]}... != receipt={want_sha[:12]}...)"
                    )

    base_ub_keys = sorted(mfs[0]["union_batches"].keys()) if isinstance(mfs[0].get("union_batches"), dict) else None
    if fmt == "packed_moments_v2" and not dense_only:
        if not base_ub_keys:
            raise SystemExit(f"{parts[0]}: packed_moments_v2 manifest missing union_batches")
        missing_ub = sorted(set(EXPECTED_V2_UNION_WIDTHS) - set(base_ub_keys))
        if missing_ub:
            raise SystemExit(
                f"{parts[0]}: packed_moments_v2 manifest missing required union_batches widths {missing_ub} "
                f"(expected at least {list(EXPECTED_V2_UNION_WIDTHS)}, got {base_ub_keys})"
            )

    for p, s, mf in zip(parts, srcs, mfs, strict=True):
        if int(mf.get("tokens", 0)) <= 0 or int(mf.get("documents", 0)) <= 0:
            raise SystemExit(f"{p}: non-positive tokens/documents in manifest")
        if _provenance_key(mf) != base_key:
            raise SystemExit(f"{p}: incompatible format/settings/cut/provenance vs {parts[0]}")
        cur_files = _data_files(s)
        if cur_files != base_files:
            raise SystemExit(f"{p}: file set mismatch vs {parts[0]}")
        cur_ub = mf.get("union_batches")
        cur_ub_keys = sorted(cur_ub.keys()) if isinstance(cur_ub, dict) else None
        if cur_ub_keys != base_ub_keys:
            raise SystemExit(f"{p}: union_batches key set mismatch ({cur_ub_keys} vs {base_ub_keys})")
        if isinstance(cur_ub, dict):
            for k, v in cur_ub.items():
                if not isinstance(k, str) or not k.isdigit() or int(k) < 2:
                    raise SystemExit(f"{p}: invalid union_batches key {k!r}")
                if not isinstance(v, int) or isinstance(v, bool) or v < 0:
                    raise SystemExit(f"{p}: invalid union_batches[{k!r}]={v!r}")
                if v > int(mf["tokens"]) // int(k):
                    raise SystemExit(
                        f"{p}: inconsistent union_batches[{k!r}]={v} > tokens//{k}={int(mf['tokens']) // int(k)}"
                    )

    # Pre-check tensor key/shape/dtype compatibility and concrete packed_moments_v1/v2 invariants BEFORE writing.
    req_moment_keys = {"gate_up_triu", "down_triu", "tokens", "weight", "weight_squared"}
    if base_ub_keys is not None:
        req_moment_keys |= {f"union_k{k}" for k in base_ub_keys}
    req_attn_keys = {"query", "key", "value", "output"}

    # Validate final.safetensors first so hidden_size is known for validating attention & moments shapes.
    ordered_files = sorted(base_files, key=lambda fn: (0 if fn == "final.safetensors" else 1, fn))
    hidden_size_ref: int | None = None

    for fn in ordered_files:
        if not fn.endswith(".safetensors"):
            continue
        ref_schema: dict[str, tuple[tuple[int, ...], str]] | None = None
        for p, s in zip(parts, srcs, strict=True):
            with safe_open(s / fn, framework="pt", device="cpu") as sf:
                schema = {k: (tuple(sf.get_slice(k).get_shape()), str(sf.get_slice(k).get_dtype())) for k in sf.keys()}
            if fmt in ("packed_moments_v1", "packed_moments_v2"):
                if fn == "final.safetensors":
                    if "final" not in schema:
                        raise SystemExit(f"{p}/{fn}: missing required 'final' tensor")
                    f_shape, f_dt = schema["final"]
                    if f_dt != "F64" or len(f_shape) != 2 or f_shape[0] <= 0 or f_shape[0] != f_shape[1]:
                        raise SystemExit(f"{p}/{fn}: invalid 'final' tensor shape/dtype {f_shape}/{f_dt} (expected square F64)")
                    if hidden_size_ref is None:
                        hidden_size_ref = int(f_shape[0])
                elif fn.endswith(".attention.safetensors"):
                    if not req_attn_keys.issubset(schema):
                        raise SystemExit(f"{p}/{fn}: missing required attention keys {sorted(req_attn_keys - set(schema))}")
                    for ak in req_attn_keys:
                        a_shape, a_dt = schema[ak]
                        if a_dt != "F64" or len(a_shape) != 2 or a_shape[0] <= 0 or a_shape[0] != a_shape[1]:
                            raise SystemExit(f"{p}/{fn}: invalid attention tensor {ak!r} shape/dtype {a_shape}/{a_dt}")
                        if ak in ("query", "key", "value") and hidden_size_ref is not None and a_shape != (hidden_size_ref, hidden_size_ref):
                            raise SystemExit(
                                f"{p}/{fn}: attention {ak!r} shape {a_shape} != expected ({hidden_size_ref}, {hidden_size_ref})"
                            )
                elif fn.endswith(".moments.safetensors"):
                    if not req_moment_keys.issubset(schema):
                        raise SystemExit(f"{p}/{fn}: missing required moment keys {sorted(req_moment_keys - set(schema))}")
                    assert n_experts_mf is not None
                    for sk in ("tokens", "weight", "weight_squared", *(f"union_k{k}" for k in (base_ub_keys or []))):
                        s_shape, s_dt = schema[sk]
                        if s_dt != "F64" or s_shape != (n_experts_mf,):
                            raise SystemExit(
                                f"{p}/{fn}: invalid moment scalar tensor {sk!r} shape/dtype {s_shape}/{s_dt} "
                                f"(expected ({n_experts_mf},)/F64)"
                            )
                    gu_shape, gu_dt = schema["gate_up_triu"]
                    exp_triu_gu = hidden_size_ref * (hidden_size_ref + 1) // 2 if hidden_size_ref is not None else None
                    if gu_dt != "F32" or len(gu_shape) != 2 or gu_shape[0] != n_experts_mf or not _is_positive_triangular(gu_shape[1]):
                        raise SystemExit(f"{p}/{fn}: invalid gate_up_triu shape/dtype {gu_shape}/{gu_dt}")
                    if exp_triu_gu is not None and gu_shape[1] != exp_triu_gu:
                        raise SystemExit(
                            f"{p}/{fn}: gate_up_triu width {gu_shape[1]} != expected H*(H+1)//2={exp_triu_gu}"
                        )
                    dn_shape, dn_dt = schema["down_triu"]
                    if dn_dt != "F32" or len(dn_shape) != 2 or dn_shape[0] != n_experts_mf or not _is_positive_triangular(dn_shape[1]):
                        raise SystemExit(f"{p}/{fn}: invalid down_triu shape/dtype {dn_shape}/{dn_dt}")
                    if inter_size_mf is not None:
                        exp_triu_dn = inter_size_mf * (inter_size_mf + 1) // 2
                        if dn_shape[1] != exp_triu_dn:
                            raise SystemExit(
                                f"{p}/{fn}: down_triu width {dn_shape[1]} != expected I*(I+1)//2={exp_triu_dn} "
                                f"(intermediate_size={inter_size_mf})"
                            )
            if ref_schema is None:
                ref_schema = schema
            elif schema != ref_schema:
                raise SystemExit(f"{p}/{fn}: tensor schema mismatch vs {parts[0]}/{fn}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    staging = dst.parent / f".{dst.name}.merge-staging-{os.getpid()}-{time.time_ns()}"
    staging.mkdir(parents=False, exist_ok=False)
    try:
        for fn in base_files:
            if fn.endswith(".safetensors"):
                acc: dict[str, torch.Tensor] = {}
                for s in srcs:
                    for k, v in load_file(s / fn).items():
                        acc[k] = acc[k] + v if k in acc else v.clone()
                save_file(acc, staging / fn)
            else:
                with (staging / fn).open("wb") as out_f:
                    for s in srcs:
                        with (s / fn).open("rb") as in_f:
                            shutil.copyfileobj(in_f, out_f, 1 << 24)

        merged: dict = {
            "tokens": sum(int(m["tokens"]) for m in mfs),
            "documents": sum(int(m["documents"]) for m in mfs),
            "parts": [
                {
                    "name": p,
                    "tokens": int(m["tokens"]),
                    "documents": int(m["documents"]),
                    **({"text_sha256": m["text_sha256"]} if isinstance(m.get("text_sha256"), str) else {}),
                }
                for p, m in zip(parts, mfs, strict=True)
            ],
        }
        if "format" in mfs[0]:
            merged["format"] = mfs[0]["format"]
        for opt_k in (
            "dense_only",
            "yaqa_weighted",
            "num_layers",
            "num_experts",
            "intermediate_size",
            "checkpoint_sha256",
            "config_sha256",
            "checkpoint_size",
            "settings",
            "cut",
        ):
            if opt_k in mfs[0]:
                merged[opt_k] = mfs[0][opt_k]
        if all(isinstance(m.get("text_sha256"), str) for m in mfs):
            merged["text_sha256"] = hashlib.sha256("\n".join(m["text_sha256"] for m in mfs).encode()).hexdigest()
        if base_ub_keys is not None:
            merged["union_batches"] = {k: sum(int(m["union_batches"][k]) for m in mfs) for k in base_ub_keys}

        (staging / MANIFEST).write_text(json.dumps(merged, indent=1) + "\n")

        # Verify committed staging contents BEFORE moving into dst and BEFORE retiring sources.
        for fn in base_files:
            if fn.endswith(".safetensors"):
                with safe_open(staging / fn, framework="pt", device="cpu") as sf:
                    keys_s = set(sf.keys())
                    if not keys_s:
                        raise RuntimeError(f"Merged safetensors {fn} has no keys")
                    if fmt in ("packed_moments_v1", "packed_moments_v2"):
                        if fn == "final.safetensors" and "final" not in keys_s:
                            raise RuntimeError(f"Merged {fn} missing 'final'")
                        elif fn.endswith(".attention.safetensors") and not req_attn_keys.issubset(keys_s):
                            raise RuntimeError(f"Merged {fn} missing required attention keys")
                        elif fn.endswith(".moments.safetensors") and not req_moment_keys.issubset(keys_s):
                            raise RuntimeError(f"Merged {fn} missing required moment keys")

        # Preserve destination STATS_RECEIPT.json when merging receipted parts!
        if src_receipts is not None:
            dst_files_sha = {fn: _sha256_file_stream(staging / fn) for fn in [*base_files, MANIFEST]}
            dst_receipt: dict = {
                "schema": "merged_stats_receipt.v1",
                "merged_from": list(parts),
                "tokens": merged["tokens"],
                "documents": merged["documents"],
                "files_sha256": dst_files_sha,
            }
            if "text_sha256" in merged:
                dst_receipt["text_sha256"] = merged["text_sha256"]
            for pk in RECEIPT_PROVENANCE_KEYS:
                if pk in src_receipts[0]:
                    dst_receipt[pk] = src_receipts[0][pk]
            (staging / "STATS_RECEIPT.json").write_text(json.dumps(dst_receipt, indent=2) + "\n")

        if dst.exists():
            dst.rmdir()
        staging.rename(dst)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise

    if retire_sources:
        for s in srcs:
            for fn in base_files:
                (s / fn).unlink()
            for meta_fn in ignored_meta:
                mp = s / meta_fn
                if mp.is_file():
                    mp.unlink()
            s.rmdir()
    print(f"{name}: merged {merged['documents']} docs, {merged['tokens']} tokens", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Gather calibration moments/Hessians for PTQ.")
    ap.add_argument("name")
    ap.add_argument("--ids-directory", type=Path)
    ap.add_argument("--shard")
    ap.add_argument("--merge", nargs="+", metavar="PART")
    ap.add_argument("--tokens", type=int, default=DEFAULT_TOKENS)
    ap.add_argument("--exclude", type=Path)
    ap.add_argument("--cut", action="append", default=[])
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--whole", action="store_true")
    ap.add_argument("--positions-at-once", type=int)
    ap.add_argument("--streaming", action="store_true", help="Accumulate packed upper-triangle Hessians without writing raw activations.")
    ap.add_argument("--dense-only", action="store_true", help="Gather attention and final-state moments only (requires --streaming).")
    ap.add_argument("--resident", action="store_true", help="Hold BF16 expert layers resident in GPU HBM during --streaming gather (>=68 GB VRAM for full Hessians).")
    ap.add_argument("--super-batch-tokens", type=int, default=500_000)
    ap.add_argument("--ids-file", type=Path)
    ap.add_argument("--yaqa-weights", type=Path)
    args = ap.parse_args()

    if (args.resident or args.dense_only) and not args.streaming:
        raise SystemExit("--resident and --dense-only require --streaming")
    if args.merge:
        if args.streaming:
            raise SystemExit("--merge cannot be combined with --streaming/--resident/--dense-only")
        merge(args.name, args.merge)
        return
    if not args.ids_directory and not args.ids_file:
        raise SystemExit("provide --ids-directory or --ids-file")

    if args.streaming:
        from cut import fast_bf16

        dst = statistics_directory(args.name)
        if dst.exists() and any(dst.iterdir()):
            raise SystemExit(f"{dst} already exists")
        docs = (
            read_documents(args.ids_file)
            if args.ids_file
            else calibration_documents(args.ids_directory, args.tokens, args.exclude, args.whole)
        )
        cut = MemberCut(args.cut, read_text_config(checkpoint_directory()).num_layers) if args.cut else None
        mf = fast_bf16.gather_moments_streaming(
            checkpoint_directory(),
            docs,
            dst,
            cut=cut,
            super_batch_tokens=args.super_batch_tokens,
            micro_batch_tokens=args.positions_at_once or fast_bf16.DEFAULT_BATCH_TOKENS,
            yaqa_weights_path=args.yaqa_weights,
            dense_only=args.dense_only,
            resident=args.resident,
            cut_specs=list(args.cut),
        )
        print(json.dumps(mf, indent=1), flush=True)
        return

    dst = statistics_directory(args.name)
    docs = calibration_documents(args.ids_directory, args.tokens, args.exclude, args.whole)
    if args.shard:
        k, _, n = args.shard.partition("/")
        docs = docs[int(k) :: int(n)]
    done, note = 0, None
    if args.resume:
        done, note = documents_already_gathered(dst, docs, read_text_config(checkpoint_directory()))
    elif dst.exists() and any(dst.iterdir()):
        raise SystemExit(f"{dst} already exists")
    dst.mkdir(parents=True, exist_ok=True)
    cut = MemberCut(args.cut, read_text_config(checkpoint_directory()).num_layers) if args.cut else None
    model = load_model(checkpoint_directory(), cut=cut)
    model.settings = Settings(round_expert_inputs=False)
    gatherer = Gatherer(model.config, dst)
    t0 = time.time()
    max_docs = len(docs) if args.positions_at_once else SWEEP_DOCUMENTS
    for grp in groups_of(docs[done:], max_docs, args.positions_at_once):
        sweep(model, grp, gatherer)
        done += len(grp)
        print(
            f"{done}/{len(docs)} docs ({time.time() - t0:.0f}s, peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB)",
            flush=True,
        )
    gatherer.save(docs, model.settings, args.cut, note, {"whole": args.whole} if args.whole else None)


if __name__ == "__main__":
    main()

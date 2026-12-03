# SPDX-License-Identifier: FSL-1.1-ALv2
"""Calibration moment and Hessian statistics loader + streaming collector CLI."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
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
            return {k: d[k].double() for k in ("tokens", "weight", "weight_squared")}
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

    def attention(self, layer: int) -> dict[str, torch.Tensor]:
        return load_file(self.directory / f"layer{layer:02d}.attention.safetensors")

    def final(self) -> torch.Tensor:
        return load_file(self.directory / "final.safetensors")["final"]


def merge(name: str, parts: list[str]) -> None:
    dst = statistics_directory(name)
    if dst.exists() and any(dst.iterdir()):
        raise SystemExit(f"{dst} already exists and is non-empty")
    dst.mkdir(parents=True, exist_ok=True)
    srcs = [statistics_directory(p) for p in parts]
    mfs = [json.loads((s / MANIFEST).read_text()) for s in srcs]
    for p, mf in zip(parts, mfs):
        if (mf["settings"], mf["cut"]) != (mfs[0]["settings"], mfs[0]["cut"]):
            raise SystemExit(f"{p}: incompatible settings/cut vs {parts[0]}")
    fnames = sorted(x.name for x in srcs[0].iterdir() if x.name != MANIFEST)
    for fn in fnames:
        if fn.endswith(".safetensors"):
            acc: dict[str, torch.Tensor] = {}
            for s in srcs:
                for k, v in load_file(s / fn).items():
                    acc[k] = acc[k] + v if k in acc else v
                (s / fn).unlink()
            save_file(acc, dst / fn)
        else:
            with (dst / fn).open("wb") as out_f:
                for s in srcs:
                    with (s / fn).open("rb") as in_f:
                        shutil.copyfileobj(in_f, out_f, 1 << 24)
                    (s / fn).unlink()
    merged = {
        "tokens": sum(m["tokens"] for m in mfs),
        "documents": sum(m["documents"] for m in mfs),
        "text_sha256": hashlib.sha256("\n".join(m["text_sha256"] for m in mfs).encode()).hexdigest(),
        "settings": mfs[0]["settings"],
        "cut": mfs[0]["cut"],
        "parts": [
            {"name": p, "tokens": m["tokens"], "documents": m["documents"], "text_sha256": m["text_sha256"]}
            for p, m in zip(parts, mfs)
        ],
    }
    (dst / MANIFEST).write_text(json.dumps(merged, indent=1) + "\n")
    for s in srcs:
        (s / MANIFEST).unlink()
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

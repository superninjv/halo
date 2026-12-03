# SPDX-License-Identifier: FSL-1.1-ALv2
"""Score quantized cuts against saved teacher final states (KL, top-1 agreement, NLL, reverse KL)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from cut import fast_bf16
from cut.grids import MemberCut
from cut.streamed import checkpoint_directory, final_states, load_model
from reference.config import read_text_config
from reference.model import Model, Settings

RESULTS_ENVIRONMENT = "INKLING_CUT_RESULTS"
DEFAULT_RESULTS = Path(__file__).resolve().parent.parent / ".scratch" / "cut"
POSITION_CHUNK = 128
BLOCK_POSITIONS = 64

# Inkling-2-Mini chat role / stop tokens (matches tokenizer chat_template.jinja).
ROLE_NON_ASSISTANT_TOKENS = frozenset((200000, 200002, 200003))  # user, system, tool
ROLE_ASSISTANT_TOKEN = 200001  # <|message_model|>
END_SAMPLING_TOKEN = 200006  # <|content_model_end_sampling|>

DEFAULT_MADE = {
    "together": False,
    "fast_products": False,
    "fast_matmul": False,
    "sixteen_bit": False,
    "fast_bf16": False,
}


def results_directory() -> Path:
    d = Path(os.environ.get(RESULTS_ENVIRONMENT, DEFAULT_RESULTS))
    d.mkdir(parents=True, exist_ok=True)
    return d


def read_documents(ids_path: Path) -> list[list[int]]:
    return [list(map(int, line.split())) for line in ids_path.read_text().splitlines() if line.strip()]


def save_run(
    path: Path,
    finals: list[torch.Tensor],
    settings: Settings,
    ids_path: Path,
    cut: list[str],
    made: dict,
) -> None:
    meta = {
        "settings": json.dumps(asdict(settings)),
        "cut": json.dumps(cut),
        "ids_sha256": hashlib.sha256(ids_path.read_bytes()).hexdigest(),
        "made": json.dumps(made),
    }
    save_file({f"final.{i}": x.cpu() for i, x in enumerate(finals)}, path, metadata=meta)


def load_run(path: Path, ids_path: Path, teacher: bool = True) -> tuple[list[torch.Tensor], Settings, dict]:
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if meta.get("ids_sha256") != hashlib.sha256(ids_path.read_bytes()).hexdigest():
            raise SystemExit(f"{path}: ids_sha256 does not match {ids_path}")
        if teacher and json.loads(meta.get("cut", "[]")):
            raise SystemExit(f"{path}: expected uncut teacher run, got cut run")
        finals = [f.get_tensor(f"final.{i}") for i in range(len(f.keys()))]
    sdict = json.loads(meta["settings"])
    sdict["reversed_expert_sum_layers"] = tuple(sdict["reversed_expert_sum_layers"])
    return finals, Settings(**sdict), {**DEFAULT_MADE, **json.loads(meta.get("made", "{}"))}


def logits_as(model: Model, final: torch.Tensor, unembedding: torch.Tensor, settings: Settings) -> torch.Tensor:
    prev_s, prev_u = model.settings, model.weights.get("unembed.weight")
    model.settings, model.weights["unembed.weight"] = settings, unembedding
    try:
        return model.unembed(final)
    finally:
        model.settings = prev_s
        if prev_u is None:
            model.weights.pop("unembed.weight", None)
        else:
            model.weights["unembed.weight"] = prev_u


@torch.no_grad()
def compare(
    model: Model,
    documents: list[list[int]],
    finals: list[torch.Tensor],
    teacher_finals: list[torch.Tensor],
    teacher_settings: Settings,
) -> list[dict]:
    uncut = model.host_unembedding.to(model.device).float()
    held = model.cut.dense("unembed.weight", uncut)
    cols_names = (
        "document",
        "position",
        "target",
        "teacher_top",
        "run_top",
        "kl",
        "teacher_nll",
        "run_nll",
        "teacher_top_p",
        "run_p_of_teacher_top",
        "tokens_above_teacher_top",
        "reverse_kl",
    )
    rows: list[dict] = []
    for doc_i, (ids, fin, t_fin) in enumerate(zip(documents, finals, teacher_finals, strict=True)):
        fin = fin.to(model.device)
        t_fin = t_fin.to(model.device)
        tgts = torch.tensor(ids[1:], device=model.device)
        for s0 in range(0, len(tgts), POSITION_CHUNK):
            sl = slice(s0, s0 + POSITION_CHUNK)
            t_lp = torch.log_softmax(logits_as(model, t_fin[sl], uncut, teacher_settings).double(), dim=-1)
            r_lp = torch.log_softmax(logits_as(model, fin[sl], held, model.settings).double(), dim=-1)
            kl = (t_lp.exp() * (t_lp - r_lp)).sum(dim=-1)
            rkl = (r_lp.exp() * (r_lp - t_lp)).sum(dim=-1)
            tgt = tgts[sl, None]
            t_top = t_lp.argmax(dim=-1)
            r_of_t = r_lp.gather(1, t_top[:, None])
            vals = (
                tgts[sl],
                t_top,
                r_lp.argmax(dim=-1),
                kl,
                -t_lp.gather(1, tgt)[:, 0],
                -r_lp.gather(1, tgt)[:, 0],
                t_lp.gather(1, t_top[:, None])[:, 0].exp(),
                r_of_t[:, 0].exp(),
                (r_lp > r_of_t).sum(dim=-1),
                rkl,
            )
            for pos, rec in enumerate(zip(*(c.tolist() for c in vals)), s0):
                rows.append(dict(zip(cols_names, (doc_i, pos, *rec))))
    return rows


def groups_of(inputs: list[list[int]], texts_most: int, positions_most: int | None) -> list[list[list[int]]]:
    groups: list[list[list[int]]] = [[]]
    pos = 0
    for seq in inputs:
        if groups[-1] and (len(groups[-1]) == texts_most or (positions_most is not None and pos + len(seq) > positions_most)):
            groups.append([])
            pos = 0
        groups[-1].append(seq)
        pos += len(seq)
    return groups


def mean_and_error(values: list[float]) -> tuple[float, float]:
    t = torch.tensor(values, dtype=torch.float64)
    whole = (len(t) // BLOCK_POSITIONS) * BLOCK_POSITIONS
    if whole < 2 * BLOCK_POSITIONS:
        return t.mean().item(), float("nan")
    blks = t[:whole].unflatten(0, (-1, BLOCK_POSITIONS)).mean(dim=1)
    return t.mean().item(), (blks.std() / (len(blks) ** 0.5)).item()


def assistant_target_mask(ids: list[int]) -> list[bool]:
    """Return a boolean mask of length len(ids) - 1 where mask[pos] is True iff target
    ids[pos + 1] is an assistant-generated token (<|message_model|> through
    <|content_model_end_sampling|> inclusive, resetting on non-assistant role tokens
    or immediately after <|content_model_end_sampling|>)."""
    if len(ids) < 2:
        return []
    in_assistant = ids[0] == ROLE_ASSISTANT_TOKEN
    mask: list[bool] = []
    for tgt in ids[1:]:
        if tgt == ROLE_ASSISTANT_TOKEN:
            in_assistant = True
        elif tgt in ROLE_NON_ASSISTANT_TOKENS:
            in_assistant = False
        mask.append(in_assistant)
        if tgt == END_SAMPLING_TOKEN:
            in_assistant = False
    return mask


def assistant_rows(docs: list[list[int]], rows: list[dict]) -> list[dict]:
    masks = [assistant_target_mask(d) for d in docs]
    return [r for r in rows if masks[r["document"]][r["position"]]]


def summary(rows: list[dict]) -> dict:
    metrics = {
        "agree": [float(r["teacher_top"] == r["run_top"]) for r in rows],
        "kl": [r["kl"] for r in rows],
        "teacher_nll": [r["teacher_nll"] for r in rows],
        "run_nll": [r["run_nll"] for r in rows],
        "teacher_right": [float(r["teacher_top"] == r["target"]) for r in rows],
        "run_right": [float(r["run_top"] == r["target"]) for r in rows],
    }
    out: dict = {"positions": len(rows)}
    for k, vals in metrics.items():
        out[k], out[f"{k}_se"] = mean_and_error(vals)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Score an Inkling-2-Mini cut against a saved teacher.")
    ap.add_argument("name")
    ap.add_argument("--ids", type=Path, required=True)
    ap.add_argument("--teacher")
    ap.add_argument("--save-final", action="store_true")
    ap.add_argument("--no-round-expert-inputs", action="store_true")
    ap.add_argument("--round-to-bfloat16", action="store_true")
    ap.add_argument("--reverse-sums", action="store_true")
    ap.add_argument("--cut", action="append", default=[])
    ap.add_argument("--save-routes", action="store_true")
    ap.add_argument("--routes-from")
    ap.add_argument("--texts-at-once", type=int)
    ap.add_argument("--positions-at-once", type=int)
    ap.add_argument("--fast-matmul", action="store_true")
    ap.add_argument("--resident", action="store_true")
    ap.add_argument("--fast-bf16", action="store_true")
    args = ap.parse_args()

    if args.fast_bf16:
        args.resident = True
        args.no_round_expert_inputs = True
        if args.positions_at_once is None and args.texts_at_once is None:
            args.positions_at_once = fast_bf16.DEFAULT_BATCH_TOKENS
    if args.teacher == args.name:
        raise SystemExit("run name and --teacher must differ")

    docs = read_documents(args.ids)
    if not docs or any(len(d) < 2 for d in docs):
        raise SystemExit(f"{args.ids}: need non-empty documents of length >= 2")
    inputs = [d[:-1] for d in docs]
    groups = groups_of(inputs, args.texts_at_once or len(inputs), args.positions_at_once)

    run_group = fast_bf16.final_states if args.fast_bf16 else final_states
    torch.backends.cuda.matmul.allow_tf32 = args.fast_matmul
    t0 = time.time()
    ckpt_dir = checkpoint_directory()
    cut = MemberCut(args.cut, read_text_config(ckpt_dir).num_layers) if args.cut else None
    model = load_model(ckpt_dir, cut=cut, resident=args.resident)
    model.settings = Settings(
        round_expert_inputs=not args.no_round_expert_inputs,
        round_to_bfloat16=args.round_to_bfloat16 or args.fast_bf16,
        reversed_expert_sum_layers=tuple(range(model.config.num_layers)) if args.reverse_sums else (),
    )
    model.sixteen_bit = args.fast_bf16

    routes = []
    if args.save_routes:
        model.routing_observer = lambda _x, chosen, _w: routes.append(chosen.to(torch.int16).cpu())
    if args.routes_from:
        given = iter(load_file(results_directory() / f"{args.routes_from}.routes.safetensors")["routes"])
        model.route_chooser = lambda chosen: next(given).to(chosen.device).to(torch.int64).view_as(chosen)

    finals: list[torch.Tensor] = []
    for gi, grp in enumerate(groups):
        finals.extend(x.cpu() for x in run_group(model, grp))
        print(
            f"group {gi + 1}/{len(groups)}: {len(grp)} docs, {sum(map(len, grp))} pos, "
            f"{time.time() - t0:.1f}s, peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB",
            flush=True,
        )
    if args.save_routes:
        save_file({"routes": torch.stack(routes)}, results_directory() / f"{args.name}.routes.safetensors")

    res_dir = results_directory()
    made = {**DEFAULT_MADE, "fast_matmul": args.fast_matmul, "fast_bf16": args.fast_bf16}
    if args.save_final:
        save_run(res_dir / f"{args.name}.final.safetensors", finals, model.settings, args.ids, args.cut, made)
        uncut = model.host_unembedding.to(model.device).float()
        held = model.cut.dense("unembed.weight", uncut)
        if held is not uncut:
            save_file({"unembed.weight": held.cpu()}, res_dir / f"{args.name}.unembed.safetensors")
        del uncut, held

    report: dict = {
        "name": args.name,
        "cut": args.cut,
        "settings": asdict(model.settings),
        **made,
        "groups": len(groups),
        "forward_seconds": round(time.time() - t0, 1),
        "layer_load_seconds": round(model.expert_layers.load_seconds, 1),
        "card_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    }
    if args.teacher:
        model.expert_layers.drop()
        t_finals, t_settings, t_made = load_run(res_dir / f"{args.teacher}.final.safetensors", args.ids)
        report["teacher_made"] = t_made
        rows = compare(model, docs, finals, t_finals, t_settings)
        with (res_dir / f"{args.name}.vs.{args.teacher}.tsv").open("w") as f:
            f.write("\t".join(rows[0].keys()) + "\n")
            for r in rows:
                f.write("\t".join(map(str, r.values())) + "\n")
        report["card_peak_with_comparison_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        report.update(teacher=args.teacher, **summary(rows))
        asst = assistant_rows(docs, rows)
        if asst:
            report["assistant"] = summary(asst)
    (res_dir / f"{args.name}.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

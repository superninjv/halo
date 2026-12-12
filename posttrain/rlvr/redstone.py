"""Data-only Redstone Bench repairs, graph/DRC queries and inventory configuration.

Use episode() as a context manager; grade() takes its trusted state and a JSON string.
The optional --live check uses REDSTONE_ORACLE_* on an already running server.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import random
import re
import runpy
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .common import GradeOutcome, TaskSpec
from .redstone_controls import controls, plant_sorter

_MAX_JSON = 16384
_REPORTS = {"circuit_graph": "summary", "static_drc": "drc"}
_FILTERS = {"filter_64": ("iron_ingot", "gold_ingot"), "filter_16": ("ender_pearl", "snowball")}


def load_bench(source: str | Path | None = None):
    """Import only the operator-selected public checkout, never a candidate path."""
    source = source or os.getenv("REDSTONE_BENCH_ROOT")
    if not source:
        raise ValueError("Pass --source or set REDSTONE_BENCH_ROOT")
    root = Path(source).resolve(strict=True)
    init = (root / "redstone_bench" / "__init__.py").resolve(strict=True)
    before, bytecode = sys.path[:], sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(root))
        rb = importlib.import_module("redstone_bench")
        if Path(rb.__file__).resolve() != init:
            raise ImportError("A different redstone_bench is already loaded; use a fresh interpreter")
        registry = runpy.run_path(str(root / "evals" / "eval_cli.py"))["build_task_registry"]()
    finally:
        sys.path[:] = before
        sys.dont_write_bytecode = bytecode
    return rb, {k: v for k, v in registry.items() if v["env"] == "storage"}


@contextmanager
def workspace():
    scratch = Path(__file__).resolve().parents[2] / ".scratch"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch, prefix="redstone-") as tmp:
        yield Path(tmp)


@dataclass(frozen=True)
class Episode:
    task: TaskSpec
    rb: Any
    original: str
    current: str
    target: tuple[int, int, int]
    registry: dict | None
    bug: Any = None
    item: str | None = None


def _report(rb, path, name):
    graph = rb.extract_circuit_graph(rb.load_litematic(path))
    return getattr(graph, _REPORTS[name])


@contextmanager
def episode(task_id: str, *, source=None, schematic=None, seed=42):
    """Prepare a fresh offline instance. Only the TaskSpec is public to the solver."""
    rb, registry = load_bench(source)
    faults = rb.envs.storage_debug.BUG_TYPES
    spec = registry.get(task_id)
    if spec and schematic:
        raise ValueError("Registry tasks require the original REDSTONE_CORPUS_DIR fixture")
    if not spec and task_id not in (*faults, *_REPORTS, *_FILTERS, "lossless_patch"):
        raise ValueError(f"Unknown task: {task_id}")
    if schematic is None:
        if not os.getenv("REDSTONE_CORPUS_DIR"):
            raise ValueError("Set REDSTONE_CORPUS_DIR for TT005 or pass --schematic for a component/fault")
        schematic = (spec or next(iter(registry.values())))["schematic_path"]
    original = str(Path(schematic).resolve(strict=True))
    slices, _ = rb.detect_filter_slices(original)
    sl = slices[spec["target_slice_index"] if spec else 0]
    with workspace() as tmp:
        current, bug, item = original, None, None
        target = sl.pos
        if spec or task_id in faults:
            current = str(tmp / "broken.litematic")
            bug = rb.inject_storage_bug(
                original,
                current,
                random.Random(seed),
                spec["bug_type"] if spec else task_id,
                near_pos=sl.comparator_pos,
            )
            target = bug.pos
            view = rb.inspect_region_window(rb.load_litematic(current), sl.comparator_pos, radius=6)
            prompt = (
                f"Restore one {bug.bug_type} fault near comparator {sl.comparator_pos}. "
                'Return {"type":"set_block","pos":[x,y,z],"block":name,"props":{...}} with exact state. '
                + json.dumps(view)
            )
        elif task_id in _FILTERS:
            items = rb.load_litematic(original).block_entities.get(target, {}).get("Items", [])
            used = {i["id"].removeprefix("minecraft:") for i in items if i["Slot"] == 0}
            item = next(i for i in _FILTERS[task_id] if i not in used)
            prompt = (
                f"Configure slice 0 for minecraft:{item} with named stick fillers, idle SS2, +1 triggers SS3, "
                'overflow safe. Return {"type":"configure_filter","slice_index":0,"item":id,"idle_ss":2,'
                '"slot0_count":n,"filler_counts":[a,b,c,d]}.'
            )
        elif task_id == "lossless_patch":
            prompt = f'Remove the filter hopper at {target}, preserving all else. Return {{"type":"remove_block","pos":[x,y,z]}}.'
        else:
            vol = rb.load_litematic(original)
            blocks = [[*pos, bs.name, bs.props_dict()] for pos, bs in vol.blocks.items()]
            prompt = (
                f"Predict the exact CircuitGraph.{_REPORTS[task_id]} JSON after removing the hopper at {target}. "
                f"Before: {json.dumps(_report(rb, original, task_id))}. Blocks [x,y,z,name,props]: {json.dumps(blocks)}"
            )
        yield Episode(
            TaskSpec(task_id, "redstone", prompt, {"seed": seed}), rb, original, current, target, spec, bug, item
        )


def _region(root, pos):
    for region in root.value["Regions"].value.values():
        reg = region.value
        size = [reg["Size"].value[k].value for k in "xyz"]
        local = tuple(
            p - reg["Position"].value[k].value - min(0, s + 1) for p, k, s in zip(pos, "xyz", size, strict=True)
        )
        if all(0 <= n < abs(s) for n, s in zip(local, size, strict=True)):
            x, y, z = local
            return reg, local, (y * abs(size[2]) + z) * abs(size[0]) + x
    raise ValueError("Target outside schematic")


def _tile(reg, local):
    tiles = reg.get("TileEntities")
    if tiles:
        for tag in tiles.value:
            if tuple(tag.value[k].value for k in "xyz") == local:
                return tag
    return None


def is_lossless(ep: Episode, path: str) -> bool:
    """Mask only the authorized packed index, removed tile or configured Items, then compare typed trees."""
    nbt = ep.rb.nbt_typed
    old_name, old = nbt.read_typed_nbt(ep.current)
    new_name, new = nbt.read_typed_nbt(path)
    a, local, index = _region(old, ep.target)
    b, _, _ = _region(new, ep.target)
    tile = _tile(a, local)
    if ep.item:
        edited = _tile(b, local)
        if edited is None or "Items" not in edited.value:
            return False
        if tile is None:
            edited.value.pop("Items")
            expected = {k: nbt.Tag(nbt.TAG_INT, v) for k, v in zip("xyz", local, strict=True)}
            expected.update(id=nbt.Tag(nbt.TAG_STRING, "minecraft:hopper"), TransferCooldown=nbt.Tag(nbt.TAG_INT, -1))
            if edited.value != expected:
                return False
            tiles = b["TileEntities"]
            tiles.value.remove(edited)
            if not tiles.value:
                if "TileEntities" not in a:
                    b.pop("TileEntities")
                else:
                    tiles.elem_type = a["TileEntities"].elem_type
        else:
            tile.value.pop("Items", None)
            edited.value.pop("Items")
    else:
        if not ep.bug and tile:
            a["TileEntities"].value.remove(tile)
        # Repair reuses the pristine palette entry; packed indices can straddle two signed longs.
        width = max(2, (len(a["BlockStatePalette"].value) - 1).bit_length())
        for offset in range(index * width, (index + 1) * width):
            word, bit = divmod(offset, 64)
            for reg in (a, b):
                reg["BlockStates"].value[word] &= ((1 << 64) - 1) ^ (1 << bit)
    return old_name == new_name and old == new


def _check_filter(ep, path, answer):
    rb = ep.rb
    plan = rb.compute_filter_plan(ep.item)
    vol = rb.load_litematic(path)
    block = vol.blocks[ep.target]
    items = vol.block_entities[ep.target]["Items"]
    counts = [plan["slot0_count"], *plan["filler_counts"]]
    ids = [plan["item"], *([plan["filler_item"]] * 4)]
    if len(items) != 5 or [i["Slot"] for i in items] != list(range(5)) or [i["id"] for i in items] != ids:
        return False
    key = "count" if "count" in items[0] else "Count"
    if [i[key] for i in items] != counts or not plan["overflow_proof"]:
        return False
    for item in items[1:]:
        name = item["components"]["minecraft:custom_name"] if "components" in item else item["tag"]["display"]["Name"]
        if isinstance(name, str):
            name = json.loads(name)
        if (name["text"] if isinstance(name, dict) else name) != "rb_filter_filler":
            return False
    for n, ss in ((counts[0], 2), (counts[0] + 1, 3), (plan["max_stack"], 3)):
        items[0][key] = n
        if rb.graph.compute_comparator_signal(block, {"Items": items}) != ss:
            return False
    return _same([answer["slot0_count"], *answer["filler_counts"]], counts)


def _same(a, b):
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def _apply(ep, path, answer):
    rb, task = ep.rb, ep.task.task_id
    if ep.item:
        if (
            set(answer) != {"type", "item", "slice_index", "idle_ss", "slot0_count", "filler_counts"}
            or answer["type"] != "configure_filter"
            or not _same([answer["slice_index"], answer["idle_ss"]], [0, 2])
            or not isinstance(answer["filler_counts"], list)
            or not isinstance(answer["item"], str)
            or not re.fullmatch(r"(?:minecraft:)?[a-z0-9_]+", answer["item"])
        ):
            return False
        try:
            rb.compute_filter_plan(answer["item"])
        except ValueError:
            return False
        rb.configure_litematic_filters(ep.current, path, [answer["item"]], target_idle_ss=answer["idle_ss"])
        return _check_filter(ep, path, answer) and is_lossless(ep, path)
    if ep.bug:
        if (
            set(answer) != {"type", "pos", "block", "props"}
            or answer["type"] != "set_block"
            or not _same(answer["pos"], ep.target)
            or not isinstance(answer["props"], dict)
            or not all(
                isinstance(s, str) and re.fullmatch(r"[a-z0-9_:.-]+", s)
                for s in (answer["block"], *answer["props"], *answer["props"].values())
            )
        ):
            return False
        rb.patch_litematic(ep.current, path, set_blocks=[answer])
    else:
        pos = ep.target
        if task not in _REPORTS:
            coords = answer.get("pos")
            if (
                set(answer) != {"type", "pos"}
                or answer["type"] != "remove_block"
                or not isinstance(coords, list)
                or len(coords) != 3
                or not all(type(x) is int for x in coords)
            ):
                return False
            pos = tuple(coords)
        rb.patch_litematic(ep.current, path, remove_blocks=[pos])
        if task in _REPORTS:
            return _same(answer, _report(rb, path, task)) and is_lossless(ep, path)
    expected = rb.load_litematic(ep.original)
    if not ep.bug:
        del expected.blocks[ep.target]
        expected.block_entities.pop(ep.target, None)
    actual = rb.load_litematic(path)
    return (
        actual.blocks == expected.blocks
        and actual.block_entities == expected.block_entities
        and actual.entities == expected.entities
        and is_lossless(ep, path)
        and rb.extract_circuit_graph(actual) == rb.extract_circuit_graph(expected)
    )


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key")
    return obj


def _live(ep, path):
    spec = ep.registry
    runner = ep.rb.OracleRunner(**ep.rb.resolve_oracle_config())
    args = {key: spec[key] for key in ("inject_items", "origin", "input_pos_local", "input_mode", "ticks")}
    if ep.rb.verify_storage_sort(ep.current, runner, **args)["passed"]:
        raise RuntimeError("Injected fault did not reproduce on the live oracle")
    return ep.rb.verify_storage_sort(path, runner, **args)["passed"]


def grade(ep: Episode, submission: str, *, live: bool = False) -> GradeOutcome:
    """Score an untrusted JSON object. Source, I/O and oracle failures propagate."""
    task = ep.task.task_id
    if live and not ep.registry:
        raise ValueError("--live requires a registered storage task with its own injection contract")
    try:
        if not isinstance(submission, str) or len(submission) > _MAX_JSON:
            raise ValueError("invalid submission length")
        answer = json.loads(submission, object_pairs_hook=_unique)
        if not isinstance(answer, dict) or not answer:
            raise ValueError("expected a nonempty object")
        json.dumps(answer, allow_nan=False, sort_keys=True)
    except (ValueError, RecursionError):
        return GradeOutcome(task, False, 0.0, diagnostics="Invalid JSON action")
    with workspace() as tmp:
        path = str(tmp / "result.litematic")
        passed = _apply(ep, path, answer)
        if passed and live:
            passed = _live(ep, path)
    return GradeOutcome(task, passed, float(passed), diagnostics="" if passed else "Incorrect action or result")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", help="public checkout root (default: REDSTONE_BENCH_ROOT)")
    parser.add_argument("--schematic", help="trusted input .litematic for custom faults or components")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--task", help="task id; grade a JSON action from stdin")
    parser.add_argument("--prompt", action="store_true", help="print the observation instead of grading")
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--plant", action="store_true", help="use the writer-built sorter only for controls")
    parser.add_argument("--live", action="store_true", help="also verify a registered repair on the configured oracle")
    args = parser.parse_args()
    rb, registry = load_bench(args.source)
    if args.plant and (not args.controls or args.schematic):
        parser.error("--plant is only for controls without a supplied schematic")
    if args.controls and (args.live or args.prompt):
        parser.error("controls are offline only")
    with workspace() as tmp:
        if args.plant:
            args.schematic = str(tmp / "sorter.litematic")
            plant_sorter(rb, args.schematic)
        tasks = [*rb.envs.storage_debug.BUG_TYPES, *_REPORTS, *_FILTERS, "lossless_patch"]
        if not args.schematic:
            tasks.extend(registry)
        if not args.task and not args.controls:
            parser.error("choose --controls or --task from: " + ", ".join(tasks))
        for task in [args.task] if args.task else tasks:
            with episode(task, source=args.source, schematic=args.schematic, seed=args.seed) as ep:
                if args.controls:
                    controls(ep, grade)
                elif args.prompt:
                    sys.stdout.write(ep.task.prompt + "\n")
                else:
                    outcome = grade(ep, sys.stdin.read(_MAX_JSON + 1), live=args.live)
                    sys.stdout.write(json.dumps(outcome.to_dict()) + "\n")


if __name__ == "__main__":
    main()

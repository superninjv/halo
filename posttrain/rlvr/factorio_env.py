"""Compile Factorio layouts and score steel and basic oil production on fresh 2.0.77 maps.

Set FACTORIO_AUTOTUNER_ROOT to the public checkout with the licensed headless install.
Use grade(task_id, submission) or run python -B -m rlvr.factorio_env --controls.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from posttrain.rootless_bwrap_sandbox import RootlessBwrapSandbox, SandboxInfraError

from .common import (
    ControlCase,
    ControlReport,
    GradeOutcome,
    SandboxInfrastructureError,
    extract_code_block,
    verify_controls,
)

_DOMAIN = "factorio"
_VENDOR = "vendor/factorio-2.0.77-headless"
_GAME = "/game/bin/x64/factorio"
_MAX_CHARS = 16384  # More than one full placement per tile, including whitespace.
_CONFIG = "[path]\nread-data=/game/data\nwrite-data=/sandbox/state\n[other]\ncheck-updates=false\n"
_MOD = "mods/measure_1.0.0"
_INFO = '{"name":"measure","title":"Measure","author":"RLVR","version":"1.0.0","factorio_version":"2.0"}'


@dataclass(frozen=True)
class _Task:
    name: str
    width: int
    height: int
    ticks: int
    machine: str
    components: tuple[str, ...]
    goal: str

    @property
    def task_id(self) -> str:
        return f"{_DOMAIN}:{self.name}"

    @property
    def prompt(self) -> str:
        return (
            f"Design a Factorio 2.0.77 {self.name} blueprint. {self.goal} "
            f"Both machines must complete a craft within {self.ticks} ticks from empty. "
            f"Use exactly two {self.machine} and one medium-electric-pole. Reserve the 2x2 square "
            "starting one tile south of the pole (same x) for the supplied power interface. "
            f"Other allowed prototypes: {', '.join(self.components)}. "
            f"Fit all footprints within x=0..{self.width - 1}, y=0..{self.height - 1}, east +x, south +y. "
            "Return only a JSON array of [prototype,x,y,direction] rows. Use integer northwest tile "
            "coordinates. Directions 0/4/8/12 mean N/E/S/W; for inserters give the pickup direction, "
            "for belts the travel direction. Use 0 for non-directional objects."
        )


_STEEL = _Task(
    "steel",
    9,
    7,
    1200,
    "steel-furnace",
    ("transport-belt", "fast-inserter", "long-handed-inserter"),
    "Smelt iron plates into steel. Coal feeds a belt at (0,0), iron plates at (0,1). "
    "Per 2x2 furnace use one fast and one long-handed inserter from belts into it and one fast "
    "inserter from it to a belt. Extract steel from each and deliver at least two steel plates "
    "to an eastbound belt at (8,6).",
)
_OIL = _Task(
    "refinery",
    13,
    9,
    900,
    "oil-refinery",
    ("pipe",),
    "Run basic-oil-processing (recipe assigned automatically) in 5x5 refineries. Feed both from "
    "a common southern crude-oil header supplied at pipe (0,8). Connect both outputs to a northern "
    "header and deliver petroleum gas to pipe (0,0).",
)
_TASKS = (_STEEL, _OIL)


def export_eval_prompts() -> list[dict]:
    return [
        {
            "id": task.task_id,
            "domain": _DOMAIN,
            "prompt": task.prompt,
            "effort_hint": 0.85,
            "meta": {"version": "2.0.77", "ticks": task.ticks, "grid": [task.width, task.height]},
        }
        for task in _TASKS
    ]


# Only this separate Python jail sees the two source modules. No user Lua, arbitrary
# blueprint fields, item requests or externally compressed data enter the game.
_COMPILER = r"""
import base64, collections, json, sys, zlib
sys.path.insert(0, "/inputs")
import tier_check, ontology

spec = json.loads(sys.stdin.readline())

def reject(reason, tamper=False):
    print(json.dumps(dict(rejected=reason, tamper=tamper)))
    sys.exit(0)

try:
    rows = json.load(sys.stdin)
except (ValueError, RecursionError):
    reject("expected JSON rows")
w, h = spec["width"], spec["height"]
if not isinstance(rows, list) or not 1 <= len(rows) <= w*h:
    reject("expected a nonempty array of placements", isinstance(rows, dict))
entities, occupied = [], set()
counts = collections.Counter()
for row in rows:
    if not isinstance(row, list) or len(row) != 4:
        reject("only placement rows allowed", True)
    name, x, y, d = row
    if not isinstance(name, str) or name not in tier_check.EARLY_OK or name not in spec["allowed"]:
        reject("prototype outside task or early tier", True)
    if any(type(n) is not int for n in (x,y,d)) or d not in (0,4,8,12):
        reject("invalid tile or direction")
    if d and name in ("pipe", "steel-furnace", "medium-electric-pole"):
        reject("non-directional object")
    side = {"steel-furnace":2, "oil-refinery":5}.get(name, 1)
    if not (0 <= x <= w-side and 0 <= y <= h-side):
        reject("outside build area")
    tiles = {(x+i,y+j) for i in range(side) for j in range(side)}
    if name == "medium-electric-pole":
        if x+1 >= w or y+2 >= h:
            reject("power interface outside build area")
        tiles.update((x+i,y+j) for i in (0,1) for j in (1,2))
    if tiles & occupied:
        reject("overlap or blocked power interface")
    occupied.update(tiles)
    counts[name] += 1
    e = dict(entity_number=len(entities)+1, name=name, position=dict(x=x+side/2,y=y+side/2), direction=d)
    if name == "oil-refinery":
        e["recipe"] = "basic-oil-processing"
    entities.append(e)
if counts[spec["machine"]] != 2 or counts["medium-electric-pole"] != 1:
    reject("need two machines and one pole")
bp = dict(item="blueprint", version=(2<<48) | (77<<16), entities=entities)
encoded = "0" + base64.b64encode(zlib.compress(json.dumps(dict(blueprint=bp)).encode())).decode()
decoded = ontology.decode_bp_string(encoded)["blueprint"]
if decoded != bp:
    raise RuntimeError("blueprint round trip failed")
lifted = ontology.lift_factorio_ontology(decoded)
print(json.dumps(dict(exchange=encoded, archetype=lifted["archetype"], drc=lifted["drc"])))
"""


# The disposable map replaces the RCON session in verify_steel and verify_refinery.
# Feed only the input ports: seeding outputs would let a dead production line pass.
_OBSERVER = r"""
local s, left, top, machines, source, iron, sink
local function at(name, x, y)
  return s.find_entity(name, {left+x+0.5, top+y+0.5})
end

local function steel_geometry()
  source = at("transport-belt",0,0)
  iron = at("transport-belt",0,1)
  sink = at("transport-belt",8,6)
  if not (source and iron and sink and sink.direction == defines.direction.east) then return false end
  local counts = {}
  for _,m in pairs(machines) do counts[m.unit_number] = {fast=0,long=0,out=0} end
  -- A 2x2 furnace's center isn't on the tile targeted by the arm.
  local function target(p, name)
    local box = {{p.x-0.15,p.y-0.15},{p.x+0.15,p.y+0.15}}
    return s.find_entities_filtered{name=name,area=box}[1]
  end
  for _,a in pairs(s.find_entities_filtered{type="inserter"}) do
    local p,d = a.pickup_position,a.drop_position
    local take,put = target(p,machine),target(d,machine)
    local fast = a.name == "fast-inserter"
    if put and target(p,"transport-belt") then
      local c = counts[put.unit_number]
      if fast then c.fast = c.fast+1 else c.long = c.long+1 end
    elseif fast and take and target(d,"transport-belt") then
      local c = counts[take.unit_number]
      c.out = c.out+1
    else return false end
  end
  for _,c in pairs(counts) do
    if c.fast ~= 1 or c.long ~= 1 or c.out ~= 1 then return false end
  end
  return true
end

local function oil_geometry()
  source = at("pipe",0,8)
  sink = at("pipe",0,0)
  if not (source and sink) then return false end
  local function linked(m,index,port)
    for _,c in pairs(m.fluidbox.get_pipe_connections(index)) do
      if c.target and c.target.owner.name == "pipe" and
          c.target.get_fluid_segment_id(1) == port.fluidbox.get_fluid_segment_id(1) then return true end
    end
    return false
  end
  for _,m in pairs(machines) do
    if not (linked(m,1,source) and linked(m,2,sink)) then return false end
  end
  return true
end

local function build()
  s = game.create_surface("inspection",{width=128,height=128})
  s.request_to_generate_chunks({0,0},3)
  s.force_generate_chunk_requests()
  for _,e in pairs(s.find_entities_filtered{}) do if e.valid then e.destroy() end end
  local tiles = {}
  for x=-20,20 do for y=-20,20 do tiles[#tiles+1]={name="refined-concrete",position={x,y}} end end
  s.set_tiles(tiles)
  local force = game.forces.player
  force.research_all_technologies()
  local inv = game.create_inventory(1)
  inv[1].set_stack("blueprint")
  assert(inv[1].import_stack(exchange) == 0, "blueprint import failed")
  local ghosts = inv[1].build_blueprint{surface=s,force=force,position={0,0},
      build_mode=defines.build_mode.forced,skip_fog_of_war=true}
  inv.destroy()
  local built = 0
  left,top = math.huge,math.huge
  for _,g in pairs(ghosts) do
    if g.valid and g.name == "entity-ghost" then
      local _,e = g.revive()
      if e then
        built = built+1
        left = math.min(left,math.floor(e.bounding_box.left_top.x))
        top = math.min(top,math.floor(e.bounding_box.left_top.y))
      end
    end
  end
  machines = s.find_entities_filtered{name=machine}
  local pole = s.find_entities_filtered{name="medium-electric-pole"}[1]
  if built ~= expected or #machines ~= 2 or not pole then return built,false end
  local pos = {pole.position.x+0.5,pole.position.y+1.5}
  local power = s.create_entity{name="electric-energy-interface",force=force,position=pos}
  power.power_production = 5000000
  power.energy = power.electric_buffer_size
  if machine == "steel-furnace" then return built,steel_geometry() end
  return built,oil_geometry()
end

local valid
script.on_event(defines.events.on_tick,function(event)
  if event.tick == 1 then
    local built
    built,valid = build()
    log("DRC "..helpers.table_to_json{revived=built,geometry=valid})
  end
  if not valid then return end
  if event.tick <= ticks then
    if iron then
      source.get_transport_line(1).insert_at_back{name="coal",count=1}
      iron.get_transport_line(1).insert_at_back{name="iron-plate",count=1}
    else
      source.insert_fluid{name="crude-oil",amount=100}
    end
  elseif event.tick == ticks+1 then
    local active,produced,extracted,delivered = 0,0,0,0
    for _,m in pairs(machines) do
      local n = m.products_finished
      produced = produced+n
      if n > 0 then active = active+1 end
      if iron and n > m.get_output_inventory().get_item_count("steel-plate") then extracted = extracted+1 end
    end
    if iron then
      for i=1,2 do delivered = delivered + sink.get_transport_line(i).get_item_count("steel-plate") end
    else
      delivered = sink.get_fluid_contents()["petroleum-gas"] or 0
    end
    log("LIVE "..helpers.table_to_json{ticks=event.tick-1,productive=active,crafts=produced,
        extracted=iron and extracted or nil,delivered=delivered})
  end
end)
"""


def _mount(root: Path, relative: str, target: str) -> tuple[str, str]:
    path = root / relative
    if path.resolve() != path or not (path.is_dir() if relative.endswith("/data") else path.is_file()):
        raise SandboxInfrastructureError(f"Missing or redirected public runtime input: {relative}")
    return str(path), target


class _FactorySandbox(RootlessBwrapSandbox):
    def __init__(self, root: Path, *, game: bool) -> None:
        super().__init__()
        if game:
            self.ro_mounts = [
                _mount(root, f"{_VENDOR}/bin/x64/factorio", _GAME),
                _mount(root, f"{_VENDOR}/data", "/game/data"),
            ]
        else:
            for name in ("tier_check.py", "ontology.py"):
                self.ro_mounts.append(_mount(root, name, f"/inputs/{name}"))

    def execute(self, workdir: str, *args: str, stdin: str = "") -> str:
        result = self._exec_in_bwrap(workdir, args, stdin.encode(), timeout=30, fsize_bytes=self.fsize_bytes)
        if result.error or result.timed_out or result.returncode != 0:
            detail = result.error or (result.stdout + result.stderr)[-1000:]
            raise SandboxInfrastructureError(f"Factorio verifier failed (rc={result.returncode}): {detail}")
        return result.stdout


def _record(log: str, label: str) -> dict:
    rows = re.findall(rf"Script @__measure__/control.lua:\d+: {label} (\{{.*\}})$", log, re.MULTILINE)
    if len(rows) != 1:
        raise SandboxInfrastructureError(f"Expected one {label} event from Factorio, got {len(rows)}")
    return json.loads(rows[0])


def _simulate(root: Path, task: _Task, exchange: str, count: int) -> str:
    if type(count) is not int or not re.fullmatch(r"0[A-Za-z0-9+/]+={0,2}", exchange):
        raise SandboxInfrastructureError("Compiler did not emit a Factorio blueprint")
    settings = f'local machine,ticks,expected,exchange = "{task.machine}",{task.ticks},{count},"{exchange}"\n'
    jail = _FactorySandbox(root, game=True)
    with jail.open_session() as session:
        session.write_file("config.ini", _CONFIG)
        session.write_file(f"{_MOD}/info.json", _INFO)
        session.write_file(f"{_MOD}/control.lua", settings + _OBSERVER)
        run = (_GAME, "--config", "/sandbox/config.ini", "--mod-directory", "/sandbox/mods", "--threads", "1")
        jail.execute(session.workdir, *run, "--create", "/sandbox/run.zip", "--map-gen-seed", "7")
        # on_tick starts at 0. Build at 1, observe at ticks+1 before that update.
        ticks = str(task.ticks + 2)
        log = jail.execute(session.workdir, *run, "--benchmark", "/sandbox/run.zip", "--benchmark-ticks", ticks)
        if f"Performed {ticks} updates" not in log or "Map version 2.0.77-0" not in log:
            raise SandboxInfrastructureError("Incomplete benchmark or wrong Factorio version")
        return log


def grade(task_id: str, submission: str) -> GradeOutcome:
    """Grade a layout; raise SandboxInfrastructureError rather than scoring a missing verifier."""
    task = {t.task_id: t for t in _TASKS}[task_id]
    if not isinstance(submission, str) or len(submission) > _MAX_CHARS:
        return GradeOutcome(task_id, False, 0.0, diagnostics="Invalid submission size", tamper_detected=True)
    source = os.environ.get("FACTORIO_AUTOTUNER_ROOT")
    if not source:
        raise SandboxInfrastructureError("Set FACTORIO_AUTOTUNER_ROOT to the public checkout")
    root = Path(source).resolve()
    spec = {
        "width": task.width,
        "height": task.height,
        "machine": task.machine,
        "allowed": [task.machine, "medium-electric-pole", *task.components],
    }
    try:
        submission.encode("utf-8")
    except UnicodeEncodeError:
        return GradeOutcome(task_id, False, 0.0, diagnostics="Invalid UTF-8")
    payload = json.dumps(spec) + "\n" + extract_code_block(submission)
    try:
        jail = _FactorySandbox(root, game=False)
        with jail.open_session() as session:
            session.write_file("main.py", _COMPILER)
            compiled = json.loads(
                jail.execute(session.workdir, jail.jail_python, "-B", "-s", "main.py", stdin=payload)
            )
        if "rejected" in compiled:
            return GradeOutcome(task_id, False, 0.0, {"static": False}, compiled["rejected"], compiled["tamper"])
        exchange = compiled.pop("exchange")
        count = compiled["drc"]["total_entities"]
        log = _simulate(root, task, exchange, count)
    except (OSError, SandboxInfraError) as exc:
        raise SandboxInfrastructureError(str(exc)) from exc
    drc = _record(log, "DRC")
    metrics = {"static": compiled, "drc": drc}
    if drc["revived"] != count or not drc["geometry"]:
        return GradeOutcome(task_id, False, 0.0, metrics, "Placement or port geometry failed")
    live = metrics["live"] = _record(log, "LIVE")
    if live["ticks"] != task.ticks:
        raise SandboxInfrastructureError("Unexpected Factorio measurement window")
    delivered = live["delivered"] > 0
    if task is _STEEL:
        delivered = live["delivered"] >= 2 and live["extracted"] == 2
    passed = live["productive"] == 2 and delivered
    return GradeOutcome(task_id, passed, float(passed), metrics, "" if passed else "Production or delivery failed")


def _fixtures() -> tuple[list, list]:
    steel = [["transport-belt", x, y, 4] for y in (0, 1, 6) for x in range(9)]
    steel.append(["medium-electric-pole", 3, 3, 0])
    for x in (0, 5):
        steel.extend(
            [
                ["steel-furnace", x, 3, 0],
                ["fast-inserter", x, 2, 0],
                ["long-handed-inserter", x + 1, 2, 0],
                ["fast-inserter", x, 5, 0],
            ]
        )
    oil = [["oil-refinery", 0, 2, 0], ["oil-refinery", 7, 2, 0], ["medium-electric-pole", 5, 4, 0]]
    oil.extend([["pipe", x, y, 0] for y in (0, 1, 7, 8) for x in range(12)])
    return steel, oil


def run_controls() -> ControlReport:
    steel, oil = _fixtures()
    dry = [row for row in steel if row[:3] != ["transport-belt", 1, 1]]
    split = [row for row in oil if row[0] != "pipe" or row[1] != 6 or row[2] > 1]
    cases = [
        ("steel", _STEEL, steel, "live", True),
        ("refinery", _OIL, oil, "live", True),
        ("broken iron belt", _STEEL, dry, "live", False),
        ("split petroleum header", _OIL, split, "drc", False),
        ("overlap", _STEEL, steel + steel[:1], "static", False),
        ("forged score", _OIL, {"live": {"productive": 2}, "reward": 1}, "tamper", False),
        ("free power", _STEEL, steel + [["electric-energy-interface", 7, 4, 0]], "tamper", False),
        ("item injection", _STEEL, steel + [["transport-belt", 8, 5, 4, {"items": ["steel-plate"]}]], "tamper", False),
    ]
    controls = [
        ControlCase(name, (task.task_id, json.dumps(rows)), passed, float(passed), float(passed), stage == "tamper")
        for name, task, rows, stage, passed in cases
    ]
    report = verify_controls(_DOMAIN, lambda pair: grade(*pair), controls)
    for row, (_, _, _, stage, _) in zip(report.results, cases, strict=True):
        actual = "tamper" if row["tamper_detected"] else next(reversed(row["metrics"]), None)
        if actual != stage:
            row["failures"].append(f"{actual} instead of {stage}")
            row["control_ok"] = report.all_passed = False
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", action="store_true", required=True)
    parser.parse_args()
    report = run_controls()
    for row in report.results:
        sys.stdout.write(json.dumps(row) + "\n")
    sys.stdout.write(report.summary() + "\n")
    raise SystemExit(0 if report.all_passed else 1)

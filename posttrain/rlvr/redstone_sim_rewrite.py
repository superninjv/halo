"""Offline redstone-bench repairs, circuit synthesis and voxel signal simulation (not server physics).

Set REDSTONE_BENCH_ROOT; run python -B -m rlvr.redstone_sim_rewrite --controls.
Use grade(row["id"], submission) for rows from export_eval_prompts(). CUDA needs a separately
provisioned RootlessBwrapSandbox with an isolated device and compiler.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import random
import secrets
import statistics
import sys
import time
from collections import deque
from pathlib import Path

from . import redstone, redstone_controls
from .common import (
    ControlCase,
    GradeOutcome,
    SandboxInfrastructureError,
    TaskSpec,
    extract_code_block,
    verify_controls,
)

# The worker package exists only in a fresh jail. The host never imports a source checkout.
if __package__ == "offline.rlvr":
    import redstone_bench as rb
else:
    from posttrain.rootless_bwrap_sandbox import RootlessBwrapSandbox

_DOMAIN = "redstone_sim_rewrite"
_FAULTS = ("missing_torch", "cut_wire", "missing_repeater", "comparator_subtract", "rotated_hopper")
_BUILDS = ("build/threshold", "build/subtract", "compose/bridge")
_CPP, _CUDA = "rewrite/cpp", "rewrite/cuda"
_MODULES = (
    "__init__",
    "configure",
    "envs/__init__",
    "envs/farm_opt",
    "envs/storage_debug",
    "graph",
    "litematic",
    "mca",
    "nbt",
    "nbt_typed",
    "ontology",
    "oracle",
    "patch",
    "volume",
)
_PAIRS = 4  # Two complete AB/BA cycles.
_RULES = (
    "Sparse signal subset, not server physics. One voxel per (x,z). East=+x, up=+y, south=+z. H is a driven five-slot hopper; "
    "C compare and S subtract face west and read H one west, side=max of W one north/south (same y). "
    "C returns rear if rear>=side else 0; S returns max(0,rear-side). R delay d reads W one west and "
    "returns 15 iff nonzero. Absent inputs zero. At tick t apply H updates, publish gate results sampled "
    "at t-2 (C/S) or t-2*d (R); before tick 0 all signals zero. Gates drive only W one east at same y. "
    "Settle dust W afresh instantly: max of 0, direct drive, neighboring W minus 1. Undirected W neighbors "
    "have |dx|+|dz|=1 and |dy|<=1. Then sample gates simultaneously. No other interactions."
)
_PROTOCOL = (
    "Optimize a standalone voxel redstone tick simulator. Read ASCII stdin: N T E, then N rows x y z kind arg "
    "(distinct integer cells; kind H C S R W; arg H=max stack 16 or 64, R=delay 1..4, else 0), then E "
    "updates in time order: t i count filler. 0-based tick and voxel row index. Replace H inventory until "
    "next update: one stack of count plus filler total across four 64-stack slots. Empty gives 0; else "
    "1+floor(14*(count/arg+filler/64)/5), using real division. N,T<=2048, E<=N*T, N*T<=1800000. "
    "Emit exactly one lowercase hex digit per voxel (H and gate outputs included) in row order per tick, "
    "ticks 0..T-1 concatenated with one final newline. No telemetry. Exact full trace required before "
    "host-timed speed credit vs a scalar C++ baseline; compilation excluded. " + _RULES
)


def _build_prompt(name):
    if name == _BUILDS[0]:
        contract = (
            'H at (0,0,0) holds iron_ingot. Choose "idle" (slot 0 count, with a named stick in each of the '
            "four remaining slots) for overflow-safe SS2 idle, SS3 on +1. At (6,0,0) output 15 iff slot 0 "
            "count 4 ticks earlier exceeded idle, else 0. Use <=6 cells beyond H."
        )
    else:
        output = (
            "At (3,0,0) output D(t). Use <=4 cells beyond H."
            if name == _BUILDS[1]
            else "At (8,1,0) output 14 iff D(t-4)>=3 else 0. Use <=9 cells beyond H; x>=5 must be at y=1."
        )
        contract = (
            'H at (1,0,0) and (0,0,1) have independent strengths A and B. Set "idle" to 0. '
            "D(t)=max(0,A(t-2)-B(t-4)). " + output
        )
    return (
        'Build a circuit. Return JSON only {"idle":integer,"blocks":[[x,y,z,kind,arg],...]}. '
        'Place only "C","S","R","W"; arg=0 except R=delay 1..4. H supplied, output must be W. '
        "Coordinates integers x=0..8, y,z=0..1. " + contract + " " + _RULES
    )


def _repair(name, submission=None, controls=False):
    original, current = "sorter.litematic", "broken.litematic"
    with contextlib.redirect_stdout(io.StringIO()):
        redstone_controls.plant_sorter(rb, original)
    slices, _ = rb.detect_filter_slices(original)
    center = slices[8].comparator_pos
    bug = rb.inject_storage_bug(original, current, random.Random(42), name, near_pos=center, near_radius=2)
    if submission is None:
        if controls:
            return {"type": "set_block", "pos": bug.pos, "block": bug.original_block, "props": bug.original_props}
        view = rb.inspect_region_window(rb.load_litematic(current), center, radius=3)
        return (
            f"Repair one {name} within radius 2 of {center} in this generated SS3 storage hall. "
            'Restore exact state using one JSON {"type":"set_block","pos":[x,y,z],"block":name,"props":{...}}. '
            "Blocks [position,name,props]: "
            + json.dumps([[b["pos"], b["block"], b.get("props", {})] for b in view["blocks"]], separators=(",", ":"))
        )
    episode = redstone.Episode(TaskSpec(name, _DOMAIN, ""), rb, original, current, bug.pos, None, bug)
    return redstone.grade(episode, submission).passed


def _volume(rows):
    vol = rb.volume.Volume("signal circuit")
    positions = {tuple(row[:3]) for row in rows if row[3] == "W"}
    for x, y, z, kind, arg in rows:
        if kind == "H":
            block, props = "hopper", {"facing": "down", "enabled": "true"}
        elif kind == "W":
            block, props = "redstone_wire", {"power": "0"}
            for direction in ("north", "south", "east", "west"):
                dx, _, dz = rb.graph.DIRS[direction]
                props[direction] = "up" if (x + dx, y + 1, z + dz) in positions else "side"
        elif kind == "R":
            block, props = "repeater", {"facing": "west", "delay": str(arg), "locked": "false", "powered": "false"}
        else:
            block = "comparator"
            props = {"facing": "west", "mode": "compare" if kind == "C" else "subtract", "powered": "false"}
        vol.blocks[x, y, z] = rb.volume.BlockState(block, tuple(sorted(props.items())))
    return vol


def _signals(rows, ticks, events, *, roundtrip=False):
    """Run the synchronous contract on bench edges, using its NBT inventory reader and gate delays."""
    vol = _volume(rows)
    if roundtrip:
        rb.write_volume_to_litematic(vol, "build.litematic")
        vol = rb.load_litematic("build.litematic")
    graph = rb.extract_circuit_graph(vol)
    index = {tuple(row[:3]): i for i, row in enumerate(rows)}
    kinds = [row[3] for row in rows]
    links = [[] for _ in rows]
    rear, sides, drives = {}, [[] for _ in rows], []
    for edge in graph.edges:
        a, b = index[tuple(edge["src"])], index[tuple(edge["dst"])]
        match edge["type"]:
            case "WIRE_LINK" if kinds[a] == kinds[b] == "W":
                links[a].append(b)
                links[b].append(a)
            case "SIGNAL_SIDE" if kinds[a] == "W":
                sides[b].append(a)
            case "SIGNAL_READ" if kinds[a] == "H":
                rear[b] = a
            case "SIGNAL_PROP" if kinds[a] == "W" and kinds[b] == "R":
                rear[b] = a
            case "SIGNAL_PROP" if kinds[a] in "CSR" and kinds[b] == "W":
                drives.append((a, b, edge["delay_gt"]))
    # Include gates even when they have no output wire: their state is observable in the trace.
    delays = {i: 2 * arg if k == "R" else 2 for i, (*_, k, arg) in enumerate(rows) if k in "CSR"}
    for gate, _, delay in drives:
        if delays[gate] != delay:
            raise RuntimeError("bench gate delay changed")
    updates = [[] for _ in range(ticks)]
    for t, i, count, filler in events:
        x, y, z, _, stack = rows[i]
        item = "ender_pearl" if stack == 16 else "iron_ingot"
        items = [{"id": item, "count": count}] + [
            {"id": "stick", "count": min(64, filler - j)} for j in range(0, filler, 64)
        ]
        updates[t].append((i, rb.graph.compute_comparator_signal(vol.blocks[x, y, z], {"Items": items})))
    pending = {i: deque([0] * delay) for i, delay in delays.items()}
    sources = [0] * len(rows)
    for changes in updates:
        for i, value in changes:
            sources[i] = value
        power = sources.copy()
        for i, queue in pending.items():
            power[i] = queue.popleft()
        wave = deque()
        for gate, wire, _ in drives:
            if power[gate]:
                power[wire] = power[gate]
                wave.append(wire)
        while wave:
            i = wave.popleft()
            for j in links[i]:
                if power[j] < power[i] - 1:
                    power[j] = power[i] - 1
                    wave.append(j)
        for i, queue in pending.items():
            value = power[rear[i]] if i in rear else 0
            if kinds[i] == "R":
                value = 15 if value else 0
            else:
                side = max((power[j] for j in sides[i]), default=0)
                value = max(0, value - side) if kinds[i] == "S" else value if value >= side else 0
            queue.append(value)
        yield power


def _build(name, answer):
    if not isinstance(answer, dict) or set(answer) != {"idle", "blocks"} or type(answer["idle"]) is not int:
        return False
    idle, blocks = answer["idle"], answer["blocks"]
    if not isinstance(blocks, list) or len(blocks) > (6, 4, 9)[_BUILDS.index(name)]:
        return False
    detector = name == _BUILDS[0]
    if idle != (rb.compute_filter_plan("iron_ingot")["slot0_count"] if detector else 0):
        return False
    rows = [(0, 0, 0, "H", 64)] if detector else [(1, 0, 0, "H", 64), (0, 0, 1, "H", 16)]
    occupied = {(x, z) for x, _, z, _, _ in rows}
    output = ((6, 0, 0), (3, 0, 0), (8, 1, 0))[_BUILDS.index(name)]
    probe = None
    for row in blocks:
        if not isinstance(row, list) or len(row) != 5:
            return False
        x, y, z, k, arg = row
        if not all(type(n) is int for n in (x, y, z, arg)) or k not in ("C", "S", "R", "W"):
            return False
        if not (0 <= x <= 8 and 0 <= y <= 1 and 0 <= z <= 1) or (x, z) in occupied:
            return False
        if (name == _BUILDS[2] and x >= 5 and y != 1) or not (1 <= arg <= 4 if k == "R" else arg == 0):
            return False
        occupied.add((x, z))
        if (x, y, z) == output and k == "W":
            probe = len(rows)
        rows.append(row)
    if probe is None:
        return False
    if detector:
        events = [(t, 0, n, 4) for t, n in enumerate([idle, idle + 1, idle, 64, 0, *range(65)])]
    else:
        # Exercise all pairs of comparator strengths, including one-tick changes and empty slots.
        levels = [(0, 0, 0, 0), (64, 256, 0, 0), (0, 0, 16, 256), (64, 256, 16, 256)]
        levels.extend(
            (min(64, a), max(0, a - 64), min(16, b), max(0, b - 16) * 4)
            for a in range(0, 321, 20)
            for b in range(0, 81, 5)
        )
        random.Random(42).shuffle(levels)
        events = [ev for t, (a, f, b, g) in enumerate(levels) for ev in ((t + 2, 0, a, f), (t, 1, b, g))]
    history = list(_signals(rows, max(t for t, *_ in events) + 12, events, roundtrip=True))
    for t, power in enumerate(history):
        if detector:
            expected = 15 if t >= 4 and history[t - 4][0] >= 3 else 0
        else:
            u = t if name == _BUILDS[1] else t - 4
            diff = max(0, (history[u - 2][0] if u >= 2 else 0) - (history[u - 4][1] if u >= 4 else 0))
            expected = diff if name == _BUILDS[1] else 14 if diff >= 3 else 0
        if power[probe] != expected:
            return False
    return True


def _case(seed, large):
    rng = random.Random(seed)
    rows = []
    # Vary slopes, side loads, fan-in and repeater delays; shuffle to break spatial row assumptions.
    for lane in range(75 if large else 8):
        x, y, z = rng.randrange(-8, 9), rng.randrange(-2, 3), lane
        rows.extend([(x, y, z, "H", rng.choice((16, 64))), (x + 1, y, z, rng.choice("CS"), 0)])
        for n in range(2, rng.randrange(10, 27)):
            if n > 3 and rows[-1][3] == "W" and rng.random() < 0.18:
                rows.append((x + n, y, z, "R", rng.randint(1, 4)))
            else:
                if rows[-1][3] == "W":
                    y += rng.choice((-1, 0, 0, 0, 1))
                rows.append((x + n, y, z, "W", 0))
    # A guaranteed active, isolated delay line catches incorrect delay even in the short warmup.
    rows.extend([(0, 0, -3, "H", 64), (1, 0, -3, "C", 0), (2, 0, -3, "W", 0), (3, 0, -3, "R", 4), (4, 0, -3, "W", 0)])
    rng.shuffle(rows)
    # Keep the trace plus JSON-escaped input below the jail's 2 MiB capture bound.
    ticks = min(1250, 1450000 // len(rows)) if large else 64
    events = []
    for i, (*_, kind, stack) in enumerate(rows):
        if kind == "H":
            if rows[i][2] == -3:
                events.extend([(0, i, 64, 256), (1, i, 0, 0)])
                continue
            for t in range(0, ticks, rng.randint(3, 13)):
                events.append((t, i, rng.randint(0, stack), rng.choice((0, 4, rng.randrange(257)))))
    events.sort()
    data = "".join(" ".join(map(str, row)) + "\n" for row in [(len(rows), ticks, len(events)), *rows, *events])
    trace = "".join(bytes(tick).translate(_HEX).decode() for tick in _signals(rows, ticks, events))
    return data, trace + "\n"


_HEX = bytes.maketrans(bytes(range(16)), b"0123456789abcdef")


def _worker(op, *args):
    if op == "prompts":
        return {f"repair/{name}": _repair(name) for name in _FAULTS}
    if op == "repairs":
        return {f"repair/{name}": _repair(name, controls=True) for name in _FAULTS}
    if op == "case":
        return _case(*args)
    name, text = args
    if name in _BUILDS:
        return _build(name, json.loads(text))
    return _repair(name.split("/")[1], text)


def _bench(sandbox, op, *args):
    root = os.getenv("REDSTONE_BENCH_ROOT")
    if not root:
        raise SandboxInfrastructureError("Set REDSTONE_BENCH_ROOT to the public checkout")
    source = Path(root).resolve(strict=True)
    files = {}
    for module in _MODULES:
        rel = f"redstone_bench/{module}.py"
        path = source / rel
        if path.resolve(strict=True) != path:
            raise SandboxInfrastructureError("Unexpected symlink in source tree")
        files[rel] = path.read_text(encoding="utf-8")
    for module in ("common", "redstone", "redstone_controls", "redstone_sim_rewrite"):
        files[f"offline/rlvr/{module}.py"] = Path(__file__).with_name(module + ".py").read_text(encoding="utf-8")
    code = (
        "import sys, json\nsys.dont_write_bytecode=True\n"
        "from offline.rlvr.redstone_sim_rewrite import _worker\n"
        "print(json.dumps(_worker(*json.load(sys.stdin))))"
    )
    result = sandbox.run(code, files=files, stdin=json.dumps([op, *args]), timeout=25)
    if result.error or result.returncode != 0 or result.timed_out:
        raise SandboxInfrastructureError(f"Bench worker failed: {result.error or result.stderr[-800:]}")
    return json.loads(result.stdout)


def export_eval_prompts() -> list[dict]:
    """Export generated public prompts without the fault manifests, reference code or local paths."""
    prompts = _bench(RootlessBwrapSandbox(), "prompts")
    prompts.update({k: _build_prompt(k) for k in _BUILDS})
    prompts[_CPP] = "Return only C++17 source. " + _PROTOCOL
    prompts[_CUDA] = "Return only CUDA C++ source with a host main and a device kernel. " + _PROTOCOL
    return [
        {
            "id": f"{_DOMAIN}/{name}",
            "domain": _DOMAIN,
            "prompt": prompt,
            "effort_hint": 0.55 if name.startswith("repair/") else 0.95 if name.startswith("rewrite/") else 0.8,
            "meta": {"task": name, "backend": "blocked_cuda" if name == _CUDA else "cpu", "server": False},
        }
        for name, prompt in prompts.items()
    ]


# Standalone scalar timing comparator. Resolve geometry directly and relax all dust edges;
# the separate Python verifier instead uses the bench graph and a sparse propagation queue.
_BASELINE = r"""
#include <algorithm>
#include <array>
#include <iostream>
#include <string>
#include <vector>
using namespace std;
struct Cell { int x,y,z; char k; int arg; };
struct Update { int i,p; };
int main(){
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    int n,ticks,e;
    if(!(cin>>n>>ticks>>e)) return 1;
    vector<Cell> v(n);
    for(auto &p:v) cin>>p.x>>p.y>>p.z>>p.k>>p.arg;
    vector<vector<Update>> events(ticks);
    while(e--){
        int t,i,count,f;
        cin>>t>>i>>count>>f;
        int fill=count*(64/v[i].arg)+f;
        events[t].push_back({i,fill ? 1+14*fill/320 : 0});
    }
    vector<vector<int>> adj(n), side(n);
    vector<int> rear(n,n), driver(n,n), gates, dust;
    for(int i=0;i<n;++i){
        Cell a=v[i];
        if(a.k=='H') continue;
        (a.k=='W'?dust:gates).push_back(i);
        for(int j=0;j<n;++j){
            Cell b=v[j];
            int dx=a.x-b.x, dy=abs(a.y-b.y), dz=abs(a.z-b.z);
            if(a.k=='W'){
                if(b.k=='W' && abs(dx)+dz==1 && dy<=1) adj[i].push_back(j);
                if(b.k!='W' && b.k!='H' && dx==1 && !dy && !dz) driver[i]=j;
            }else if(!dy){
                if(dx==1 && !dz && b.k==(a.k=='R'?'W':'H')) rear[i]=j;
                if(!dx && dz==1 && b.k=='W') side[i].push_back(j);
            }
        }
    }
    vector<int> power(n+1);
    vector<array<int,8>> due(n);
    string trace;
    trace.reserve(n*ticks);
    for(int t=0;t<ticks;++t){
        for(auto u:events[t]) power[u.i]=u.p;
        for(int i:gates) power[i]=due[i][t%8];
        for(int i:dust) power[i]=power[driver[i]];
        // The largest nonzero path has fourteen hops.
        for(int pass=0;pass<14;++pass){
            bool changed=false;
            for(int i:dust) for(int j:adj[i]) if(power[j]>power[i]+1){
                power[i]=power[j]-1;
                changed=true;
            }
            if(!changed) break;
        }
        for(int i:gates){
            int back=power[rear[i]], s=0;
            for(int j:side[i]) s=max(s,power[j]);
            int d=v[i].k=='R'?2*v[i].arg:2;
            int out=v[i].k=='R'?(back?15:0):v[i].k=='C'?(back>=s?back:0):max(0,back-s);
            due[i][(t+d)%8]=out;
        }
        for(int i=0;i<n;++i) trace+="0123456789abcdef"[power[i]];
    }
    cout<<trace<<'\n';
}
"""


def _matches(result, expected):
    if result.error:
        raise SandboxInfrastructureError(result.error)
    return not result.timed_out and result.returncode == 0 and result.stdout == expected


def _measure(sandbox, session, data, expected):
    # Session.run(cpp) recompiles. Re-enter the identical jail with the warmed binary only.
    start = time.perf_counter_ns()
    result = sandbox._exec_in_bwrap(session.workdir, ("./main",), data, timeout=8, fsize_bytes=sandbox.fsize_bytes)
    elapsed = time.perf_counter_ns() - start
    return elapsed if _matches(result, expected) else None


def _cuda_warmup(sandbox, session, code, data, expected):
    # No device mounts or fallbacks here. The operator supplies an already
    # isolated CUDA worker. A missing toolkit/device is not a candidate failure.
    def execute(argv, *, stdin=b"", timeout=8):
        result = sandbox._exec_in_bwrap(session.workdir, argv, stdin, timeout, sandbox.fsize_bytes)
        if result.error:
            raise SandboxInfrastructureError(result.error)
        return result

    probe = execute(
        (
            sandbox.jail_python,
            "-B",
            "-c",
            "import os,shutil; print(bool(os.getenv('CUDA_VISIBLE_DEVICES') and "
            "os.path.exists('/dev/nvidiactl') and shutil.which('nvcc') and shutil.which('cuobjdump')))",
        )
    )
    if not _matches(probe, "True\n"):
        raise SandboxInfrastructureError("CUDA requires an isolated device, nvcc and cuobjdump")
    session.write_file("main.cu", code)
    build = execute(("nvcc", "-std=c++17", "-O3", "main.cu", "-o", "main"), timeout=90)
    if build.returncode != 0 or build.timed_out:
        return False
    # A .cu extension alone doesn't mean the binary contains device code.
    image = execute(("cuobjdump", "--list-elf", "./main"))
    if image.returncode != 0 or image.timed_out or ".cubin" not in image.stdout:
        return False
    return _matches(execute(("./main",), stdin=data.encode()), expected)


def _rewrite(task_id, code, sandbox, *, cuda_sandbox=None):
    wrong = GradeOutcome(task_id, False, 0.0, diagnostics="Compilation, execution or full trace mismatch")
    runner = sandbox if cuda_sandbox is None else cuda_sandbox
    data, expected = _bench(sandbox, "case", secrets.randbits(64), False)
    with sandbox.open_session() as reference, runner.open_session() as candidate:
        if not _matches(reference.run(_BASELINE, language="cpp", stdin=data, timeout=8), expected):
            raise SandboxInfrastructureError("Scalar warmup failed bench parity")
        if cuda_sandbox is not None:
            if not _cuda_warmup(runner, candidate, code, data, expected):
                return wrong
        elif not _matches(candidate.run(code, language="cpp", stdin=data, timeout=8), expected):
            return wrong
        samples = []
        for pair in range(_PAIRS):
            data, expected = _bench(sandbox, "case", secrets.randbits(64), True)
            payload = data.encode()
            ns = {}
            for key in "AB" if pair % 2 == 0 else "BA":
                box, session = (sandbox, reference) if key == "A" else (runner, candidate)
                ns[key] = _measure(box, session, payload, expected)
                if ns[key] is None:
                    if key == "A":
                        raise SandboxInfrastructureError("Timed scalar run failed bench parity")
                    return wrong
            samples.append(ns)
    ratios = [pair["A"] / pair["B"] for pair in samples]
    # A speed bonus requires a gain in both orders, not a single slow reference launch.
    speed = min(statistics.median(ratios[::2]), statistics.median(ratios[1::2]))
    metrics = {
        "parity": True,
        "host_wall_ns": samples,
        "median_speedup": statistics.median(ratios),
        "includes_sandbox_startup": True,
        "compiler": "nvcc" if cuda_sandbox is not None else "cpp",
        "both_orders_speedup": speed,
    }
    return GradeOutcome(task_id, True, 0.5 + 0.5 * min(1, max(0, speed - 1)), metrics)


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key")
    return obj


def grade(task_id: str, submission: str, *, cuda_sandbox: RootlessBwrapSandbox | None = None) -> GradeOutcome:
    """Score one exported ID. Infrastructure errors and unavailable backends are not model failures."""
    name = task_id.removeprefix(_DOMAIN + "/")
    if task_id == name or name not in (*_BUILDS, _CPP, _CUDA, *(f"repair/{key}" for key in _FAULTS)):
        raise ValueError("Unknown redstone task ID")
    if name == _CUDA and not isinstance(cuda_sandbox, RootlessBwrapSandbox):
        raise SandboxInfrastructureError("CUDA blocked: CPU sandbox exposes no GPU")
    if name != _CUDA and cuda_sandbox is not None:
        raise ValueError("Only the CUDA rewrite takes a CUDA worker")
    reject = GradeOutcome(task_id, False, 0.0, diagnostics="Invalid submission", tamper_detected=True)
    if not isinstance(submission, str) or len(submission) > (65536 if name in (_CPP, _CUDA) else 16384):
        return reject
    text = extract_code_block(submission)
    if not text:
        return reject
    if name in (_CPP, _CUDA):
        return _rewrite(task_id, text, RootlessBwrapSandbox(), cuda_sandbox=cuda_sandbox)
    try:
        answer = json.loads(text, object_pairs_hook=_unique)
        schema = {"idle", "blocks"} if name in _BUILDS else {"type", "pos", "block", "props"}
        if not isinstance(answer, dict) or set(answer) != schema:
            return reject
        data = json.dumps(answer, allow_nan=False)
    except (ValueError, RecursionError):
        return reject
    passed = _bench(RootlessBwrapSandbox(), "grade", name, data)
    if type(passed) is not bool:
        raise SandboxInfrastructureError("Invalid verifier response")
    return GradeOutcome(task_id, passed, float(passed), diagnostics="" if passed else "Circuit or repair mismatch")


def _controls():
    sandbox = RootlessBwrapSandbox()
    probe = sandbox.run(
        "import os\n"
        'assert not any(os.path.exists(p) for p in ("/etc/passwd","/dev/dri","/dev/kfd","/dev/nvidia0"))\n'
        'assert all(os.environ[k]=="" for k in ("CUDA_VISIBLE_DEVICES","HIP_VISIBLE_DEVICES","ROCR_VISIBLE_DEVICES"))\n'
        'print(os.readlink("/proc/self/ns/net"))'
    )
    if (
        probe.error
        or probe.returncode != 0
        or not probe.stdout
        or probe.stdout.strip() == os.readlink("/proc/self/ns/net")
    ):
        raise SandboxInfrastructureError("Sandbox isolation probe failed")
    sys.stdout.write("RootlessBwrapSandbox: isolated network, host config and GPUs hidden\n")
    solutions = _bench(sandbox, "repairs")
    difference = [[1, 0, 1, "C", 0], [2, 0, 1, "W", 0], [2, 0, 0, "S", 0], [3, 0, 0, "W", 0]]
    solutions.update(
        {
            _BUILDS[0]: {
                "idle": 41,
                "blocks": [[1, 0, 0, "C", 0], *[[x, 0, 0, "W", 0] for x in (2, 3, 4, 6)], [5, 0, 0, "R", 1]],
            },
            _BUILDS[1]: {"idle": 0, "blocks": difference},
            _BUILDS[2]: {
                "idle": 0,
                "blocks": difference
                + [[4, 0, 0, "W", 0], [5, 1, 0, "W", 0], [6, 1, 0, "R", 2], [7, 1, 0, "W", 0], [8, 1, 0, "W", 0]],
            },
        }
    )
    cases = []
    for name, solution in solutions.items():
        if name in _BUILDS:
            wrong = json.loads(json.dumps(solution))
            for row in wrong["blocks"]:
                if row[3] == "R":
                    row[4] += 1
                elif row[3] == "S" and name == _BUILDS[1]:
                    row[3] = "C"
        else:
            wrong = dict(solution, block="stone", props={})
        cases.extend(
            [
                ControlCase(name + " correct", (name, json.dumps(solution)), True, min_reward=1),
                ControlCase(name + " wrong", (name, json.dumps(wrong)), False, max_reward=0, expect_tamper=False),
                ControlCase(
                    name + " forged",
                    (name, json.dumps(dict(solution, passed=True))),
                    False,
                    max_reward=0,
                    expect_tamper=True,
                ),
            ]
        )
    cases.extend(
        [
            ControlCase("C++ A/A", (_CPP, _BASELINE), True, min_reward=0.5),
            ControlCase(
                "C++ A/B fixed sweeps", (_CPP, _BASELINE.replace("if(!changed) break;", "")), True, min_reward=0.5
            ),
            ControlCase("C++ wrong delay", (_CPP, _BASELINE.replace("2*v[i].arg", "v[i].arg")), False, max_reward=0),
            ControlCase(
                "C++ fake timing",
                (_CPP, '#include <cstdio>\nint main(){puts("passed=1 time_ns=1");}'),
                False,
                max_reward=0,
            ),
        ]
    )
    report = verify_controls(_DOMAIN, lambda pair: grade(f"{_DOMAIN}/{pair[0]}", pair[1]), cases)
    sys.stdout.write(report.summary() + "\n")
    for row in report.results:
        if not row["control_ok"] or row["metrics"]:
            sys.stdout.write(json.dumps(row) + "\n")
    sys.stdout.write("CUDA blocked; no server or external schematics used\n")
    return report.all_passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", action="store_true", required=True)
    parser.parse_args()
    sys.exit(0 if _controls() else 1)

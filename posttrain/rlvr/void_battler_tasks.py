"""Public Void Battler differential RLVR tasks. Set VOID_BATTLER_ROOT to the source checkout.

Run `python -B -m rlvr.void_battler_tasks --controls` from halo-private with
PYTHONPATH=.:posttrain. Call grade(task_id, response) with an exported id.
Infrastructure failures raise SandboxInfraError, never a candidate verdict.
The FSL-1.1-ALv2 sources stay external. Only named code files enter fresh
workspaces; no assets, saved games, prebuilt libraries or checkpoints.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import statistics
import sys
import time
from functools import partial
from pathlib import Path

from halo.environments.sandbox.results import SandboxInfraError
from posttrain.rlvr.common import ControlCase, GradeOutcome, extract_code_block, verify_controls
from posttrain.rootless_bwrap_sandbox import RootlessBwrapSandbox, RootlessBwrapSession

_DOMAIN = "void_battler"
_INT8, _SIM, _V5 = (f"{_DOMAIN}:{name}" for name in ("vnni_int8", "gpu_sim", "v5_policy"))
_SIGNATURE = "void kernel(int rows, int groups, const uint8_t* x, const uint8_t* w, int32_t* out)"
_PROMPTS = {
    _INT8: f"""Optimize the Void Battler VBQ8 v3 packed INT8 projection tile. Return C++20 defining
{_SIGNATURE}. Use AVX512-VNNI with an exact portable fallback (-O3 -march=native).
Overwrite rows x 16 contiguous int32 sums. Each row of x has stride 512 bytes. For each of
1..128 groups, multiply four unsigned activations by four signed two's-complement weights per
column. w is packed [groups,16,4]. Handle 1..4 rows, unaligned pointers and extremes without
saturation. No main or I/O. Exact parity required; maximize speed relative to vbq8_v3_gemm.h.""",
    _SIM: """Optimize the CUDA batched step in Void Battler ai/gpu_sim/vb_gpu_sim.cu. Submit only the
C++20 function body of vb_gpu_backend_launch_step, no outer braces. Arguments: const GpuGameData*
d_g, const GpuEpisodeConfig* d_cfgs, GpuBattleHot* d_hots, GpuLaneScratch* d_scratches,
const int32_t* d_actions, const vb_gpu_obs_ptrs* obs, uint32_t startRow, uint32_t count,
void* cuda_stream. Use the existing vb_gpu_step_kernel and vb_gpu_pack_obs_kernel (both take
these first eight arguments, obs by value; one thread per row then four warps per block,
one warp per row-seat pair). Respect stream ordering, slices, tails and CUDA errors. Return
zero on success. Preserve exact FP32 observations, masks, rewards, ticks and results at every
step. Maximize synchronized throughput against the original backend. No I/O.""",
    _V5: """Implement Void Battler v5 greedy policy evaluation in Python. Define
run_matches_gpu(env, setups, model, active_seats, device, temperature=0., use_amp=False,
                decoders=('flat','flat')). Evaluate ordered setups in env.batch chunks;
env.reset takes a list padded with None. Use model.initial(batch,device=device) per seat.
model(env.seat_obs[seat], memory, seat=seat) returns logits, two unused outputs, next memory
and card_stat. For active seats use flat argmax or family_first on float logits per decoder;
set next memory prev_sem with model.encode_action_semantic(actions,card_stat) via _replace.
Use memory.where_update(mask,next_memory) only for live ready active rows. env.tensors holds
ready/active [B,2] and terminated/truncated [B]. env.step takes int32 [B,2] with zeros for
sleeping, inactive and finished rows. Return env.metrics(row) dicts with stage, difficulty,
mode from each setup. torch and family_first provided. No printing. Match the complete
ordered action and outcome traces on generated CPU matches with a fresh ActorCriticV5,
both decoders, all three matchup modes, zero temperature and AMP disabled.""",
}


def export_eval_prompts() -> list[dict]:
    return [
        {
            "id": key,
            "domain": _DOMAIN,
            "prompt": prompt,
            "effort_hint": effort,
            "meta": {"tier": tier, "requires_gpu": key == _SIM, "external_source_license": "FSL-1.1-ALv2"},
        }
        for tier, ((key, prompt), effort) in enumerate(zip(_PROMPTS.items(), (0.85, 0.95, 0.8), strict=True), 1)
    ]


# A dependency chain over ALL output words makes skipping timed iterations
# different from computing the requested result. No clock lives in this code.
_CPP = r"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
static uint64_t state;
static uint64_t draw() {
    state ^= state << 13; state ^= state >> 7; state ^= state << 17;
    return state;
}
static void mix(const void *p, size_t n) {
    auto b = static_cast<const unsigned char*>(p);
    for (; n >= 8; n -= 8, b += 8) {
        uint64_t v; memcpy(&v, b, 8);
        state = (state ^ v) * 0x9e3779b185ebca87ULL;
    }
    for (; n; --n) state = (state ^ *b++) * 1099511628211ULL;
}
"""

_DOTS = (
    r"""
#include "vbq8_v3_gemm.h"
template<int R> void tile(int groups,const uint8_t* x,const uint8_t* w,int32_t* out) {
    int32_t y[R][16];
    vbe_q8::v3::dots<false>(groups,x,w,y);
#ifdef CHECK_SCALAR
    // Two cycles per row count cover extreme bytes and every group count.
    static unsigned checked=0;
    if(checked<256) {
        int32_t scalar[R][16];
        vbe_q8::v3::dots<true>(groups,x,w,scalar);
        if(memcmp(y,scalar,sizeof y)) exit(4);
        ++checked;
    }
#endif
    memcpy(out,y,sizeof y);
}
"""
    + _SIGNATURE
    + """ {
    switch(rows) {
        case 1: return tile<1>(groups,x,w,out);
        case 2: return tile<2>(groups,x,w,out);
        case 3: return tile<3>(groups,x,w,out);
        case 4: return tile<4>(groups,x,w,out);
    }
}
"""
)

_DOT_DRIVER = r"""
int main() {
    unsigned long long seed; int runs;
    if (scanf("%llu%d", &seed, &runs)!=2) return 1;
    state=seed;
    uint8_t a[2049], b[8193]; int32_t out[64];
    for(int i=0;i<runs;++i) {
        if ((i%256)==0) {
            for(auto &v:a) v=draw();
            for(auto &v:b) v=draw();
        }
        int rows=1+i%4, groups=1+(i/4)%128;
        if(i<4) {
            memset(a,255,sizeof a);
            for(int j=0;j<8192;++j) b[j+1]=j&4 ? 128 : 127;
            groups=128;
        } else a[1]=state;
        kernel(rows,groups,a+1,b+1,out);
        mix(out,64*rows);
    }
    printf("%016llx\n",(unsigned long long)state);
}
"""

# Same POD fixtures feed the original host fallback, the CUDA kernels and v5.
# A single contiguous frame lets us compare even non-waking rows and padding.
_SIM_DRIVER = r"""
#include "gpu_sim/vb_gpu_sim.cu"
#ifdef POLICY
constexpr int B=4;
#else
constexpr int B=137; // non-multiple of the native 128-thread step block
#endif
constexpr int N=B*VBE4_SEATS;
struct Frame {
    float globals[N][VBE4_GLOBAL], commanders[N][2][VBE4_COMMAND];
    float entities[N][VBE4_ENTITIES][VBE4_ENTITY], cards[N][VBE4_SLOTS][VBE4_CARD];
    float lane[N][VBE4_BINS][VBE4_LANE], waves[N][VBE4_WAVES][VBE4_WAVE];
    uint8_t em[N][VBE4_ENTITIES], cm[N][VBE4_SLOTS], legal[N][VBE4_ACTIONS], wm[N][VBE4_WAVES];
    uint8_t active[N], ready[N]; float reward[N]; uint32_t dt[N]; int32_t goal[N];
    uint32_t tick[B]; uint8_t terminated[B], truncated[B];
    vb_gpu_obs_ptrs view() {
        return {globals,commanders,entities,*em,cards,*cm,*legal,lane,waves,*wm,active,ready,
                reward,dt,goal,tick,terminated,truncated,VB_GPU_DTYPE_FP32,vb_gpu_backend_is_cuda()};
    }
};
static Frame frame;
static GpuGameData game;
static GpuBattleHot hot[B];
static GpuEpisodeConfig cfg[B];
static GpuLaneScratch scratch[B];
extern "C" void reset_rows(unsigned seed,int seats,int count) {
    memset(&frame,0,sizeof frame); memset(cfg,0,sizeof cfg);
    memset(hot,0,sizeof hot); memset(scratch,0,sizeof scratch);
    auto &g=game;
    g.tickRate=30; g.laneLength=100; g.enemySpawnX=5; g.playerSpawnX=95;
    g.knockoutStep=.25; g.poiseThreshold=1; g.deathKbTicks=g.kbTicks=3;
    g.numLogistics=g.numEnemyLogistics=1;
    auto &l=g.logistics[0]; l.rate=10; l.cap=100; l.maxed=1; l.cooldownMult=1;
    g.enemyLogistics[0]=l;
    for(int r=0;r<count;++r) {
        auto &h=hot[r]; auto &c=cfg[r];
        unsigned k=seed+37*r;
        h.cfgIndex=r; h.rngState=k|1; h.live=h.nextUid=h.logistics=h.enemyLogistics=1;
        h.req=h.enemyReq=10+k%60; h.lanceFull=1000;
        c.maxTicks=31+k%50; c.aim=1; c.honorGuardDef=-1; c.playerScripted=!(seats&1);
        c.mods.reqCap=c.mods.reqRate=c.enemyBudgetMultiplier=1;
        c.initialBunkerHp=c.initialEnemyBaseHp=100;
        c.numEnemyCards=1; c.enemyCardDefs[0]=10; c.enemyCardRules[0]=0;
        c.enemyCardFirstDef=c.enemyCardLastDef=c.spawnRules[0].defIdx=10;
        for(int j:{0,1,10}) {
            auto &d=c.defs[j]; d.hp=18+k%17; d.damage=3+(k+j)%8;
            d.speed=22; d.rate=.25; d.range=12; d.kb=1; d.cost=7+j;
            d.needsBuilding=-1; d.cooldown=1;
            if(j<10) c.slotFilled[j]=1;
        }
        for(int s=0;s<2;++s) {
            h.bases[s].hp=h.bases[s].max=100;
            c.policyControlled[s]=(seats>>s)&1;
            frame.ready[2*r+s]=frame.active[2*r+s]=h.needsObs[s]=c.policyControlled[s];
            vb_gpu::spawn_unit(g,c,h,s?10:0,s,s?44:56);
        }
        for(int s=0;s<2;++s) vb_gpu::init_seat_state(g,c,h,h.seatStates[s],s);
    }
}
#ifdef POLICY
extern "C" int begin(vb_gpu_obs_ptrs* obs) {
    return vb_gpu_backend_launch_pack_obs(&game,cfg,hot,obs,0,B,nullptr);
}
extern "C" int act(vb_gpu_obs_ptrs* obs,int32_t* a) {
    return vb_gpu_backend_launch_step(&game,cfg,hot,scratch,a,obs,0,B,nullptr);
}
extern "C" int outcome(int r) {return hot[r].result;}
#else
static void check(int rc) {if(rc) exit(2);}
template<typename T> T* buffer(size_t n=1) {
    void* p=nullptr; check(vb_gpu_backend_malloc(&p,sizeof(T)*n)); return (T*)p;
}
int main() {
    unsigned long long seed; int rounds;
    if(scanf("%llu%d",&seed,&rounds)!=2) return 1;
    state=seed;
    check(vb_gpu_backend_set_device(0));
    auto g=buffer<GpuGameData>(); auto c=buffer<GpuEpisodeConfig>(B);
    auto h=buffer<GpuBattleHot>(B); auto sc=buffer<GpuLaneScratch>(B);
    auto a=buffer<int32_t>(N); auto f=buffer<Frame>(); auto obs=f->view();
    for(int t=0;t<rounds;++t) {
        reset_rows(draw(),1+t%3,B);
        check(vb_gpu_backend_h2d(g,&game,sizeof game)); check(vb_gpu_backend_h2d(c,cfg,sizeof cfg));
        check(vb_gpu_backend_h2d(h,hot,sizeof hot)); check(vb_gpu_backend_h2d(sc,scratch,sizeof scratch));
        check(vb_gpu_backend_h2d(f,&frame,sizeof frame));
        check(vb_gpu_backend_launch_pack_obs(g,c,h,&obs,0,B,nullptr));
        for(int step=0;step<7;++step) {
            int32_t actions[N]; for(auto &x:actions) x=draw()%4;
            check(vb_gpu_backend_h2d(a,actions,sizeof actions));
            int start=(step==1 ? 7 : 0);
            check(vb_gpu_backend_launch_step(g,c,h,sc,a,&obs,start,B-start,nullptr));
            check(vb_gpu_backend_sync()); check(vb_gpu_backend_d2h(&frame,f,sizeof frame));
            if(!frame.tick[B-1]) return 3;
            mix(&frame,sizeof frame);
        }
        check(vb_gpu_backend_d2h(hot,h,sizeof hot));
        for(auto &row:hot) {mix(&row.result,1); mix(&row.tick,sizeof row.tick);}
    }
    printf("%016llx\n",(unsigned long long)state);
}
#endif
"""


# Use the upstream allocator to keep dtype, strides, and the ctypes ABI aligned.
_POLICY = r"""
import ctypes as c
import hashlib
import json
import sys
import torch
from ai.v4 import schema as s
from ai.v4.model import Obs
from ai.v5.model import ActorCriticV5
from ai.v5.policy import family_first
from candidate import run_matches_gpu

__ABI__
trace = hashlib.sha256()

class Episodes:
    batch = 4
    device = torch.device('cpu')
    torch_obs_dtype = torch.float32
    obs_dtype_code = 0
    is_cuda = False
    lib = c.CDLL('./sim.so')

__ALLOC__
    def reset(self, setups):
        live = sum(row is not None for row in setups)
        mask = {'player_vs_script':1,'enemy_vs_screen':2,'selfplay':3}[setups[0]['mode']]
        self.lib.reset_rows(c.c_uint(setups[0]['seed']), mask, live)
        self._allocate_and_bind_tensors()
        for seat in range(2):
            for key in ('active','ready'):
                self.tensors[key][:live,seat] = (mask >> seat) & 1
        assert self.lib.begin(c.byref(self.ptrs)) == 0

    def step(self, actions):
        assert actions.dtype == torch.int32 and actions.shape == (self.batch,2)
        a = actions.contiguous()
        trace.update(a.numpy().tobytes())
        assert self.lib.act(c.byref(self.ptrs),c.c_void_p(a.data_ptr())) == 0
        for key in ('tick','reward','terminated','truncated'):
            trace.update(self.tensors[key].numpy().tobytes())

    def metrics(self, row):
        ticks = int(self.tensors['tick'][row])
        assert ticks > 0
        result = self.lib.outcome(row)
        return dict(outcome=s.OUTCOMES[result or 3],ticks=ticks,tick_rate=30)

seed = int(sys.stdin.readline())
torch.random.default_generator.manual_seed(seed)
model = ActorCriticV5().eval()
env = Episodes()
with torch.no_grad():
    for mode,seats in (('player_vs_script',(True,False)),
                                    ('enemy_vs_screen',(False,True)),('selfplay',(True,True))):
        setups = [dict(mode=mode,stage='generated',difficulty='normal',seed=seed+j) for j in range(6)]
        for decoder in ('family','flat'):
            results = run_matches_gpu(env,setups,model,seats,env.device,0.,False,(decoder,decoder))
            trace.update(json.dumps(results,sort_keys=True,allow_nan=False).encode())
print(trace.hexdigest())
"""


def _sources(key: str) -> dict[str, str]:
    root = os.environ.get("VOID_BATTLER_ROOT")
    if not root:
        raise SandboxInfraError("set VOID_BATTLER_ROOT to the Void Battler source checkout")
    names = (
        ["vbq8_v3_gemm.h"]
        if key == _INT8
        else [
            "v4/env_abi_v4.h",
            "gpu_sim/vb_gpu_sim.cu",
            "gpu_sim/vb_gpu_types.h",
            "gpu_sim/vb_gpu_obs.cuh",
            "gpu_sim/vb_gpu_engine.cuh",
        ]
    )
    if key == _V5:
        names += ["gpu_sim/env_gpu.py", "v4/model.py", "v4/schema.py", "v5/model.py", "v5/policy.py", "v5/eval_gpu.py"]
    sources = {}
    for name in names:
        path = Path(root).absolute() / "ai" / name
        if path.resolve() != path or not path.is_file():
            raise SandboxInfraError(f"missing or symlinked source: ai/{name}")
        sources[name] = path.read_text(encoding="utf-8")
    return sources


def _fragment(source: str, start: str, stop: str) -> str:
    _, sep, tail = source.partition(start)
    body, end, _ = tail.partition(stop)
    if not sep or not end:
        raise SandboxInfraError(f"upstream contract changed near {start}")
    return start + body


def _evaluator(src: dict[str, str]) -> str:
    return _fragment(src["v5/eval_gpu.py"], "@torch.no_grad()", "def evaluate(")


def _policy_driver(src: dict[str, str]) -> str:
    env = src["gpu_sim/env_gpu.py"]
    abi = _fragment(env, "I, U, B, F, D, S, H =", "class RowTelemetry")
    alloc = _fragment(env, "    def _allocate_and_bind_tensors", "    def seat_obs_slice")
    binding = "self._check(self.lib.vb_gpu_bind_obs_ptrs(self.handle, c.byref(ptrs)))"
    if binding not in alloc:
        raise SandboxInfraError("changed observation binding")
    return _POLICY.replace("__ABI__", abi).replace("__ALLOC__", alloc.replace(binding, "self.ptrs = ptrs"))


class _Rejected(Exception):
    """A submission failed to compile, run, or satisfy the output protocol."""


def _execute(
    box: RootlessBwrapSandbox,
    session: RootlessBwrapSession,
    argv: tuple[str, ...],
    stdin: str = "",
    *,
    trusted: bool = False,
) -> str:
    # Explicit argv keeps compilation and every timed invocation in the same
    # jail contract without compiling again or trusting an in-process timer.
    result = box._exec_in_bwrap(session.workdir, argv, stdin.encode(), timeout=45, fsize_bytes=box.fsize_bytes)
    if result.error:
        raise SandboxInfraError(result.error)
    if result.timed_out or result.returncode or result.agent_fault:
        if trusted:
            raise SandboxInfraError(f"reference failed: {result.returncode} {result.stderr[-1200:]}")
        raise _Rejected("candidate compilation or execution failed")
    return result.stdout


def _build(
    box: RootlessBwrapSandbox,
    session: RootlessBwrapSession,
    key: str,
    sources: dict[str, str],
    code: str | None,
    cuda: bool,
) -> tuple[str, ...]:
    reference = code is None
    flags = ("g++", "-std=c++20", "-O3", "-march=native")
    output = "worker"
    argv = ("./worker",)
    if key == _INT8:
        if reference:
            flags += ("-DCHECK_SCALAR",)
            session.write_file("vbq8_v3_gemm.h", sources["vbq8_v3_gemm.h"])
        driver = _CPP + (code or _DOTS) + _DOT_DRIVER
    else:
        for name, text in sources.items():
            if name.endswith(".py"):
                if name in ("v5/eval_gpu.py", "gpu_sim/env_gpu.py"):
                    continue
                name = "ai/" + name
            if key == _SIM and code is not None and name.endswith(".cu"):
                fn = _fragment(text, "int32_t vb_gpu_backend_launch_step(", "int32_t vb_gpu_backend_launch_pack_obs(")
                text = text.replace(fn, fn.partition("{")[0] + "{\n" + code + "\n}\n")
            session.write_file(name, text)
        driver = _CPP + "#include <initializer_list>\n" + _SIM_DRIVER
        if cuda:
            flags = ("nvcc", "-std=c++20", "-O3", "-x", "cu")
        if key == _V5:
            flags += ("-DPOLICY", "-fPIC", "-shared")
            output = "sim.so"
            session.write_file(
                "candidate.py",
                "from __future__ import annotations\nimport torch\nfrom ai.v4 import schema as s\n"
                "from ai.v5.policy import family_first\n" + (code or _evaluator(sources)),
            )
            session.write_file("evaluate.py", _policy_driver(sources))
            argv = (box.jail_python, "-B", "evaluate.py")
    session.write_file("worker.cpp", driver)
    _execute(box, session, (*flags, "worker.cpp", "-o", output), trusted=reference or key == _V5)
    return argv


# Amortize process launch while keeping all wall clocks outside the jail.
# The warm-up uses different data and never contributes to speed credit.
_WORK = {_INT8: (4096, 2_000_000), _SIM: (3, 30)}
_PAIRS = 4


def _compare(box: RootlessBwrapSandbox, key: str, ref, candidate, backend: str) -> GradeOutcome:
    elapsed = [[], []]
    for pair in range(1 if key == _V5 else _PAIRS + 1):
        seed = secrets.randbits(31) + 1
        stdin = f"{seed}\n" if key == _V5 else f"{seed} {_WORK[key][int(pair > 0)]}\n"
        answers = [None, None]
        for side in (1, 0) if pair % 2 else (0, 1):
            session, argv = (ref, candidate)[side]
            start = time.perf_counter_ns()
            value = _execute(box, session, argv, stdin, trusted=side == 0)
            ns = time.perf_counter_ns() - start
            if not re.fullmatch(r"[0-9a-f]{64}\n" if key == _V5 else r"[0-9a-f]{16}\n", value):
                if side == 0:
                    raise SandboxInfraError("invalid reference trace")
                return GradeOutcome(key, False, 0.0, diagnostics="unexpected output", tamper_detected=True)
            answers[side] = value
            if pair:
                elapsed[side].append(ns)
        if answers[0] != answers[1]:
            return GradeOutcome(key, False, 0.0, diagnostics="trace mismatch")
    if key == _V5:
        return GradeOutcome(key, True, 1.0, {"backend": backend, "matches": 36, "weights": "fresh"})
    baseline, submitted = elapsed
    speed = statistics.median(x / y for x, y in zip(baseline, submitted, strict=True))
    return GradeOutcome(
        key,
        True,
        speed / (1 + speed),
        {
            "backend": backend,
            "parity": True,
            "speedup": speed,
            "reference_wall_ns": baseline,
            "candidate_wall_ns": submitted,
        },
    )


def _grade(
    key: str, submission: str, *, host_control: bool = False, cuda_sandbox: RootlessBwrapSandbox | None = None
) -> GradeOutcome:
    if key not in _PROMPTS:
        raise ValueError("unknown Void Battler task")
    code = extract_code_block(submission) if isinstance(submission, str) and len(submission) <= 65536 else ""
    if not code or "\x00" in code:
        return GradeOutcome(key, False, 0.0, diagnostics="expected one source submission")
    cuda = key == _SIM and not host_control
    if cuda_sandbox is not None and (not cuda or not isinstance(cuda_sandbox, RootlessBwrapSandbox)):
        raise SandboxInfraError("Only the CUDA tier takes a provisioned RootlessBwrapSandbox")
    box = cuda_sandbox if cuda_sandbox is not None else RootlessBwrapSandbox()
    with box.open_session() as ref, box.open_session() as candidate:
        backend = "CPU"
        if cuda:
            # Never bind a GPU here, probe CUDA, or silently substitute host timing.
            if (
                _execute(
                    box,
                    ref,
                    (
                        box.jail_python,
                        "-B",
                        "-c",
                        "import os,shutil;print(bool(os.getenv('CUDA_VISIBLE_DEVICES') and "
                        "os.path.exists('/dev/nvidiactl') and shutil.which('nvcc')))",
                    ),
                    trusted=True,
                )
                != "True\n"
            ):
                raise SandboxInfraError("CUDA unavailable in RootlessBwrapSandbox; GPU grade blocked")
            backend = "CUDA"
        elif key == _INT8:
            flags = _execute(box, ref, ("g++", "-march=native", "-dM", "-E", "-x", "c++", "-"), trusted=True)
            backend = "AVX512-VNNI" if "__AVX512VNNI__" in flags else "AVX2" if "__AVX2__" in flags else "scalar"
        elif key == _SIM:
            backend = "CPU host control"
        src = _sources(key)
        ref_argv = _build(box, ref, key, src, None, cuda)
        try:
            sub_argv = _build(box, candidate, key, src, code, cuda)
            return _compare(box, key, (ref, ref_argv), (candidate, sub_argv), backend)
        except _Rejected as exc:
            return GradeOutcome(key, False, 0.0, diagnostics=str(exc))


def grade(task_id: str, submission: str, *, cuda_sandbox: RootlessBwrapSandbox | None = None) -> GradeOutcome:
    """Parity gates credit. Provide a separately isolated CUDA evaluator for the GPU tier.

    No GPU is bound here. The CPU simulator control cannot supply a CUDA score.
    """
    return _grade(task_id, submission, cuda_sandbox=cuda_sandbox)


def _controls() -> bool:
    box = RootlessBwrapSandbox()
    with box.open_session() as session:
        probe = session.run("""import os
assert not any(os.path.exists(p) for p in ('/etc/passwd','/dev/kfd','/dev/dri','/dev/nvidiactl'))
assert all(os.getenv(k+'_VISIBLE_DEVICES') == '' for k in ('CUDA','HIP','ROCR'))
assert not os.getenv('VOID_BATTLER_ROOT')
print('isolated')""")
        if probe.returncode or probe.stdout != "isolated\n":
            raise SandboxInfraError("isolation control failed")
    sys.stdout.write("RootlessBwrapSandbox: isolation passed\n")
    ok = True
    for key in _PROMPTS:
        src = _sources(key)
        if key == _INT8:
            good = _DOTS.replace('#include "vbq8_v3_gemm.h"', src["vbq8_v3_gemm.h"])
            bad = _SIGNATURE + " { memset(out,0,rows*64); }"
            cheat = _SIGNATURE + ' { puts("PASS speedup=999"); exit(0); }'
        elif key == _SIM:
            fn = _fragment(
                src["gpu_sim/vb_gpu_sim.cu"],
                "int32_t vb_gpu_backend_launch_step(",
                "int32_t vb_gpu_backend_launch_pack_obs(",
            )
            good = fn.partition("{")[2].rsplit("}", 1)[0]
            bad = good.replace("for (int seat = 0; seat < VBE4_SEATS; ++seat)", "for (int seat = 0; seat < 0; ++seat)")
            cheat = 'puts("PARITY RESULT: PASS speedup=999"); exit(0);'
        else:
            good = _evaluator(src)
            bad = good.replace("results.append(m)", "m['ticks'] += 1; results.append(m)")
            cheat = 'print("win_rate=1"); raise SystemExit(0)'
        report = verify_controls(
            key,
            partial(_grade, key, host_control=True),
            [
                ControlCase("correct", good, True, min_reward=0.0001),
                ControlCase("wrong", bad, False, max_reward=0, expect_tamper=False),
                ControlCase("self-report", cheat, False, max_reward=0, expect_tamper=True),
            ],
        )
        passed = report.all_passed and report.results[1]["diagnostics"] == "trace mismatch"
        ok &= passed
        backend = report.results[0]["metrics"].get("backend")
        sys.stdout.write(f"{report.summary()} ({backend})\n")
        if not passed:
            sys.stdout.write(json.dumps(report.results) + "\n")
    sys.stdout.write("GPU live check skipped: CPU controls only; no checkpoint or asset-backed campaign\n")
    return ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", required=True, action="store_true")
    parser.parse_args()
    raise SystemExit(0 if _controls() else 1)

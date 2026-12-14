#!/usr/bin/env python3
# SPDX-License-Identifier: FSL-1.1-ALv2
"""Thin Modal launcher for the pure C++20/CUDA sm_100a engine (ZERO PyTorch in runtime).

Two cleanly separated modes:
  --mode compile-cpu  ($0 GPU!): builds `sm100_stage1` with `nvcc -arch=sm_100a` against
                      pinned NVIDIA/cutlass v4.9.0 and reports exact PTXAS register/spill stats.
  --mode stage1-gpu   (1x B200, explicit approval required): runs the precompiled `sm100_stage1`
                      silicon benchmark & parity gate (0s JIT!).
"""

from __future__ import annotations

import pathlib
import subprocess
import sys

import modal

ENGINE_DIR = pathlib.Path(__file__).resolve().parent

app = modal.App("synhalo-sm100-engine-stage1")

# Base CUDA 13.0.3 + CUTLASS v4.9.0 image (cached layer — $0 GPU build!)
image = (
    modal.Image.from_registry("nvidia/cuda:13.0.3-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git", "make", "g++", "ninja-build")
    .run_commands(
        "git clone --depth 1 --branch v4.9.0 --filter=blob:none --sparse "
        "https://github.com/NVIDIA/cutlass.git /opt/cutlass && "
        "git -C /opt/cutlass sparse-checkout set "
        "include tools/util/include examples/common "
        "examples/72_blackwell_narrow_precision_gemm "
        "examples/75_blackwell_grouped_gemm "
        "examples/77_blackwell_fmha "
        "examples/81_blackwell_gemm_blockwise"
    )
    .add_local_dir(
        str(ENGINE_DIR),
        remote_path="/workspace/sm100_engine",
        ignore=["build/**", "*.o", "*.cubin", "*.ptx", "__pycache__/**"],
    )
)


def _compile_stage1() -> str:
    cmd = ["make", "-C", "/workspace/sm100_engine", "CUTLASS_DIR=/opt/cutlass", "-j8", "stage1"]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(proc.stdout, flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"nvcc sm_100a build failed with exit {proc.returncode}")
    return proc.stdout


VOL = modal.Volume.from_name("synhalo-public-v945")


@app.function(image=image, cpu=8.0, memory=32768, timeout=900, volumes={"/vol": VOL})
def compile_cpu_only(target: str = "stage1"):
    import shutil
    print(f"=== [$0 CPU] Compiling target={target} with nvcc 13.0 -arch=sm_100a ===", flush=True)
    subprocess.run(["nvcc", "--version"], check=True)
    cmd = ["make", "-C", "/workspace/sm100_engine", "CUTLASS_DIR=/opt/cutlass", "-j6", *target.split()]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert proc.stdout is not None
    for line in proc.stdout:
        s = line.rstrip("\n")
        if len(s) > 1200:
            s = s[:600] + " ...<snip>... " + s[-400:]
        print(s, flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"nvcc sm_100a build failed with exit {rc}")
    dst_dir = pathlib.Path("/vol/bin")
    dst_dir.mkdir(parents=True, exist_ok=True)
    staged_any = False
    for bname in ("sm100_stage1", "sm100_train"):
        bin_src = pathlib.Path("/workspace/sm100_engine/build") / bname
        if bin_src.exists():
            shutil.copy2(bin_src, dst_dir / bname)
            sz_mb = bin_src.stat().st_size / (1024 * 1024)
            print(f"=== [$0 CPU] Staged precompiled /vol/bin/{bname} ({sz_mb:.2f} MiB) ===", flush=True)
            staged_any = True
    # Verify rebuilt SASS: decode exact UTMALDG base vs UTCHMMA descriptor mask on fwd256 & bwd128!
    s1_bin = pathlib.Path("/workspace/sm100_engine/build/sm100_stage1")
    if s1_bin.exists():
        syms = subprocess.run(["cuobjdump", "--list-elf", str(s1_bin)], capture_output=True, text=True)
        sass_all = subprocess.run(["cuobjdump", "--dump-sass", str(s1_bin)], capture_output=True, text=True).stdout
        for kpat in ("fused_bwd_kernel", "forward_kernel", "7combineILb0", "dual_bwd_flatILb1", "gather_quant_bwd_one_flatILb1", "activation_fwdILb1", "unpack_teacher_matrixILb1ELb1"):
            lines = sass_all.splitlines()
            in_fn = False
            hits = []
            for idx, ln in enumerate(lines):
                if "Function :" in ln:
                    in_fn = (kpat in ln)
                    if in_fn:
                        hits.append(ln)
                elif in_fn:
                    if kpat in ("fused_bwd_kernel", "forward_kernel"):
                        if any(tok in ln for tok in ("UTMALDG", "UTCHMMA", "0x3f", "0x400", "0x800")) and any(tok in ln for tok in ("UTMALDG", "UTCHMMA", "LOP3", "UMOV", "USHF")):
                            hits.append(ln)
                    else:
                        if any(tok in ln for tok in ("LDG", "STG", "SHFL")):
                            hits.append(ln)
            print(f"=== [$0 CPU SASS CHECK: {kpat}] ({len(hits)} hits) ===\n" + "\n".join(hits[:35]), flush=True)
    if staged_any:
        VOL.commit()
    print(f"=== [$0 CPU] SM100a COMPILE CLEAN ({target}) ===", flush=True)


@app.function(image=image, gpu="B200:1", cpu=8.0, memory=65536, timeout=90, volumes={"/vol": VOL})
def run_stage1_b200():
    print("=== [1x B200] Running precompiled /vol/bin/sm100_stage1 (0s GPU compile!) ===", flush=True)
    VOL.reload()
    bin_path = pathlib.Path("/vol/bin/sm100_stage1")
    if not bin_path.exists():
        raise RuntimeError("Missing /vol/bin/sm100_stage1 — run --mode compile-cpu first ($0 GPU)")
    import os
    env = dict(os.environ, SM100_PROFILE_MOE="1")
    proc = subprocess.run(
        [
            str(bin_path),
            "--oracle", "/vol/oracle/oracle_stage1.safetensors",
            "--model-dir", "/vol/models/Inkling-2-Mini",
            "--fit-dir", "/vol/export/refit_v2_945",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    print(proc.stdout, flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"sm100_stage1 exited {proc.returncode}")


@app.function(image=image, cpu=4.0, memory=8192, timeout=120, volumes={"/vol": VOL})
def inspect_sass_cpu(kpat: str = "fused_bwd_kernel"):
    import re
    VOL.reload()
    sass = subprocess.run(["cuobjdump", "--dump-sass", "/vol/bin/sm100_stage1"], capture_output=True, text=True).stdout
    in_fn = False
    fn_lines = []
    for ln in sass.splitlines():
        if "Function :" in ln:
            in_fn = (kpat in ln)
        if in_fn:
            fn_lines.append(ln)
    print(f"=== {kpat}: {len(fn_lines)} SASS lines ===", flush=True)
    counts = {}
    special = []
    for ln in fn_lines:
        m = re.search(r"/\*[0-9a-f]+\*/\s+(?:@\S+\s+)?([A-Z0-9_.]+)", ln)
        if m:
            op = m.group(1)
            counts[op] = counts.get(op, 0) + 1
            if any(k in op for k in ("SETMAXNREG", "STL", "LDL", "CALL", "BPT", "HMMA", "UTCHMMA", "UTTMEM", "TLD", "TST", "MUFU", "ATOM", "RED")):
                special.append((len(special), ln.strip()))
    for k, v in sorted(counts.items(), key=lambda x: -x[1])[:40]:
        print(f"  {k:28s}: {v}")
    print(f"=== SETMAXNREG / STL / LDL / CALL / BPT lines ===", flush=True)
    spill_idxs = []
    for i, ln in enumerate(fn_lines):
        if any(k in ln for k in ("SETMAXNREG", "STL", "LDL", "CALL", "BPT")):
            print(f"  [{i:4d}] {ln.strip()}")
            if "STL" in ln or "LDL" in ln:
                spill_idxs.append(i)
    if spill_idxs:
        lo = max(0, spill_idxs[0] - 12)
        hi = min(len(fn_lines), spill_idxs[0] + 25)
        print(f"=== Context around first spill (line {spill_idxs[0]}) ===", flush=True)
        for i in range(lo, hi):
            print(f"  [{i:4d}] {fn_lines[i].strip()}")
        if len(spill_idxs) > 1:
            lo2 = max(0, spill_idxs[-1] - 12)
            hi2 = min(len(fn_lines), spill_idxs[-1] + 20)
            print(f"=== Context around last spill (line {spill_idxs[-1]}) ===", flush=True)
            for i in range(lo2, hi2):
                print(f"  [{i:4d}] {fn_lines[i].strip()}")
    # Also check fwd256 CALL/BPT count!
    in_f = False
    f_calls = 0
    f_bpts = 0
    f_lines = 0
    for ln in sass.splitlines():
        if "Function :" in ln:
            in_f = ("forward_kernel" in ln)
        elif in_f:
            f_lines += 1
            if "CALL." in ln: f_calls += 1
            if "BPT.TRAP" in ln: f_bpts += 1
    print(f"=== forward_kernel: lines={f_lines}, CALL={f_calls}, BPT.TRAP={f_bpts} ===", flush=True)


@app.local_entrypoint()
def main(mode: str = "compile-cpu", target: str = "stage1"):
    if mode == "compile-cpu":
        compile_cpu_only.remote(target=target)
    elif mode == "stage1-gpu":
        run_stage1_b200.remote()
    elif mode == "inspect-sass":
        inspect_sass_cpu.remote(kpat=target)
    else:
        raise SystemExit(f"Unsupported --mode {mode!r} (use compile-cpu, inspect-sass, or stage1-gpu)")

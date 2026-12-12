"""End-to-end guards for candidate isolation and exact final-answer transport."""

import concurrent.futures as cf
import os
import sys
import time
from pathlib import Path
from textwrap import dedent

import pytest

from halo.environments.registry import build_environment
from posttrain.rlvr import interface_tasks, public_repo_swe
from posttrain.rlvr.common import SandboxInfrastructureError, SandboxRunner
from posttrain.rlvr.halo_adapter import extract_code_block, register_synhalo_rlvr_environments
from posttrain.rootless_bwrap_sandbox import RootlessBwrapSandbox


def test_venv_without_host_path_mounts(tmp_path):
    runner = SandboxRunner()
    assert runner.use_bwrap()
    home = Path.home()
    omitted = [str(home / ".ssh"), str(Path(__file__).resolve().parents[2]), str(home / ".local/bin")]
    check = f"import os; assert not any(map(os.path.exists, {omitted!r}));print('isolated')"
    for path in (os.defpath, os.pathsep.join([str(home / "bin"), str(home / ".local/bin"), os.defpath])):
        result = runner.run([sys.executable, "-c", check], workdir=tmp_path, env={"PATH": path})
        assert result.returncode == 0 and result.stdout == b"isolated\n", result
    # The verifier must not let candidate stderr void its own episode.
    forged = "import sys;sys.exit('bwrap: execvp harmless: No such file or directory')"
    assert runner.run([sys.executable, "-c", forged], workdir=tmp_path).returncode == 1


class _MissingPython(SandboxRunner):
    def run(self, argv, **kwargs):
        if argv[0] == sys.executable:
            argv = ("missing-interpreter-control", *argv[1:])
        return super().run(argv, **kwargs)


def test_launch_failure_is_not_a_wrong_answer():
    runner = _MissingPython()
    iface = interface_tasks.InterfaceBenchEnv(runner=runner)
    task = iface.make_task("lru_cache", "python")
    code = interface_tasks.INTERFACE_CATALOG["lru_cache"].bundles["python"].reference_code
    with pytest.raises(SandboxInfrastructureError, match="execvp"):
        iface.grade(task, code)
    repo = public_repo_swe.PublicRepoSWEEnv(runner=runner)
    fixture = public_repo_swe.build_stacked_minikvdb_task()
    with pytest.raises(SandboxInfrastructureError, match="execvp"):
        repo.grade(fixture, fixture.gold_patch)


def test_crlf_preserves_diff_context_and_never_grades_retracted_blocks():
    fixture = public_repo_swe.build_stacked_minikvdb_task()
    response = "```diff\n" + fixture.gold_patch + "```"
    answer = extract_code_block(response.replace("\n", "\r\n"))
    assert public_repo_swe.extract_unified_diff(answer) == fixture.gold_patch
    assert public_repo_swe.PublicRepoSWEEnv().grade(fixture, answer).passed
    assert not extract_code_block(response + "\nI withdraw this submission.")
    assert not extract_code_block(response + "\n" + response)
    assert not extract_code_block("<think>" + response)
    assert not extract_code_block("<|content_text|>" + response)
    assert (
        extract_code_block("<|content_text|>" + response + "<|end_message|><|content_model_end_sampling|>") == answer
    )


def test_cutoff_stays_truncated():
    register_synhalo_rlvr_environments(override=True)
    env = build_environment("synhalo_algos", {"bench_scale": 0.01})
    ids, _ = env.reset(["case"])
    try:
        step = env.step(ids, ["```python\nprint(1)\n```"], [{"finish_reason": "length"}])[0]
        assert step.done and step.truncated and not step.info["completed"]
        assert step.trajectory.last_assistant_message().untrainable
        assert step.info["rlvr_diagnostics"] == "length_cutoff"
        assert env.rollout_metrics(step.trajectory)["episode/length_cutoff_turns"] == 1.0
    finally:
        env.cleanup(ids)
        env.close()


def test_rootless_cgroup_and_namespace_isolation(tmp_path):
    # Keep the load finite even on a misconfigured host. Check the real child cgroup before applying pressure.
    MEM, PIDS, OUT, FS = 128, 16, 65536, 1048576
    sb = RootlessBwrapSandbox(
        mem_limit_mb=MEM, tasks_max=PIDS, base_tmp_dir=str(tmp_path), max_capture_bytes=OUT, fsize_bytes=FS
    )
    forbidden = [
        str(Path.home() / ".ssh"),
        str(Path(__file__).resolve().parents[2]),
        "/dev/kfd",
        "/dev/dri",
        "/dev/nvidia0",
        "/etc/passwd",
        "/etc/hosts",
    ]
    with sb.open_session() as ss, cf.ThreadPoolExecutor(1) as pool:
        path = Path(ss.workdir)
        localenv = tuple(
            str(Path("/proc/self/ns", nm).stat().st_ino) for nm in ("user", "mnt", "ipc", "pid", "uts", "net")
        )
        code = f"""
    import os,time,resource,socket
    from pathlib import Path
    assert not any(Path(x).exists() for x in {forbidden!r})
    assert not any(os.environ.get(n)for n in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
    assert all(str(Path('/proc/self/ns',n).stat().st_ino)!=x for n,x in zip(('user','mnt','ipc','pid','uts','net'),{localenv!r}))
    assert [n for _,n in socket.if_nameindex()]==['lo']
    assert resource.getrlimit(resource.RLIMIT_FSIZE)==({FS},{FS})
    Path('ready').write_text(str(Path('/proc/self/ns/pid').stat().st_ino))
    for i in range(300):
     if Path('release').exists():break
     time.sleep(.01)
    print('isolated')"""
        future = pool.submit(ss.run, dedent(code), timeout=10)
        for _ in range(400):
            if (path / "ready").is_file() and (path / "ready").stat().st_size:
                break
            if future.done():
                raise AssertionError(future.result())
            time.sleep(0.01)
        ns = int((path / "ready").read_text())

        def visible(ns):
            for pp in Path("/proc").glob("[0-9]*"):
                try:
                    if pp.stat().st_uid == os.getuid() and (pp / "ns/pid").stat().st_ino == ns:
                        yield pp
                except (PermissionError, FileNotFoundError, ProcessLookupError):
                    pass

        child = next(visible(ns))
        cg = Path("/sys/fs/cgroup") / (child / "cgroup").read_text().strip().split("::")[-1].lstrip("/")
        caps = tuple((cg / key).read_text().strip() for key in ("memory.max", "memory.swap.max", "pids.max"))
        assert caps == (str(MEM << 20), "0", str(PIDS)), caps
        (path / "release").touch()
        r = future.result()
        assert r.returncode == 0 and r.stdout.strip() == "isolated", r
        # Finite allocation larger than the verified cap, never a runaway process.
        a = ss.run(f'data=bytearray({(MEM + 32) << 20});print("unexpected")', timeout=6)
        assert not a.error and not a.timed_out and a.returncode in (-9, 137) and "unexpected" not in a.stdout, a
        b = ss.run(
            dedent(
                f"""
    import os,time,signal,errno
    kids=[]
    try:
     for _ in range({PIDS + 4}):
      try: pid=os.fork()
      except OSError as err:
       assert err.errno==errno.EAGAIN and 0<len(kids)<{PIDS}
       print('EAGAIN',len(kids));break
      if pid==0:time.sleep(4);os._exit(0)
      kids.append(pid)
     else: raise AssertionError('no process cap')
    finally:
     for pid in kids: os.kill(pid,signal.SIGTERM);os.waitpid(pid,0)
    """
            ),
            timeout=6,
        )
        assert not b.error and b.returncode == 0 and b.stdout.startswith("EAGAIN "), b
        c = ss.run(f"import os;data=b'x'*{2 * FS};os.write(1,data);os.write(2,data)", timeout=6)
        assert not c.error and len(c.stdout) == OUT and len(c.stderr) == OUT, (len(c.stdout), len(c.stderr), c.error)
        d = ss.run(
            dedent("""
    import os,time
    from pathlib import Path
    pid=os.fork()
    if not pid:
     os.setsid();Path('setsid').write_text(str(Path('/proc/self/ns/pid').stat().st_ino))
    time.sleep(6)"""),
            timeout=1.5,
        )
        assert d.timed_out and (path / "setsid").is_file(), d
        childns = int((path / "setsid").read_text())
        for _ in range(30):
            if not list(visible(childns)):
                break
            time.sleep(0.05)
        assert not list(visible(childns))
        assert ss.run("print('ok')").stdout == "ok\n"

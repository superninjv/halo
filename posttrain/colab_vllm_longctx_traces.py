#!/usr/bin/env python3
"""Bootstrap, run, monitor, and sync multi-turn long-context (`256K` / `512K` / `1M`)
native `thinkingmachines/Inkling-2-Mini` (NVFP4 + FP8 KV) traces on a Colab Blackwell G4
(`sm_120`) session via `colab exec` + `colab upload` + `colab download` (zero `colab ssh`).

Key fail-closed guarantees:
  - Installed `colab_cli` renders remote notebook errors with CLI exit code 0; every
    `colab exec` call therefore wraps a fresh OS `python3 -u -` subprocess with a unique
    per-invocation 128-bit nonce terminal acknowledgement (`===COLAB_EXEC_DONE:<nonce>:RC=<rc>===`),
    requiring exactly one terminal ack with `RC=0` (and exactly one nonce-tagged JSON block).
  - End-to-end FD-pinned file identity (`O_NOFOLLOW` + `fstat(S_ISREG)` + `dir_fd` operations +
    `fsync` of file and parent directory) across upload verification, remote queue load,
    remote shard publication, and local `sync-shards`.
  - Production launches bind strictly to `build_longctx_multiturn_queue.py`'s
    `LONGCTX_QUEUE_RECEIPT.json`, verify text-to-ID equivalence against pinned `tokenizer.json`,
    screen decoded prompt/follow-up strings for secrets, require explicit `--smoke` for smoke
    runs, and enforce native production invariants (`temperature=1.0`, `top_p=1.0`,
    `effort in {xhigh, max}`, `min_turns >= 2`, `min_keep_tokens >= 131072`, `asst_frac >= 0.85`).
  - Run-bound resume (`.run_config.json`) + full shard re-validation on both resume and sync,
    preserving cumulative qualifying token counts across restarts and rejecting duplicate IDs.
  - Bit-exact multi-turn token continuation (`/v1/chat/completions` Turn 0 verified against
    `turn0_prompt_ids_sha256` -> `/v1/completions` Turns `t>=1` verifying echoed
    `prompt_token_ids == next_prompt_ids`, `max_tokens = MAX_LEN - len(next_prompt_ids)`,
    `stop_token_ids=[200006]`, `include_stop_str_in_output=True`, zero `sock_read` timeout).
  - Incremental lossless 144-bit exact 8-gram diversity (`>= 0.50`) and stride-4 32-gram repeat
    (`<= 0.15`) checks offloaded via `asyncio.to_thread` (per-turn AND cross-turn), non-blank
    final `<|content_text|>` verification, and clean prefix preservation on late-turn degradation
    or shutdown.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import re
import secrets
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from build_openrouter_wave2_queues import DEFAULT_MODEL_DIR  # noqa: E402
from colab_vllm_generate_traces import (  # noqa: E402
    CHROOT_ROOT,
    GPU0_LOCK_PATH,
    HEX64_RE,
    PINNED_MODEL_ID,
    PINNED_MODEL_REV,
    PINNED_VLLM_IMAGE,
    REMOTE_BOOTSTRAP_PY,
    REMOTE_SPAWN_PY,
    REMOTE_STATUS_PY,
    REMOTE_STOP_PY,
    SAFE_SHARD_RE,
    SECRET_PATTERNS,
    _assert_no_symlinks,
    _is_valid_int_id_list,
    _parse_pinned_image,
    _validate_run_name,
    _validate_session,
)

os.umask(0o077)

_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
if _O_NOFOLLOW == 0:
    raise RuntimeError("Platform lacks O_NOFOLLOW; refusing fail-open operation")

ALLOWED_EFFORTS = frozenset({"xhigh", "max"})
PROD_EFFORTS = frozenset({"xhigh", "max"})
PINNED_TOKENIZER_JSON_SHA256 = "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"
SAFE_ENV_KEY_RE = re.compile(r"\A[A-Za-z_][A-Za-z0-9_]*\Z")
EARLY_REASON_RE = re.compile(
    r"\A(?:"
    r"shutdown|soft_stop_drain|exhausted_followups|near_max_model_len|cancelled_hard_stop|"
    r"turn_(?:[1-9]|[1-9][0-9]|1[01][0-9])_(?:"
    r"http_[0-9]{3}|http_error|conn_error|bad_json|shutdown|prompt_ids_mismatch|bad_resp|"
    r"low_asst_frac|invalid_ids|bad_boundaries|broken_tool_200049|missing_final_content_text_ids|"
    r"blank_final_content_text|repeat32_loop|low_uniq8|cross_uniq8|cross_repeat32"
    r"))\Z"
)

MESSAGE_USER_TOKEN_ID = 200000
MESSAGE_MODEL_TOKEN_ID = 200001
CONTENT_TEXT_TOKEN_ID = 200004
MODEL_END_SAMPLING_TOKEN_ID = 200006
CONTENT_THINKING_TOKEN_ID = 200008
END_MESSAGE_TOKEN_ID = 200010
BROKEN_TOOL_TOKEN_ID = 200049
SPECIAL_MIN_ID = 199998
MAX_VOCAB_ID = 201024
MAX_SEED_PROMPT_TOKENS = 8_000
MAX_FOLLOWUP_TOKENS = 8_000
MIN_UNIQ8_POLICY = 0.50
MASK_144 = (1 << 144) - 1
CHAPTER_PROV_KEYS = (
    "chapter_seed_ids",
    "chapter_sources",
    "chapter_prompt_sha256s",
    "chapter_raw_prompt_sha256s",
)
CHAPTER_META_KEYS = ("multichapter", "num_chapters", "turns_per_chapter") + CHAPTER_PROV_KEYS


def _used_chapter_count(q_row: dict[str, Any], turns_done: int, planned_chapters: int) -> int:
    tpc_raw = q_row.get("turns_per_chapter")
    tpc = tpc_raw if (type(tpc_raw) is int and tpc_raw >= 1) else 5
    return min(planned_chapters, max(1, (turns_done + tpc - 1) // tpc))


def _reject_json_constant(val: str) -> Any:
    raise ValueError(f"Non-standard JSON constant forbidden: {val!r}")


def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _strict_parse_float(s: str) -> float:
    val = float(s)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite JSON float forbidden: {s!r}")
    return val


def _strict_json_loads(s: str) -> Any:
    return json.loads(
        s,
        parse_constant=_reject_json_constant,
        parse_float=_strict_parse_float,
        object_pairs_hook=_reject_dup_keys,
    )


def _text_has_secret(text: str) -> str | None:
    for pat in SECRET_PATTERNS:
        if pat.search(text):
            return pat.pattern
    return None


def _open_dir_nofollow_walk(path: Path, *, create_missing: bool = False) -> int:
    """Walk every path component with O_NOFOLLOW and return an open O_DIRECTORY FD."""
    abs_p = Path(os.path.abspath(str(path)))
    dfd = os.open(abs_p.anchor, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in abs_p.parts[1:]:
            try:
                next_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | _O_NOFOLLOW, dir_fd=dfd)
            except FileNotFoundError:
                if not create_missing:
                    raise
                os.mkdir(part, 0o700, dir_fd=dfd)
                next_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | _O_NOFOLLOW, dir_fd=dfd)
            os.close(dfd)
            dfd = next_fd
        return dfd
    except Exception:
        os.close(dfd)
        raise


def _read_regular_file_bytes_dirfd(dfd: int, name: str) -> tuple[bytes, str]:
    rfd = os.open(name, os.O_RDONLY | _O_NOFOLLOW, dir_fd=dfd)
    try:
        st = os.fstat(rfd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Expected regular file: {name!r}")
        chunks: list[bytes] = []
        h = hashlib.sha256()
        while True:
            buf = os.read(rfd, 1 << 20)
            if not buf:
                break
            h.update(buf)
            chunks.append(buf)
        data = b"".join(chunks)
        if len(data) != st.st_size:
            raise RuntimeError(f"Concurrent modification on {name!r}: read {len(data)} != fstat {st.st_size}")
        return data, h.hexdigest()
    finally:
        os.close(rfd)


def _read_regular_file_bytes_nofollow(path: Path) -> tuple[bytes, str]:
    abs_p = Path(os.path.abspath(str(path)))
    parent_fd = _open_dir_nofollow_walk(abs_p.parent, create_missing=False)
    try:
        return _read_regular_file_bytes_dirfd(parent_fd, abs_p.name)
    finally:
        os.close(parent_fd)


def _uniq8_ratio_exact(ids: list[int]) -> float:
    n = len(ids)
    if n < 8:
        return 1.0
    total = n - 7
    seen: set[int] = set()
    acc = 0
    for i, tid in enumerate(ids):
        if tid < 0 or tid >= (1 << 18):
            raise ValueError(f"Token ID {tid} outside 18-bit packing range")
        acc = ((acc << 18) | tid) & MASK_144
        if i >= 7:
            seen.add(acc)
    return len(seen) / float(total)


def _repeat32_ratio_stride4(ids: list[int]) -> float:
    n = len(ids)
    if n < 64:
        return 0.0
    seen: set[tuple[int, ...]] = set()
    total = 0
    dups = 0
    t_ids = tuple(ids)
    for i in range(0, n - 31, 4):
        g = t_ids[i : i + 32]
        total += 1
        if g in seen:
            dups += 1
        else:
            seen.add(g)
    return (dups / float(total)) if total > 0 else 0.0


def _has_nonblank_final_content_text(a_ids: list[int], fast_tok: Tokenizer | None = None) -> bool:
    if not a_ids or a_ids[0] != MESSAGE_MODEL_TOKEN_ID or a_ids[-1] != MODEL_END_SAMPLING_TOKEN_ID:
        return False
    last_text = -1
    last_think = -1
    for i, tid in enumerate(a_ids):
        if tid == CONTENT_TEXT_TOKEN_ID:
            last_text = i
        elif tid == CONTENT_THINKING_TOKEN_ID:
            last_think = i
    if last_text < 0 or (last_think >= 0 and last_text < last_think):
        return False
    end_idx = len(a_ids) - 1
    for j in range(last_text + 1, end_idx):
        if a_ids[j] == END_MESSAGE_TOKEN_ID:
            end_idx = j
            break
    content_slice = a_ids[last_text + 1 : end_idx]
    if not any(tid < SPECIAL_MIN_ID for tid in content_slice):
        return False
    if fast_tok is not None:
        decoded = fast_tok.decode(content_slice, skip_special_tokens=True)
        if not decoded.strip():
            return False
    return True


def _measured_band_for_len(total_tokens: int) -> str:
    if total_tokens >= 524_288:
        return "long_1m"
    if total_tokens >= 262_144:
        return "long_512k"
    if total_tokens >= 131_072:
        return "long_256k"
    if total_tokens >= 65_536:
        return "mid_128k"
    return "short_64k"


def _run_colab_exec_python(
    session: str,
    script_src: str,
    *,
    env_overrides: dict[str, str] | None = None,
    timeout_s: int = 1200,
    echo_stdout: bool = True,
    expect_json: bool = False,
) -> tuple[str, Any]:
    """Run `script_src` in a fresh OS `python3 -u -` subprocess on the Colab host via
    `colab exec -f`, verifying a unique per-invocation 128-bit nonce terminal ack with RC=0
    (because installed `colab_cli` prints remote Python errors with CLI exit code 0!)."""
    env_clean: dict[str, str] = {}
    for k, v in (env_overrides or {}).items():
        if not SAFE_ENV_KEY_RE.match(k):
            raise ValueError(f"Unsafe remote env key: {k!r}")
        if not isinstance(v, str):
            raise ValueError(f"Remote env value for {k!r} must be str")
        pat = _text_has_secret(v)
        if pat is not None:
            raise ValueError(f"Refusing to pass secret-matching value in remote env {k!r} ({pat!r})")
        env_clean[k] = v

    nonce = secrets.token_hex(16)
    ack_prefix = f"===COLAB_EXEC_DONE:{nonce}:RC="
    json_begin = f"===COLAB_JSON_BEGIN:{nonce}==="
    json_end = f"===COLAB_JSON_END:{nonce}==="
    if expect_json:
        env_clean["COLAB_JSON_BEGIN_MARKER"] = json_begin
        env_clean["COLAB_JSON_END_MARKER"] = json_end

    payload_b64 = base64.b64encode(script_src.encode("utf-8")).decode("ascii")
    env_json = json.dumps(env_clean, ensure_ascii=True)
    runner_src = textwrap.dedent(
        f"""
        import base64, json, os, subprocess, sys
        _script = base64.b64decode({payload_b64!r})
        _env = dict(os.environ)
        _env.update(json.loads({env_json!r}))
        _rc = -999
        try:
            _proc = subprocess.Popen(
                [sys.executable, "-u", "-"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                env=_env,
            )
            assert _proc.stdin is not None and _proc.stdout is not None
            _proc.stdin.write(_script)
            _proc.stdin.close()
            for _raw in iter(_proc.stdout.readline, b""):
                sys.stdout.write(_raw.decode("utf-8", errors="replace"))
                sys.stdout.flush()
            _rc = _proc.wait()
        except BaseException as _exc:
            sys.stdout.write(f"RUNNER_EXCEPTION: {{_exc!r}}\\n")
            sys.stdout.flush()
            _rc = -998
        sys.stdout.write(f"\\n{ack_prefix}{{_rc}}===\\n")
        sys.stdout.flush()
        """
    ).lstrip()

    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", prefix="colab_exec_wrap_", suffix=".py", delete=False
    ) as tf:
        tf.write(runner_src)
        tmp_path = Path(tf.name)
    try:
        os.chmod(tmp_path, 0o600)
        cmd = ["colab", "exec", "-s", session, "--timeout", "0", "-f", str(tmp_path)]
        res = subprocess.run(
            cmd,
            text=True,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
    finally:
        tmp_path.unlink(missing_ok=True)

    out_txt = res.stdout or ""
    err_txt = res.stderr or ""
    if echo_stdout and out_txt:
        sys.stdout.write(out_txt)
        sys.stdout.flush()
    if res.returncode != 0:
        raise RuntimeError(
            f"colab exec CLI failed rc={res.returncode}\nSTDOUT:\n{out_txt[-1500:]}\nSTDERR:\n{err_txt[-1000:]}"
        )

    ack_re = re.compile(rf"^{re.escape(ack_prefix)}(-?\d+)===$", re.MULTILINE)
    acks = ack_re.findall(out_txt)
    if len(acks) != 1:
        raise RuntimeError(
            f"Expected exactly 1 terminal ack for nonce {nonce[:8]}..., found {len(acks)}!\n"
            f"STDOUT:\n{out_txt[-1500:]}\nSTDERR:\n{err_txt[-1000:]}"
        )
    remote_rc = int(acks[0])
    expected_terminal_line = f"{ack_prefix}{remote_rc}==="
    non_empty_lines = [ln for ln in out_txt.splitlines() if ln.strip()]
    if not non_empty_lines or non_empty_lines[-1] != expected_terminal_line:
        raise RuntimeError(
            f"Last non-empty line did not equal exact terminal ack for nonce {nonce[:8]}...!\n"
            f"STDOUT:\n{out_txt[-1500:]}\nSTDERR:\n{err_txt[-1000:]}"
        )
    if remote_rc != 0:
        raise RuntimeError(
            f"Remote python subprocess exited with rc={remote_rc}!\n"
            f"STDOUT:\n{out_txt[-2000:]}\nSTDERR:\n{err_txt[-1000:]}"
        )

    parsed_json: Any = None
    if expect_json:
        b_positions = [m.start() for m in re.finditer(re.escape(json_begin), out_txt)]
        e_positions = [m.start() for m in re.finditer(re.escape(json_end), out_txt)]
        if len(b_positions) != 1 or len(e_positions) != 1 or e_positions[0] <= b_positions[0]:
            raise RuntimeError(
                f"Ambiguous/missing nonce JSON block (begins={len(b_positions)}, ends={len(e_positions)})\n"
                f"STDOUT:\n{out_txt[-1500:]}"
            )
        body = out_txt[b_positions[0] + len(json_begin) : e_positions[0]].strip()
        parsed_json = _strict_json_loads(body)

    return out_txt, parsed_json


def _colab_upload_verified(
    session: str,
    local_path: Path,
    remote_final: str,
    expected_sha256: str,
) -> None:
    if not HEX64_RE.match(expected_sha256):
        raise ValueError(f"Invalid expected SHA-256: {expected_sha256!r}")
    parent = os.path.dirname(remote_final)
    base = os.path.basename(remote_final)
    tmp_base = f".{base}.tmp.{secrets.token_hex(8)}"
    remote_tmp = f"{parent}/{tmp_base}"

    _run_colab_exec_python(
        session,
        "import os; os.makedirs(os.environ['MK_PARENT'], exist_ok=True)\n",
        env_overrides={"MK_PARENT": parent},
        timeout_s=60,
        echo_stdout=False,
    )
    # FD-pinned single-identity hash + fsync + dir_fd replace + parent dir fsync
    verify_py = textwrap.dedent(
        r"""
        import hashlib, os, stat, sys
        parent = os.environ["UP_PARENT"]
        tmp_base = os.environ["UP_TMP_BASE"]
        fin_base = os.environ["UP_FIN_BASE"]
        exp = os.environ["UP_SHA"]
        O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
        assert O_NOFOLLOW != 0
        # Walk parent components with O_NOFOLLOW
        parts = [p for p in parent.split("/") if p]
        dfd = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
        try:
            for comp in parts:
                nfd = os.open(comp, os.O_RDONLY | os.O_DIRECTORY | O_NOFOLLOW, dir_fd=dfd)
                os.close(dfd)
                dfd = nfd
            rfd = os.open(tmp_base, os.O_RDONLY | O_NOFOLLOW, dir_fd=dfd)
            try:
                st = os.fstat(rfd)
                if not stat.S_ISREG(st.st_mode):
                    sys.stderr.write("Uploaded temp path is not a regular file\n")
                    raise SystemExit(1)
                chunks = []
                h = hashlib.sha256()
                while True:
                    chunk = os.read(rfd, 1 << 20)
                    if not chunk:
                        break
                    h.update(chunk)
                    chunks.append(chunk)
                data = b"".join(chunks)
                if len(data) != st.st_size:
                    sys.stderr.write(f"Concurrent upload modification: {len(data)} != {st.st_size}\n")
                    raise SystemExit(1)
                got = h.hexdigest()
                if got != exp:
                    sys.stderr.write(f"Upload SHA mismatch: got={got} expected={exp}\n")
                    raise SystemExit(1)
            finally:
                os.close(rfd)

            # Write verified bytes into a fresh process-exclusive 0600 temp file, fsync,
            # readback-verify SHA-256 on the open FD before & after `/proc/self/fd` link,
            # then fsync parent dir (unlinking `fin_base` on any post-link failure!).
            pub_base = f".pub.{fin_base}.{os.getpid()}"
            wfd = os.open(pub_base, os.O_RDWR | os.O_CREAT | os.O_EXCL | O_NOFOLLOW, 0o600, dir_fd=dfd)
            linked = False
            try:
                view = memoryview(data)
                written = 0
                while written < len(data):
                    n = os.write(wfd, view[written:])
                    if n <= 0:
                        raise OSError("short write")
                    written += n
                os.fsync(wfd)
                os.lseek(wfd, 0, os.SEEK_SET)
                rb = hashlib.sha256()
                while True:
                    c = os.read(wfd, 1 << 20)
                    if not c:
                        break
                    rb.update(c)
                if rb.hexdigest() != exp:
                    raise RuntimeError("Pre-link readback SHA mismatch")
                os.link(f"/proc/self/fd/{wfd}", fin_base, dst_dir_fd=dfd, follow_symlinks=True)
                linked = True
                os.lseek(wfd, 0, os.SEEK_SET)
                rb2 = hashlib.sha256()
                while True:
                    c = os.read(wfd, 1 << 20)
                    if not c:
                        break
                    rb2.update(c)
                if rb2.hexdigest() != exp:
                    raise RuntimeError("Post-link same-inode modification detected!")
                os.fsync(dfd)
            except BaseException:
                if linked:
                    try:
                        os.unlink(fin_base, dir_fd=dfd)
                    except FileNotFoundError:
                        pass
                    os.fsync(dfd)
                raise
            finally:
                os.close(wfd)
                for clean_nm in (pub_base, tmp_base):
                    try:
                        os.unlink(clean_nm, dir_fd=dfd)
                    except OSError:
                        pass
            try:
                os.fsync(dfd)
            except OSError:
                pass
        except BaseException:
            try:
                os.unlink(tmp_base, dir_fd=dfd)
            except OSError:
                pass
            raise
        finally:
            os.close(dfd)
        """
    ).lstrip()
    try:
        subprocess.run(
            ["colab", "upload", "-s", session, str(local_path), remote_tmp],
            check=True,
            timeout=600,
        )
        _run_colab_exec_python(
            session,
            verify_py,
            env_overrides={
                "UP_PARENT": parent,
                "UP_TMP_BASE": tmp_base,
                "UP_FIN_BASE": base,
                "UP_SHA": expected_sha256,
            },
            timeout_s=120,
            echo_stdout=False,
        )
    except Exception:
        try:
            _run_colab_exec_python(
                session,
                "import os\ntry:\n os.unlink(os.environ['RM_TMP'])\nexcept OSError:\n pass\n",
                env_overrides={"RM_TMP": remote_tmp},
                timeout_s=30,
                echo_stdout=False,
            )
        except Exception:
            pass
        raise


def _load_local_tokenizer(model_dir: Path) -> Tokenizer:
    tok_bytes, tok_sha = _read_regular_file_bytes_nofollow(model_dir / "tokenizer.json")
    if tok_sha != PINNED_TOKENIZER_JSON_SHA256:
        raise RuntimeError(
            f"tokenizer.json SHA mismatch: got={tok_sha} expected={PINNED_TOKENIZER_JSON_SHA256}"
        )
    return Tokenizer.from_str(tok_bytes.decode("utf-8"))


def _validate_and_snapshot_multiturn_queue(
    queue_path: Path,
    receipt_path: Path,
    fast_tok: Tokenizer,
    *,
    smoke_mode: bool,
) -> tuple[Path, str, int, dict[str, dict[str, Any]]]:
    """Bind queue strictly to `LONGCTX_QUEUE_RECEIPT.json`, verify text-to-ID equivalence,
    8K Turn-0 cap, 250-token follow-up cap, body vocab `< 199998`, smoke/production mode
    match, and zero secrets on decoded strings AND raw lines in a single read."""
    rec_bytes, _ = _read_regular_file_bytes_nofollow(receipt_path)
    receipt = _strict_json_loads(rec_bytes.decode("utf-8"))
    if not isinstance(receipt, dict) or receipt.get("mode") != "build-longctx-multiturn-queue":
        raise ValueError(f"Invalid queue receipt mode in {receipt_path}")
    pub_files = receipt.get("published_files")
    if not isinstance(pub_files, dict) or queue_path.name not in pub_files:
        raise ValueError(f"Queue {queue_path.name!r} not listed in receipt {receipt_path}")
    exp_meta = pub_files[queue_path.name]
    exp_sha = str(exp_meta.get("sha256") or "")
    exp_rows = int(exp_meta.get("rows", -1))
    if not HEX64_RE.match(exp_sha) or exp_rows <= 0:
        raise ValueError(f"Malformed published_files entry for {queue_path.name!r} in {receipt_path}")

    q_bytes, q_sha = _read_regular_file_bytes_nofollow(queue_path)
    if q_sha != exp_sha:
        raise RuntimeError(
            f"Queue SHA-256 mismatch vs {receipt_path}: actual={q_sha} expected={exp_sha}"
        )

    queue_by_id: dict[str, dict[str, Any]] = {}
    rows = 0
    for lineno, raw_line in enumerate(q_bytes.decode("utf-8").splitlines(), 1):
        s = raw_line.strip()
        if not s:
            raise ValueError(f"{queue_path}:{lineno}: empty line in queue JSONL")
        pat = _text_has_secret(s)
        if pat is not None:
            raise ValueError(f"{queue_path}:{lineno}: serialized line matched secret pattern {pat!r}")
        rec = _strict_json_loads(s)
        if not isinstance(rec, dict):
            raise ValueError(f"{queue_path}:{lineno}: non-object queue row")
        rid = rec.get("id")
        prompt = rec.get("prompt")
        if not isinstance(rid, str) or not rid.strip():
            raise ValueError(f"{queue_path}:{lineno}: missing/invalid 'id'")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{queue_path}:{lineno}: missing/invalid 'prompt'")
        pat_p = _text_has_secret(prompt)
        if pat_p is not None:
            raise ValueError(f"{queue_path}:{lineno}: decoded prompt matched secret pattern {pat_p!r}")
        rid_clean = rid.strip()
        if rid_clean in queue_by_id:
            raise ValueError(f"{queue_path}:{lineno}: duplicate queue id {rid_clean!r}")

        if rec.get("multiturn") is not True:
            raise ValueError(f"{queue_path}:{lineno}: expected multiturn=True")
        is_smoke_row = rec.get("is_smoke_queue")
        if type(is_smoke_row) is not bool:
            raise ValueError(f"{queue_path}:{lineno}: missing bool is_smoke_queue")
        if smoke_mode != is_smoke_row:
            raise ValueError(
                f"{queue_path}:{lineno}: mode mismatch (CLI --smoke={smoke_mode}, row is_smoke_queue={is_smoke_row})"
            )
        row_effort = rec.get("reasoning_effort")
        if row_effort not in PROD_EFFORTS:
            raise ValueError(
                f"{queue_path}:{lineno}: row reasoning_effort={row_effort!r} not in {sorted(PROD_EFFORTS)}"
            )

        t0_len = rec.get("turn0_prompt_tokens")
        if type(t0_len) is not int or t0_len < 20 or t0_len > MAX_SEED_PROMPT_TOKENS:
            raise ValueError(
                f"{queue_path}:{lineno}: turn0_prompt_tokens={t0_len!r} outside [20, {MAX_SEED_PROMPT_TOKENS}]"
            )
        for sha_k in ("prompt_sha256", "raw_prompt_sha256", "turn0_prompt_ids_sha256", "followup_sha256"):
            sv = rec.get(sha_k)
            if not isinstance(sv, str) or not HEX64_RE.match(sv):
                raise ValueError(f"{queue_path}:{lineno}: invalid {sha_k}={sv!r}")

        fu_prompts = rec.get("followup_prompts")
        fu_ids = rec.get("followup_token_ids")
        if (
            not isinstance(fu_prompts, list)
            or not isinstance(fu_ids, list)
            or not fu_ids
            or len(fu_prompts) != len(fu_ids)
        ):
            raise ValueError(f"{queue_path}:{lineno}: invalid followup_prompts / followup_token_ids")
        for fi, (ftxt, tok_list) in enumerate(zip(fu_prompts, fu_ids)):
            if not isinstance(ftxt, str) or not ftxt.strip():
                raise ValueError(f"{queue_path}:{lineno}: invalid followup_prompts[{fi}]")
            pat_f = _text_has_secret(ftxt)
            if pat_f is not None:
                raise ValueError(f"{queue_path}:{lineno}: follow-up[{fi}] matched secret pattern {pat_f!r}")
            if not _is_valid_int_id_list(tok_list):
                raise ValueError(f"{queue_path}:{lineno}: invalid followup_token_ids[{fi}]")
            if len(tok_list) < 4 or len(tok_list) > MAX_FOLLOWUP_TOKENS:
                raise ValueError(f"{queue_path}:{lineno}: followup_token_ids[{fi}] len={len(tok_list)} out of bounds")
            if tok_list[0] != MESSAGE_USER_TOKEN_ID or tok_list[1] != CONTENT_TEXT_TOKEN_ID or tok_list[-1] != END_MESSAGE_TOKEN_ID:
                raise ValueError(f"{queue_path}:{lineno}: followup_token_ids[{fi}] malformed wrapper")
            body_ids = tok_list[2:-1]
            if any(tid < 0 or tid >= SPECIAL_MIN_ID for tid in body_ids):
                raise ValueError(f"{queue_path}:{lineno}: followup_token_ids[{fi}] contains special/invalid body ID")
            expected_body = [int(x) for x in fast_tok.encode(ftxt, add_special_tokens=False).ids]
            if body_ids != expected_body:
                raise ValueError(f"{queue_path}:{lineno}: followup_token_ids[{fi}] does not match followup_prompts[{fi}]")

        got_fu_sha = hashlib.sha256(json.dumps(fu_ids, separators=(",", ":")).encode("utf-8")).hexdigest()
        if got_fu_sha != rec["followup_sha256"]:
            raise ValueError(f"{queue_path}:{lineno}: followup_sha256 mismatch")

        min_turns = rec.get("min_turns")
        max_turns = rec.get("max_turns")
        target_tokens = rec.get("target_tokens")
        min_keep_tokens = rec.get("min_keep_tokens")
        if (
            type(min_turns) is not int
            or type(max_turns) is not int
            or type(target_tokens) is not int
            or type(min_keep_tokens) is not int
            or min_turns < 2
            or max_turns < min_turns
            or max_turns > len(fu_ids) + 1
            or target_tokens < 1
            or min_keep_tokens < 1
        ):
            raise ValueError(f"{queue_path}:{lineno}: invalid turn/token parameters")
        if not smoke_mode and min_keep_tokens < 131_072:
            raise ValueError(f"{queue_path}:{lineno}: production row min_keep_tokens={min_keep_tokens} < 131072")
        if not smoke_mode:
            planned_user = t0_len + sum(len(x) for x in fu_ids)
            if planned_user > int(0.14 * target_tokens):
                raise ValueError(
                    f"{queue_path}:{lineno}: planned user tokens {planned_user} > 14% of target {target_tokens}"
                )
        q_entry: dict[str, Any] = {
            "context_band": str(rec.get("context_band") or ""),
            "min_turns": min_turns,
            "max_turns": max_turns,
            "target_tokens": target_tokens,
            "min_keep_tokens": min_keep_tokens,
            "reasoning_effort": row_effort,
        }
        has_any_ch = any(k in rec for k in CHAPTER_META_KEYS)
        if has_any_ch:
            tpc_raw = rec.get("turns_per_chapter", 5)
            if type(tpc_raw) is not int or tpc_raw < 1:
                raise ValueError(f"{queue_path}:{lineno}: invalid turns_per_chapter={tpc_raw!r}")
            ch_len: int | None = None
            for ck in CHAPTER_PROV_KEYS:
                cv = rec.get(ck)
                if not isinstance(cv, list) or not cv or not all(isinstance(x, str) and x.strip() for x in cv):
                    raise ValueError(f"{queue_path}:{lineno}: missing/invalid {ck}")
                if ch_len is None:
                    ch_len = len(cv)
                elif len(cv) != ch_len:
                    raise ValueError(f"{queue_path}:{lineno}: mismatched length on {ck}: {len(cv)} != {ch_len}")
                q_entry[ck] = list(cv)
            assert ch_len is not None
            if "num_chapters" in rec and (type(rec["num_chapters"]) is not int or rec["num_chapters"] != ch_len):
                raise ValueError(f"{queue_path}:{lineno}: num_chapters={rec['num_chapters']!r} != {ch_len}")
            if smoke_mode and ch_len != 1:
                raise ValueError(f"{queue_path}:{lineno}: smoke row must have exactly 1 chapter, got {ch_len}")
            q_entry["turns_per_chapter"] = tpc_raw
        queue_by_id[rid_clean] = q_entry
        rows += 1

    if rows != exp_rows:
        raise RuntimeError(f"Queue row count {rows} != receipt rows {exp_rows}")

    with tempfile.NamedTemporaryFile(
        mode="wb", prefix="validated_longctx_queue_", suffix=".jsonl", delete=False
    ) as snap_fh:
        tmp_path = Path(snap_fh.name)
        os.chmod(tmp_path, 0o600)
        snap_fh.write(q_bytes)
        snap_fh.flush()
        os.fsync(snap_fh.fileno())
    return tmp_path, q_sha, rows, queue_by_id


def _validate_multiturn_trace_bytes(
    raw_bytes: bytes,
    label: str,
    fast_tok: Tokenizer,
    *,
    seen_ids_global: set[str],
    expected_queue_sha: str,
    queue_by_id: dict[str, dict[str, Any]],
    smoke_mode: bool = False,
) -> tuple[int, int, int, int, int]:
    """Fail-closed validation of a synced shard's exact bytes, deriving qualification strictly
    from `queue_by_id` (NEVER trusting stored flags!).
    Returns `(rows, qualifying_rows, total_tokens, qualifying_tokens, assistant_tokens)`."""
    min_asst_frac = 0.50 if smoke_mode else 0.85
    rows = 0
    qual_rows = 0
    sum_total = 0
    sum_qual = 0
    sum_asst = 0

    for lineno, line in enumerate(raw_bytes.decode("utf-8").splitlines(), 1):
        s = line.strip()
        if not s:
            raise ValueError(f"{label}:{lineno}: empty line in shard")
        pat = _text_has_secret(s)
        if pat is not None:
            raise ValueError(f"{label}:{lineno}: trace line matched secret pattern {pat!r}")
        rec = _strict_json_loads(s)
        if not isinstance(rec, dict):
            raise ValueError(f"{label}:{lineno}: non-object trace record")
        rid = rec.get("id")
        if not isinstance(rid, str) or not rid.strip():
            raise ValueError(f"{label}:{lineno}: missing/invalid 'id'")
        rid = rid.strip()
        if rid in seen_ids_global:
            raise ValueError(f"{label}:{lineno}: duplicate trace id {rid!r} across shards")
        q_row = queue_by_id.get(rid)
        if q_row is None:
            raise ValueError(f"{label}:{lineno}: trace id {rid!r} not in expected queue")
        if rec.get("queue_sha256") != expected_queue_sha:
            raise ValueError(
                f"{label}:{lineno}: queue_sha256={rec.get('queue_sha256')!r} != expected {expected_queue_sha!r}"
            )
        if rec.get("api_backend") != "hf_jobs_vllm_nvfp4":
            raise ValueError(f"{label}:{lineno}: unexpected api_backend={rec.get('api_backend')!r}")
        if rec.get("model") != PINNED_MODEL_ID or rec.get("model_revision") != PINNED_MODEL_REV:
            raise ValueError(f"{label}:{lineno}: unexpected model/revision")
        if rec.get("finish_reason") != "stop" or rec.get("multiturn") is not True:
            raise ValueError(f"{label}:{lineno}: require finish_reason='stop' and multiturn=True")
        if rec.get("strip_system_in_pack") is not False:
            raise ValueError(f"{label}:{lineno}: require strip_system_in_pack=False")
        if not smoke_mode:
            if rec.get("temperature") != 1.0 or rec.get("top_p") != 1.0:
                raise ValueError(f"{label}:{lineno}: production trace must have temperature=1.0, top_p=1.0")
            if rec.get("reasoning_effort") not in PROD_EFFORTS:
                raise ValueError(f"{label}:{lineno}: production trace effort={rec.get('reasoning_effort')!r}")
        early = rec.get("stopped_early_reason")
        if early is not None and (not isinstance(early, str) or not EARLY_REASON_RE.match(early)):
            raise ValueError(f"{label}:{lineno}: invalid stopped_early_reason={early!r}")

        p_ids = rec.get("prompt_token_ids")
        t_ids = rec.get("token_ids")
        if not _is_valid_int_id_list(p_ids) or not _is_valid_int_id_list(t_ids):
            raise ValueError(f"{label}:{lineno}: invalid prompt_token_ids or token_ids")
        if any(x >= MAX_VOCAB_ID for x in p_ids) or any(x >= MAX_VOCAB_ID for x in t_ids):
            raise ValueError(f"{label}:{lineno}: token ID >= {MAX_VOCAB_ID}")
        full_ids = p_ids + t_ids

        spans = rec.get("turn_spans")
        if not isinstance(spans, list) or len(spans) < 4 or len(spans) % 2 != 0:
            raise ValueError(f"{label}:{lineno}: require >= 2 multi-turn exchanges (len(turn_spans) >= 4, even)")
        cursor = 0
        user_toks = 0
        asst_toks = 0
        all_asst_ids: list[int] = []
        for si, sp in enumerate(spans):
            if not isinstance(sp, dict):
                raise ValueError(f"{label}:{lineno}: non-object turn_span[{si}]")
            want_role = "user" if si % 2 == 0 else "assistant"
            if sp.get("role") != want_role:
                raise ValueError(f"{label}:{lineno}: turn_span[{si}] role mismatch")
            ntok = sp.get("n_tokens")
            if type(ntok) is not int or ntok <= 0:
                raise ValueError(f"{label}:{lineno}: invalid n_tokens in turn_span[{si}]")
            seg = full_ids[cursor : cursor + ntok]
            if len(seg) != ntok:
                raise ValueError(f"{label}:{lineno}: turn_spans overrun full_ids")
            if want_role == "user":
                if si == 0 and ntok != len(p_ids):
                    raise ValueError(f"{label}:{lineno}: turn_span[0] n_tokens != len(prompt_token_ids)")
                if seg[-1] != END_MESSAGE_TOKEN_ID:
                    raise ValueError(f"{label}:{lineno}: user span {si} missing END_MESSAGE")
                if si > 0 and (len(seg) < 4 or seg[0] != MESSAGE_USER_TOKEN_ID or seg[1] != CONTENT_TEXT_TOKEN_ID):
                    raise ValueError(f"{label}:{lineno}: follow-up user span {si} malformed prefix")
                user_toks += ntok
            else:
                if sp.get("finish_reason") != "stop":
                    raise ValueError(f"{label}:{lineno}: assistant span {si} finish_reason != 'stop'")
                if BROKEN_TOOL_TOKEN_ID in seg:
                    raise ValueError(f"{label}:{lineno}: assistant span {si} contains broken tool 200049")
                if not _has_nonblank_final_content_text(seg, fast_tok=fast_tok):
                    raise ValueError(f"{label}:{lineno}: assistant span {si} missing/blank final <|content_text|>")
                if _repeat32_ratio_stride4(seg) > 0.15:
                    raise ValueError(f"{label}:{lineno}: assistant span {si} failed repeat32 > 0.15")
                if len(seg) >= 8 and _uniq8_ratio_exact(seg) < MIN_UNIQ8_POLICY:
                    raise ValueError(f"{label}:{lineno}: assistant span {si} failed uniq8 < {MIN_UNIQ8_POLICY}")
                asst_toks += ntok
                all_asst_ids.extend(seg)
            cursor += ntok

        if cursor != len(full_ids):
            raise ValueError(f"{label}:{lineno}: sum(turn_spans)={cursor} != len(full_ids)={len(full_ids)}")
        if rec.get("num_turns") != len(spans) // 2:
            raise ValueError(f"{label}:{lineno}: num_turns mismatch")
        if rec.get("total_tokens") != len(full_ids) or rec.get("user_tokens") != user_toks or rec.get("assistant_tokens") != asst_toks:
            raise ValueError(f"{label}:{lineno}: declared token counts do not match actual spans")
        if rec.get("measured_context_band") != _measured_band_for_len(len(full_ids)):
            raise ValueError(f"{label}:{lineno}: measured_context_band mismatch")
        if _repeat32_ratio_stride4(all_asst_ids) > 0.15:
            raise ValueError(f"{label}:{lineno}: cross-turn assistant repeat32 > 0.15")
        if len(all_asst_ids) >= 8 and _uniq8_ratio_exact(all_asst_ids) < MIN_UNIQ8_POLICY:
            raise ValueError(f"{label}:{lineno}: cross-turn assistant uniq8 < {MIN_UNIQ8_POLICY}")
        asst_frac = asst_toks / float(len(full_ids))
        if asst_frac < min_asst_frac:
            raise ValueError(f"{label}:{lineno}: assistant_fraction={asst_frac:.4f} < {min_asst_frac}")
        if rec.get("target_context_band") != q_row["context_band"]:
            raise ValueError(
                f"{label}:{lineno}: target_context_band={rec.get('target_context_band')!r} != queue {q_row['context_band']!r}"
            )
        if rec.get("reasoning_effort") != q_row["reasoning_effort"]:
            raise ValueError(
                f"{label}:{lineno}: reasoning_effort={rec.get('reasoning_effort')!r} != queue {q_row['reasoning_effort']!r}"
            )
        # Derive qualification STRICTLY from the verified queue row (never trust stored boolean!)
        num_turns = len(spans) // 2
        derived_qual = (
            num_turns >= int(q_row["min_turns"])
            and len(full_ids) >= int(q_row["min_keep_tokens"])
            and asst_frac >= min_asst_frac
        )
        if not derived_qual or rec.get("qualifies_for_target_band") is not True:
            raise ValueError(
                f"{label}:{lineno}: trace fails queue qualification "
                f"(turns={num_turns}/{q_row['min_turns']}, len={len(full_ids)}/{q_row['min_keep_tokens']}, "
                f"stored_qual={rec.get('qualifies_for_target_band')!r})"
            )
        if "chapter_seed_ids" in q_row:
            planned_n = len(q_row["chapter_seed_ids"])
            exp_used_n = _used_chapter_count(q_row, num_turns, planned_n)
            if (
                type(rec.get("planned_num_chapters")) is not int
                or rec.get("planned_num_chapters") != planned_n
                or type(rec.get("used_num_chapters")) is not int
                or rec.get("used_num_chapters") != exp_used_n
            ):
                raise ValueError(
                    f"{label}:{lineno}: chapter count mismatch "
                    f"(planned={rec.get('planned_num_chapters')!r}/{planned_n}, "
                    f"used={rec.get('used_num_chapters')!r}/{exp_used_n})"
                )
            for ck in CHAPTER_PROV_KEYS:
                if rec.get(ck) != q_row[ck][:exp_used_n]:
                    raise ValueError(f"{label}:{lineno}: trace {ck} does not match used chapters[:{exp_used_n}]")

        seen_ids_global.add(rid)
        rows += 1
        sum_total += len(full_ids)
        sum_asst += asst_toks
        qual_rows += 1
        sum_qual += len(full_ids)

    if rows == 0:
        raise ValueError(f"{label}: empty shard (0 rows)")
    return rows, qual_rows, sum_total, sum_qual, sum_asst


REMOTE_LONGCTX_WORKER_SCRIPT = textwrap.dedent(
    r'''
import asyncio
import hashlib
import json
import math
import os
import re
import secrets
import signal
import stat
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import aiohttp

MODEL_ID = os.environ["INKLING_MODEL_ID"]
MODEL_REV = os.environ["INKLING_MODEL_REV"]
MAX_LEN = int(os.environ.get("INKLING_MAX_LEN", "1048576"))
MAX_NUM_SEQS = int(os.environ.get("INKLING_MAX_NUM_SEQS", "64"))
MAX_BATCHED_TOKENS = int(os.environ.get("INKLING_MAX_BATCHED_TOKENS", "16384"))
GPU_UTIL = float(os.environ.get("INKLING_GPU_UTIL", "0.94"))

QUEUE_PATH = os.environ["INKLING_QUEUE_PATH"]
QUEUE_SHA256 = os.environ["INKLING_QUEUE_SHA256"]
OUT_DIR = os.environ["INKLING_OUT_DIR"]
STREAMS_PER_GPU = int(os.environ.get("INKLING_STREAMS_PER_GPU", "12"))
SHARD_ROWS = int(os.environ.get("INKLING_SHARD_ROWS", "1"))
DEFAULT_EFFORT = os.environ.get("INKLING_DEFAULT_EFFORT", "xhigh")
TEMPERATURE = float(os.environ.get("INKLING_TEMPERATURE", "1.0"))
TOP_P = float(os.environ.get("INKLING_TOP_P", "1.0"))
BASE_SEED = int(os.environ.get("INKLING_SEED", "20261204"))
MAX_ROWS = int(os.environ.get("INKLING_MAX_ROWS", "0"))
STOP_AFTER_S = float(os.environ.get("INKLING_STOP_AFTER_S", "0"))
DRAIN_GRACE_S = float(os.environ.get("INKLING_DRAIN_GRACE_S", "900"))
TARGET_TOTAL_TOKENS = int(os.environ.get("INKLING_TARGET_TOTAL_TOKENS", "0"))
MIN_UNIQ8_POLICY = 0.50
MIN_UNIQ8 = float(os.environ.get("INKLING_MIN_UNIQ8", "0.50"))
if not math.isfinite(MIN_UNIQ8) or not (MIN_UNIQ8_POLICY <= MIN_UNIQ8 <= 1.0):
    raise ValueError(f"INKLING_MIN_UNIQ8={MIN_UNIQ8!r} violates policy floor [{MIN_UNIQ8_POLICY}, 1.0]")
MIN_TURN_HEADROOM = int(os.environ.get("INKLING_MIN_TURN_HEADROOM", "4096"))
SMOKE_MODE = os.environ.get("INKLING_SMOKE_MODE", "0") == "1"
RUN_ID = os.environ.get("INKLING_RUN_ID") or f"lc{int(time.time())}_{os.getpid()}_{secrets.token_hex(4)}"
SAFE_SHARD_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._\-]{0,191}\.jsonl\Z")

MESSAGE_USER_TOKEN_ID = 200000
MESSAGE_MODEL_TOKEN_ID = 200001
CONTENT_TEXT_TOKEN_ID = 200004
MODEL_END_SAMPLING_TOKEN_ID = 200006
CONTENT_THINKING_TOKEN_ID = 200008
END_MESSAGE_TOKEN_ID = 200010
BROKEN_TOOL_TOKEN_ID = 200049
SPECIAL_MIN_ID = 199998
MAX_VOCAB_ID = 201024
MASK_144 = (1 << 144) - 1
HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")
PINNED_TOKENIZER_JSON_SHA256 = "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"
PROD_EFFORTS = frozenset({"xhigh", "max"})
EARLY_REASON_RE = re.compile(
    r"\A(?:"
    r"shutdown|soft_stop_drain|exhausted_followups|near_max_model_len|cancelled_hard_stop|"
    r"turn_(?:[1-9]|[1-9][0-9]|1[01][0-9])_(?:"
    r"http_[0-9]{3}|http_error|conn_error|bad_json|shutdown|prompt_ids_mismatch|bad_resp|"
    r"low_asst_frac|invalid_ids|bad_boundaries|broken_tool_200049|missing_final_content_text_ids|"
    r"blank_final_content_text|repeat32_loop|low_uniq8|cross_uniq8|cross_repeat32"
    r"))\Z"
)
O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
assert O_NOFOLLOW != 0


def _reject_json_constant(val: str) -> Any:
    raise ValueError(f"Non-standard JSON constant forbidden: {val!r}")


def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _strict_parse_float(s: str) -> float:
    val = float(s)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite JSON float forbidden: {s!r}")
    return val


def _strict_json_loads(s: str) -> Any:
    return json.loads(
        s,
        parse_constant=_reject_json_constant,
        parse_float=_strict_parse_float,
        object_pairs_hook=_reject_dup_keys,
    )


def log(msg: str) -> None:
    print(f"[longctx-gen {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _read_regular_file_fd(path: Path) -> bytes:
    fd = os.open(str(path), os.O_RDONLY | O_NOFOLLOW)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RuntimeError(f"Not a regular file: {path}")
        chunks: list[bytes] = []
        while True:
            b = os.read(fd, 1 << 20)
            if not b:
                break
            chunks.append(b)
        data = b"".join(chunks)
        if len(data) != st.st_size:
            raise RuntimeError(f"Concurrent modification on {path}: {len(data)} != {st.st_size}")
        return data
    finally:
        os.close(fd)


def query_gpus() -> list[dict[str, str]]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,memory.total,compute_cap", "--format=csv,noheader"],
        text=True,
    ).strip()
    gpus = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4:
            gpus.append({"index": parts[0], "name": parts[1], "memory": parts[2], "cc": parts[3]})
    return gpus


def query_gpu_telemetry() -> str:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,utilization.gpu,memory.used,power.draw,clocks.sm",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = []
        for ln in out.splitlines():
            cols = [c.strip() for c in ln.split(",")]
            if len(cols) >= 5:
                parts.append(f"g{cols[0]}:{cols[1]}%/{cols[2]}MiB/{cols[3]}W/{cols[4]}MHz")
        return " ".join(parts)
    except Exception:
        return "n/a"


def patch_sm120_kernels() -> None:
    """Validate ALL SM120 Triton ops files BEFORE writing ANY; fail closed on unexpected layout."""
    ops_candidates = list(Path("/usr/local/lib").glob("python*/dist-packages/vllm/models/inkling2/nvidia/ops"))
    if not ops_candidates:
        raise RuntimeError("inkling2 nvidia/ops dir not found under /usr/local/lib")
    ops_dir = ops_candidates[0]

    p_sm120 = ops_dir / "moe_sm120.py"
    p_humming = ops_dir / "moe_humming.py"
    p_moe = ops_dir / "moe.py"
    for p in (p_sm120, p_humming, p_moe):
        if not p.is_file():
            raise RuntimeError(f"Missing required SM120 ops file: {p}")

    t_sm120 = p_sm120.read_text(encoding="utf-8")
    n_sm120 = t_sm120.count("MAX_CTAS: tl.constexpr,")
    if n_sm120 == 2:
        new_sm120: str | None = t_sm120.replace("MAX_CTAS: tl.constexpr,", "MAX_CTAS,")
    elif n_sm120 == 0 and t_sm120.count("    MAX_CTAS,\n    N: tl.constexpr,") == 2:
        new_sm120 = None
    else:
        raise RuntimeError(f"Unexpected MAX_CTAS layout in {p_sm120}: count={n_sm120}")

    t_hum = p_humming.read_text(encoding="utf-8")
    n_hum = t_hum.count("MAX_CTAS: tl.constexpr,")
    if n_hum == 1:
        new_hum: str | None = t_hum.replace("MAX_CTAS: tl.constexpr,", "MAX_CTAS,", 1)
    elif n_hum == 0 and t_hum.count("    TILE: tl.constexpr,\n    MAX_CTAS,\n    BLOCK: tl.constexpr,") == 1:
        new_hum = None
    else:
        raise RuntimeError(f"Unexpected MAX_CTAS layout in {p_humming}: count={n_hum}")

    t_moe = p_moe.read_text(encoding="utf-8")
    moe_repls = [
        (
            "    TILE: tl.constexpr,\n    MAX_CTAS: tl.constexpr,\n):\n    \"\"\"Lays out the experts' rows",
            "    TILE: tl.constexpr,\n    MAX_CTAS,\n    CTAS_POW2: tl.constexpr,\n):\n    \"\"\"Lays out the experts' rows",
        ),
        (
            "    ctas = tl.arange(0, triton.next_power_of_2(MAX_CTAS))",
            "    ctas = tl.arange(0, CTAS_POW2)",
        ),
        (
            "    TILE: tl.constexpr,\n    MAX_CTAS: tl.constexpr,\n):\n    \"\"\"Places the local rows",
            "    TILE: tl.constexpr,\n    MAX_CTAS,\n):\n    \"\"\"Places the local rows",
        ),
        (
            "    TILE: tl.constexpr,\n    MAX_CTAS: tl.constexpr,\n    NVFP4: tl.constexpr,",
            "    TILE: tl.constexpr,\n    MAX_CTAS,\n    NVFP4: tl.constexpr,",
        ),
        (
            "    TILE: tl.constexpr,\n    MAX_CTAS: tl.constexpr,\n):\n    # Selects a token's experts",
            "    TILE: tl.constexpr,\n    MAX_CTAS,\n    CTAS_POW2: tl.constexpr,\n):\n    # Selects a token's experts",
        ),
        (
            "        _place_experts(Counts, Starts, Tiles, NUM_LOCAL, LOCAL_POW2, TILE, MAX_CTAS)",
            "        _place_experts(Counts, Starts, Tiles, NUM_LOCAL, LOCAL_POW2, TILE, MAX_CTAS, CTAS_POW2)",
        ),
        (
            "        TILE=plan.tile,\n        MAX_CTAS=plan.max_ctas,\n        num_warps=4 if tokens <= 128 else 1,",
            "        TILE=plan.tile,\n        MAX_CTAS=plan.max_ctas,\n        CTAS_POW2=triton.next_power_of_2(plan.max_ctas),\n        num_warps=4 if tokens <= 128 else 1,",
        ),
    ]
    if "MAX_CTAS: tl.constexpr" not in t_moe and all(t_moe.count(new) == 1 and old not in t_moe for old, new in moe_repls):
        new_moe: str | None = None
    else:
        bad = [(i, t_moe.count(old)) for i, (old, _) in enumerate(moe_repls) if t_moe.count(old) != 1]
        if bad:
            raise RuntimeError(f"Unexpected layout in {p_moe}: expected count==1 for all hunks, got {bad}")
        new_moe = t_moe
        for old, new in moe_repls:
            new_moe = new_moe.replace(old, new, 1)
        if "MAX_CTAS: tl.constexpr" in new_moe or not all(new_moe.count(new) == 1 for _, new in moe_repls):
            raise RuntimeError(f"Post-patch verification failed for {p_moe}")

    if new_sm120 is not None:
        p_sm120.write_text(new_sm120, encoding="utf-8")
        log(f"Patched {p_sm120}")
    if new_hum is not None:
        p_humming.write_text(new_hum, encoding="utf-8")
        log(f"Patched {p_humming}")
    if new_moe is not None:
        p_moe.write_text(new_moe, encoding="utf-8")
        log(f"Patched {p_moe}")


def parse_metric(text: str, name: str) -> float:
    total = 0.0
    found = False
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        if line.startswith(name + "{") or line.startswith(name + " "):
            parts = line.rsplit(" ", 1)
            if len(parts) == 2:
                try:
                    total += float(parts[1])
                    found = True
                except ValueError:
                    pass
    return total if found else float("nan")


async def scrape_metrics(session: aiohttp.ClientSession, port: int) -> dict[str, Any]:
    try:
        async with session.get(
            f"http://127.0.0.1:{port}/metrics",
            timeout=aiohttp.ClientTimeout(total=5),
        ) as r:
            if r.status != 200:
                return {"ok": False}
            txt = await r.text()
    except Exception:
        return {"ok": False}
    row = {
        "gen_tok": parse_metric(txt, "vllm:generation_tokens_total"),
        "prm_tok": parse_metric(txt, "vllm:prompt_tokens_total"),
        "running": parse_metric(txt, "vllm:num_requests_running"),
        "waiting": parse_metric(txt, "vllm:num_requests_waiting"),
        "kv_pct": parse_metric(txt, "vllm:kv_cache_usage_perc") * 100.0,
        "preempt": parse_metric(txt, "vllm:num_preemptions_total"),
        "prefix_hits": parse_metric(txt, "vllm:prefix_cache_hits_total"),
        "prefix_queries": parse_metric(txt, "vllm:prefix_cache_queries_total"),
    }
    row["ok"] = all(math.isfinite(row[k]) for k in ("gen_tok", "prm_tok", "running", "waiting", "preempt"))
    return row


def dump_vllm_diag(log_path: Path, *, full_tail: bool = False) -> None:
    if not log_path.is_file():
        return
    lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    diag_keys = (
        "GPU KV cache size",
        "Maximum concurrency",
        "Available KV cache memory",
        "kv_cache_dtype",
        "enable_prefix_caching",
        "Model loading took",
        "Graph capturing finished",
        "CUDA",
        "ERROR",
        "Traceback",
    )
    hits = [ln for ln in lines if any(k in ln for k in diag_keys)]
    if hits:
        log("vLLM GPU0 startup diagnostics:")
        for ln in hits[-30:]:
            log("  " + ln)
    if full_tail:
        log("vLLM GPU0 log tail:")
        for ln in lines[-60:]:
            log("  " + ln)


def _is_valid_int_id_list(val: Any) -> bool:
    return isinstance(val, list) and len(val) > 0 and all(type(x) is int and 0 <= x < MAX_VOCAB_ID for x in val)


def _measured_band_for_len(total_tokens: int) -> str:
    if total_tokens >= 524_288:
        return "long_1m"
    if total_tokens >= 262_144:
        return "long_512k"
    if total_tokens >= 131_072:
        return "long_256k"
    if total_tokens >= 65_536:
        return "mid_128k"
    return "short_64k"


def _uniq8_ratio_exact(ids: list[int]) -> float:
    n = len(ids)
    if n < 8:
        return 1.0
    total = n - 7
    seen: set[int] = set()
    acc = 0
    for i, tid in enumerate(ids):
        acc = ((acc << 18) | tid) & MASK_144
        if i >= 7:
            seen.add(acc)
    return len(seen) / float(total)


def _repeat32_ratio_stride4(ids: list[int]) -> float:
    n = len(ids)
    if n < 64:
        return 0.0
    seen: set[tuple[int, ...]] = set()
    total = 0
    dups = 0
    t_ids = tuple(ids)
    for i in range(0, n - 31, 4):
        g = t_ids[i : i + 32]
        total += 1
        if g in seen:
            dups += 1
        else:
            seen.add(g)
    return (dups / float(total)) if total > 0 else 0.0


class IncrementalQualityTracker:
    """Lossless exact 144-bit 8-gram + stride-4 32-gram cumulative tracker updated
    incrementally per turn (O(len(turn)) per turn, zero event-loop blocking via to_thread)."""

    def __init__(self) -> None:
        self.tail7: list[int] = []
        self.tail31: list[int] = []
        self.total_len: int = 0
        self.u8_seen: set[int] = set()
        self.r32_seen: set[tuple[int, ...]] = set()
        self.r32_total: int = 0
        self.r32_dups: int = 0

    def preview_delta(
        self,
        new_turn_ids: list[int],
        *,
        min_uniq8: float,
        max_repeat32: float = 0.15,
    ) -> tuple[bool, str, float, float, dict[str, Any] | None]:
        """PURE read-only incremental check safe to run in `asyncio.to_thread` without mutating
        `self`; returns an immutable delta dict committed synchronously on the event loop."""
        new_u8: set[int] = set()
        combined8 = self.tail7 + new_turn_ids
        if len(combined8) >= 8:
            acc = 0
            for i, tid in enumerate(combined8):
                acc = ((acc << 18) | tid) & MASK_144
                if i >= 7 and acc not in self.u8_seen:
                    new_u8.add(acc)
        cand_len = self.total_len + len(new_turn_ids)
        cand_u8 = (len(self.u8_seen) + len(new_u8)) / float(cand_len - 7) if cand_len >= 8 else 1.0
        if cand_len >= 8 and cand_u8 < min_uniq8:
            return False, "cross_uniq8", cand_u8, 0.0, None

        new_r32: set[tuple[int, ...]] = set()
        add_total = 0
        add_dups = 0
        if cand_len >= 64:
            base_off = self.total_len - len(self.tail31)
            combined32 = tuple(self.tail31 + new_turn_ids)
            if self.total_len < 64:
                start_abs = 0
            else:
                first_new = max(0, self.total_len - 31)
                start_abs = ((first_new + 3) // 4) * 4
            for abs_i in range(start_abs, cand_len - 31, 4):
                rel_i = abs_i - base_off
                if rel_i < 0:
                    continue
                g = combined32[rel_i : rel_i + 32]
                add_total += 1
                if g in self.r32_seen or g in new_r32:
                    add_dups += 1
                else:
                    new_r32.add(g)
        cand_r32_total = self.r32_total + add_total
        cand_r32_dups = self.r32_dups + add_dups
        cand_r32 = (cand_r32_dups / float(cand_r32_total)) if cand_r32_total > 0 else 0.0
        if cand_len >= 64 and cand_r32 > max_repeat32:
            return False, "cross_repeat32", cand_u8, cand_r32, None

        buf31 = self.tail31 + new_turn_ids
        delta = {
            "new_u8": new_u8,
            "new_r32": new_r32,
            "r32_total": cand_r32_total,
            "r32_dups": cand_r32_dups,
            "total_len": cand_len,
            "tail7": combined8[-7:],
            "tail31": buf31 if cand_len < 64 else buf31[-31:],
        }
        return True, "ok", cand_u8, cand_r32, delta

    def commit_delta(self, delta: dict[str, Any]) -> None:
        """Apply a verified delta synchronously on the asyncio event loop (cancellation-safe)."""
        self.u8_seen.update(delta["new_u8"])
        self.r32_seen.update(delta["new_r32"])
        self.r32_total = delta["r32_total"]
        self.r32_dups = delta["r32_dups"]
        self.total_len = delta["total_len"]
        self.tail7 = delta["tail7"]
        self.tail31 = delta["tail31"]

    def current_uniq8(self) -> float:
        return (len(self.u8_seen) / float(self.total_len - 7)) if self.total_len >= 8 else 1.0


def _load_pinned_chroot_tokenizer() -> Any:
    """Load `tokenizer.json` from the pre-cached pinned HF snapshot and verify its exact SHA-256."""
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    tok_path = Path(hf_hub_download(MODEL_ID, "tokenizer.json", revision=MODEL_REV, local_files_only=True))
    tok_bytes = tok_path.read_bytes()
    tok_sha = hashlib.sha256(tok_bytes).hexdigest()
    if tok_sha != PINNED_TOKENIZER_JSON_SHA256:
        raise RuntimeError(f"Chroot tokenizer.json SHA mismatch: got={tok_sha} expected={PINNED_TOKENIZER_JSON_SHA256}")
    return Tokenizer.from_str(tok_bytes.decode("utf-8"))


def _has_nonblank_final_content_text_ids(a_ids: list[int], fast_tok: Any | None = None) -> bool:
    if not a_ids or a_ids[0] != MESSAGE_MODEL_TOKEN_ID or a_ids[-1] != MODEL_END_SAMPLING_TOKEN_ID:
        return False
    last_text = -1
    last_think = -1
    for i, tid in enumerate(a_ids):
        if tid == CONTENT_TEXT_TOKEN_ID:
            last_text = i
        elif tid == CONTENT_THINKING_TOKEN_ID:
            last_think = i
    if last_text < 0 or (last_think >= 0 and last_text < last_think):
        return False
    end_idx = len(a_ids) - 1
    for j in range(last_text + 1, end_idx):
        if a_ids[j] == END_MESSAGE_TOKEN_ID:
            end_idx = j
            break
    content_slice = a_ids[last_text + 1 : end_idx]
    if not any(tid < SPECIAL_MIN_ID for tid in content_slice):
        return False
    if fast_tok is not None and not fast_tok.decode(content_slice, skip_special_tokens=True).strip():
        return False
    return True


def _has_nonblank_answer_text_strict(raw_text: Any) -> bool:
    """Fail-closed: require a non-empty string with non-whitespace final answer text."""
    if not isinstance(raw_text, str) or not raw_text:
        return False
    marker = "<|content_text|>"
    idx = raw_text.rfind(marker)
    if idx >= 0:
        tail = raw_text[idx + len(marker) :]
        for stop_tok in ("<|end_message|>", "<|content_model_end_sampling|>"):
            si = tail.find(stop_tok)
            if si >= 0:
                tail = tail[:si]
        return bool(tail.strip())
    return bool(raw_text.strip())


def _audit_single_turn_sync(a_ids: list[int], raw_answer_text: Any) -> tuple[bool, str, float]:
    if not _is_valid_int_id_list(a_ids):
        return False, "invalid_ids", 0.0
    if a_ids[0] != MESSAGE_MODEL_TOKEN_ID or a_ids[-1] != MODEL_END_SAMPLING_TOKEN_ID:
        return False, "bad_boundaries", 0.0
    if BROKEN_TOOL_TOKEN_ID in a_ids:
        return False, "broken_tool_200049", 0.0
    if not _has_nonblank_final_content_text_ids(a_ids):
        return False, "missing_final_content_text_ids", 0.0
    if not _has_nonblank_answer_text_strict(raw_answer_text):
        return False, "blank_final_content_text", 0.0
    if _repeat32_ratio_stride4(a_ids) > 0.15:
        return False, "repeat32_loop", 0.0
    u8 = _uniq8_ratio_exact(a_ids)
    if len(a_ids) >= 8 and u8 < MIN_UNIQ8:
        return False, "low_uniq8", u8
    return True, "ok", u8


def _audit_and_preview_turn_sync(
    tracker: IncrementalQualityTracker,
    a_ids: list[int],
    raw_answer_text: Any,
) -> tuple[bool, str, float, float, dict[str, Any] | None]:
    ok1, reason1, u8_turn = _audit_single_turn_sync(a_ids, raw_answer_text)
    if not ok1:
        return False, reason1, u8_turn, 0.0, None
    ok_c, reason_c, cum_u8, _cum_r32, delta = tracker.preview_delta(a_ids, min_uniq8=MIN_UNIQ8)
    if not ok_c:
        return False, reason_c, u8_turn, cum_u8, None
    return True, "ok", u8_turn, cum_u8, delta


def _load_verified_queue(path: Path, expected_sha: str) -> list[dict[str, Any]]:
    raw = _read_regular_file_fd(path)
    actual = hashlib.sha256(raw).hexdigest()
    if not HEX64_RE.match(expected_sha) or actual != expected_sha:
        raise RuntimeError(f"Queue SHA mismatch: got={actual} expected={expected_sha}")
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for lineno, ln in enumerate(raw.decode("utf-8").splitlines(), 1):
        s = ln.strip()
        if not s:
            raise ValueError(f"Queue line {lineno} empty")
        rec = _strict_json_loads(s)
        rid = str(rec["id"]).strip()
        if not rid or rid in seen:
            raise ValueError(f"Queue line {lineno} missing/dup id")
        seen.add(rid)
        if bool(rec.get("is_smoke_queue")) != SMOKE_MODE:
            raise ValueError(f"Queue line {lineno} is_smoke_queue mismatch vs SMOKE_MODE={SMOKE_MODE}")
        if not SMOKE_MODE and rec.get("reasoning_effort") not in PROD_EFFORTS:
            raise ValueError(f"Queue line {lineno} effort={rec.get('reasoning_effort')!r} not in {sorted(PROD_EFFORTS)}")
        fu_ids = rec["followup_token_ids"]
        fu_sha = hashlib.sha256(json.dumps(fu_ids, separators=(",", ":")).encode("utf-8")).hexdigest()
        if fu_sha != rec["followup_sha256"]:
            raise ValueError(f"Queue line {lineno} followup_sha256 mismatch")
        rows.append(rec)
    return rows


def _verify_or_write_run_config(out_dir: Path) -> None:
    cfg_path = out_dir / ".run_config.json"
    expected = {
        "queue_sha256": QUEUE_SHA256,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REV,
        "max_len": MAX_LEN,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "default_effort": DEFAULT_EFFORT,
        "smoke_mode": SMOKE_MODE,
    }
    if cfg_path.exists() or cfg_path.is_symlink():
        existing = _strict_json_loads(_read_regular_file_fd(cfg_path).decode("utf-8"))
        if existing != expected:
            raise RuntimeError(
                f"Refusing resume: existing {cfg_path} config {existing!r} != current {expected!r}"
            )
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(expected, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    fd = os.open(str(cfg_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_NOFOLLOW, 0o600)
    try:
        os.write(fd, payload)
        os.fsync(fd)
    finally:
        os.close(fd)


SECRET_PATTERNS_REMOTE = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(r"\bsk-or-v1-[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bsk-(?:proj-|ant-|live-)?[A-Za-z0-9_\-]{20,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{20,}\b"),
)


def _scan_validated_done(
    out_dir: Path,
    queue_by_id: dict[str, dict[str, Any]],
    fast_tok: Any,
) -> tuple[set[str], int, int, int, int]:
    """Validate EVERY pre-existing shard in `out_dir/gpu0` fail-closed before resuming,
    with 100% parity with local `sync-shards` (non-empty shards, secret screening, exact
    string IDs, queue-derived qualification, and pinned-tokenizer decoded text check)."""
    done: set[str] = set()
    resumed_rows = 0
    resumed_qual_rows = 0
    resumed_total_tok = 0
    resumed_qual_tok = 0
    min_asst_frac = 0.50 if SMOKE_MODE else 0.85

    gpu_dir = out_dir / "gpu0"
    if not gpu_dir.is_dir():
        return done, 0, 0, 0, 0
    for entry in sorted(gpu_dir.iterdir()):
        if entry.name.startswith(".") or not entry.name.endswith(".jsonl"):
            continue
        if not SAFE_SHARD_RE.match(entry.name):
            raise RuntimeError(f"Unsafe shard filename in run dir: {entry.name!r}")
        raw = _read_regular_file_fd(entry)
        shard_rows = 0
        for lineno, ln in enumerate(raw.decode("utf-8").splitlines(), 1):
            s = ln.strip()
            if not s:
                raise RuntimeError(f"Corrupt blank line in existing shard {entry.name}:{lineno}")
            for pat in SECRET_PATTERNS_REMOTE:
                if pat.search(s):
                    raise RuntimeError(f"Existing shard {entry.name}:{lineno} matched secret pattern")
            rec = _strict_json_loads(s)
            if not isinstance(rec, dict):
                raise RuntimeError(f"Non-object row in existing shard {entry.name}:{lineno}")
            rid_raw = rec.get("id")
            if not isinstance(rid_raw, str) or not rid_raw.strip():
                raise RuntimeError(f"Missing/non-string id in existing shard {entry.name}:{lineno}")
            rid = rid_raw.strip()
            q_row = queue_by_id.get(rid)
            if q_row is None:
                raise RuntimeError(f"Unrecognized trace id {rid!r} in existing shard {entry.name}:{lineno}")
            if rid in done:
                raise RuntimeError(f"Duplicate trace id {rid!r} in existing shard {entry.name}:{lineno}")
            if rec.get("queue_sha256") != QUEUE_SHA256 or rec.get("model") != MODEL_ID or rec.get("model_revision") != MODEL_REV:
                raise RuntimeError(f"Stale queue/model in existing shard {entry.name}:{lineno}")
            if rec.get("api_backend") != "hf_jobs_vllm_nvfp4" or rec.get("strip_system_in_pack") is not False:
                raise RuntimeError(f"Invalid backend/strip flag in existing shard {entry.name}:{lineno}")
            if not SMOKE_MODE:
                if rec.get("temperature") != 1.0 or rec.get("top_p") != 1.0:
                    raise RuntimeError(f"Non-native sampling in existing shard {entry.name}:{lineno}")
                if rec.get("reasoning_effort") not in PROD_EFFORTS:
                    raise RuntimeError(f"Non-production effort in existing shard {entry.name}:{lineno}")
            if rec.get("finish_reason") != "stop" or rec.get("multiturn") is not True:
                raise RuntimeError(f"Invalid finish/multiturn in existing shard {entry.name}:{lineno}")
            early = rec.get("stopped_early_reason")
            if early is not None and (not isinstance(early, str) or not EARLY_REASON_RE.match(early)):
                raise RuntimeError(f"Invalid stopped_early_reason in existing shard {entry.name}:{lineno}")
            p_ids = rec.get("prompt_token_ids")
            t_ids = rec.get("token_ids")
            if not _is_valid_int_id_list(p_ids) or not _is_valid_int_id_list(t_ids):
                raise RuntimeError(f"Invalid token_ids in existing shard {entry.name}:{lineno}")
            full_ids = p_ids + t_ids
            spans = rec.get("turn_spans")
            if not isinstance(spans, list) or len(spans) < 4 or len(spans) % 2 != 0:
                raise RuntimeError(f"Invalid turn_spans in existing shard {entry.name}:{lineno}")
            cursor = 0
            user_toks = 0
            asst_toks = 0
            all_asst: list[int] = []
            for si, sp in enumerate(spans):
                if not isinstance(sp, dict):
                    raise RuntimeError(f"Non-object span in existing shard {entry.name}:{lineno}")
                want_role = "user" if si % 2 == 0 else "assistant"
                if sp.get("role") != want_role:
                    raise RuntimeError(f"Bad span role in existing shard {entry.name}:{lineno}")
                ntok = sp.get("n_tokens")
                if type(ntok) is not int or ntok <= 0:
                    raise RuntimeError(f"Bad n_tokens in existing shard {entry.name}:{lineno}")
                seg = full_ids[cursor : cursor + ntok]
                if len(seg) != ntok:
                    raise RuntimeError(f"Span overrun in existing shard {entry.name}:{lineno}")
                if si % 2 == 0:
                    if si == 0 and ntok != len(p_ids):
                        raise RuntimeError(f"Bad turn0 user span length in existing shard {entry.name}:{lineno}")
                    if seg[-1] != END_MESSAGE_TOKEN_ID:
                        raise RuntimeError(f"Bad user end in existing shard {entry.name}:{lineno}")
                    if si > 0 and (len(seg) < 4 or seg[0] != MESSAGE_USER_TOKEN_ID or seg[1] != CONTENT_TEXT_TOKEN_ID):
                        raise RuntimeError(f"Bad follow-up user prefix in existing shard {entry.name}:{lineno}")
                    user_toks += ntok
                else:
                    if sp.get("finish_reason") != "stop":
                        raise RuntimeError(f"Non-stop span in existing shard {entry.name}:{lineno}")
                    if seg[0] != MESSAGE_MODEL_TOKEN_ID or seg[-1] != MODEL_END_SAMPLING_TOKEN_ID:
                        raise RuntimeError(f"Bad assistant bounds in existing shard {entry.name}:{lineno}")
                    if BROKEN_TOOL_TOKEN_ID in seg or not _has_nonblank_final_content_text_ids(seg, fast_tok=fast_tok):
                        raise RuntimeError(f"Defective/blank assistant span in existing shard {entry.name}:{lineno}")
                    if _repeat32_ratio_stride4(seg) > 0.15 or (len(seg) >= 8 and _uniq8_ratio_exact(seg) < MIN_UNIQ8):
                        raise RuntimeError(f"Low-quality assistant span in existing shard {entry.name}:{lineno}")
                    asst_toks += ntok
                    all_asst.extend(seg)
                cursor += ntok
            num_turns = len(spans) // 2
            asst_frac = asst_toks / float(len(full_ids))
            derived_qual = (
                num_turns >= int(q_row["min_turns"])
                and len(full_ids) >= int(q_row["min_keep_tokens"])
                and asst_frac >= min_asst_frac
            )
            if (
                cursor != len(full_ids)
                or rec.get("num_turns") != num_turns
                or rec.get("total_tokens") != len(full_ids)
                or rec.get("user_tokens") != user_toks
                or rec.get("assistant_tokens") != asst_toks
                or rec.get("measured_context_band") != _measured_band_for_len(len(full_ids))
                or rec.get("target_context_band") != str(q_row.get("context_band") or "")
                or rec.get("reasoning_effort") != str(q_row.get("reasoning_effort") or "")
                or not derived_qual
                or rec.get("qualifies_for_target_band") is not True
                or _repeat32_ratio_stride4(all_asst) > 0.15
                or (len(all_asst) >= 8 and _uniq8_ratio_exact(all_asst) < MIN_UNIQ8)
            ):
                raise RuntimeError(f"Quality/qualification mismatch in existing shard {entry.name}:{lineno}")
            has_any_ch = any(ck in q_row for ck in CHAPTER_META_KEYS)
            if has_any_ch:
                ch0 = q_row.get("chapter_seed_ids")
                if not isinstance(ch0, list) or not ch0:
                    raise RuntimeError(f"Malformed chapter provenance on queue row {rid!r}")
                planned_n = len(ch0)
                exp_used_n = _used_chapter_count(q_row, num_turns, planned_n)
                if (
                    type(rec.get("planned_num_chapters")) is not int
                    or rec.get("planned_num_chapters") != planned_n
                    or type(rec.get("used_num_chapters")) is not int
                    or rec.get("used_num_chapters") != exp_used_n
                    or any(
                        not isinstance(q_row.get(ck), list)
                        or len(q_row[ck]) != planned_n
                        or rec.get(ck) != q_row[ck][:exp_used_n]
                        for ck in CHAPTER_PROV_KEYS
                    )
                ):
                    raise RuntimeError(f"Chapter provenance mismatch in existing shard {entry.name}:{lineno}")
            done.add(rid)
            shard_rows += 1
            resumed_rows += 1
            resumed_total_tok += len(full_ids)
            resumed_qual_rows += 1
            resumed_qual_tok += len(full_ids)
        if shard_rows == 0:
            raise RuntimeError(f"Empty shard (0 rows): {entry.name}")
    return done, resumed_rows, resumed_qual_rows, resumed_total_tok, resumed_qual_tok


def _write_shard_atomic_excl(out_dir: Path, run_id: str, shard_idx: int, payload: bytes) -> Path:
    gpu_dir = out_dir / "gpu0"
    gpu_dir.mkdir(parents=True, exist_ok=True)
    full_sha = hashlib.sha256(payload).hexdigest()
    final_name = f"{run_id}_{shard_idx:06d}_{full_sha[:32]}.jsonl"
    tmp_name = f".tmp.{final_name}.{secrets.token_hex(4)}"
    dfd = os.open(str(gpu_dir), os.O_RDONLY | os.O_DIRECTORY | O_NOFOLLOW)
    try:
        fd = os.open(tmp_name, os.O_RDWR | os.O_CREAT | os.O_EXCL | O_NOFOLLOW, 0o600, dir_fd=dfd)
        linked = False
        try:
            view = memoryview(payload)
            written = 0
            while written < len(payload):
                n = os.write(fd, view[written:])
                if n <= 0:
                    raise OSError("short write")
                written += n
            os.fsync(fd)
            os.lseek(fd, 0, os.SEEK_SET)
            rb1 = hashlib.sha256()
            while True:
                c = os.read(fd, 1 << 20)
                if not c:
                    break
                rb1.update(c)
            if rb1.hexdigest() != full_sha:
                raise RuntimeError("Pre-link shard readback SHA mismatch")
            os.link(f"/proc/self/fd/{fd}", final_name, dst_dir_fd=dfd, follow_symlinks=True)
            linked = True
            os.lseek(fd, 0, os.SEEK_SET)
            rb2 = hashlib.sha256()
            while True:
                c = os.read(fd, 1 << 20)
                if not c:
                    break
                rb2.update(c)
            if rb2.hexdigest() != full_sha:
                raise RuntimeError("Post-link same-inode modification on shard!")
            os.fsync(dfd)
        except BaseException:
            if linked:
                try:
                    os.unlink(final_name, dir_fd=dfd)
                except FileNotFoundError:
                    pass
                os.fsync(dfd)
            raise
        finally:
            os.close(fd)
            try:
                os.unlink(tmp_name, dir_fd=dfd)
            except OSError:
                pass
        try:
            os.fsync(dfd)
        except OSError:
            pass
    finally:
        os.close(dfd)
    return gpu_dir / final_name


CHAPTER_PROV_KEYS = (
    "chapter_seed_ids",
    "chapter_sources",
    "chapter_prompt_sha256s",
    "chapter_raw_prompt_sha256s",
)
CHAPTER_META_KEYS = ("multichapter", "num_chapters", "turns_per_chapter") + CHAPTER_PROV_KEYS


def _used_chapter_count(item: dict[str, Any], turns_done: int, planned_chapters: int) -> int:
    tpc_raw = item.get("turns_per_chapter")
    tpc = tpc_raw if (type(tpc_raw) is int and tpc_raw >= 1) else 5
    return min(planned_chapters, max(1, (turns_done + tpc - 1) // tpc))


def _extract_provenance(item: dict[str, Any], rid: str, turns_done: int) -> dict[str, Any]:
    out: dict[str, Any] = {
        "orig_id": str(item.get("orig_id") or rid),
        "queue_sha256": QUEUE_SHA256,
        "prompt_sha256": str(item["prompt_sha256"]),
        "raw_prompt_sha256": str(item["raw_prompt_sha256"]),
        "turn0_prompt_ids_sha256": str(item["turn0_prompt_ids_sha256"]),
        "followup_sha256": str(item["followup_sha256"]),
    }
    if isinstance(item.get("source_keys"), list):
        out["source_keys"] = list(item["source_keys"])
    has_any_ch = any(k in item for k in CHAPTER_META_KEYS)
    if has_any_ch:
        ch_lists: dict[str, list[Any]] = {}
        planned_n: int | None = None
        for ck in CHAPTER_PROV_KEYS:
            cv = item.get(ck)
            if not isinstance(cv, list) or not cv:
                raise RuntimeError(f"Missing/invalid {ck} on queue row {rid!r}")
            if planned_n is None:
                planned_n = len(cv)
            elif len(cv) != planned_n:
                raise RuntimeError(f"Inconsistent chapter provenance lengths on queue row {rid!r}")
            ch_lists[ck] = cv
        assert planned_n is not None
        used_n = _used_chapter_count(item, turns_done, planned_n)
        out["planned_num_chapters"] = planned_n
        out["used_num_chapters"] = used_n
        for ck, cv in ch_lists.items():
            out[ck] = list(cv[:used_n])
    return out


async def _post_json_retry(
    session: aiohttp.ClientSession,
    url: str,
    body: dict[str, Any],
    shutdown_ev: asyncio.Event,
) -> tuple[dict[str, Any] | None, str | None, str | None]:
    """Returns `(parsed_json, short_safe_code, log_detail)` — ONLY `short_safe_code` ever enters JSONL."""
    last_code = "http_error"
    last_detail = ""
    for attempt in range(4):
        if shutdown_ev.is_set():
            return None, "shutdown", "shutdown"
        try:
            async with session.post(url, json=body) as resp:
                raw = await resp.text()
                if resp.status == 400:
                    return None, "http_400", f"HTTP 400: {raw[:200]}"
                if resp.status != 200:
                    last_code = f"http_{resp.status}"
                    last_detail = f"HTTP {resp.status}: {raw[:200]}"
                    await asyncio.sleep(min(2.0 * (attempt + 1), 10.0))
                    continue
                try:
                    return _strict_json_loads(raw), None, None
                except Exception as exc:
                    return None, "bad_json", repr(exc)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            last_code = "conn_error"
            last_detail = repr(exc)
            await asyncio.sleep(min(2.0 * (attempt + 1), 10.0))
    return None, last_code, last_detail


async def run_longctx_generate(
    proc: subprocess.Popen[Any],
    port: int,
    shutdown_ev: asyncio.Event,
    job_t_start: float,
    fast_tok: Any,
) -> tuple[int, dict[str, Any]]:
    q_path = Path(QUEUE_PATH)
    out_dir = Path(OUT_DIR)
    all_rows = _load_verified_queue(q_path, QUEUE_SHA256)
    queue_by_id = {str(r["id"]).strip(): r for r in all_rows}
    _verify_or_write_run_config(out_dir)
    done_ids, res_rows, res_qual_rows, res_tot_tok, res_qual_tok = _scan_validated_done(
        out_dir, queue_by_id, fast_tok
    )

    pending: list[dict[str, Any]] = []
    for row in all_rows:
        rid = str(row["id"]).strip()
        if rid in done_ids:
            continue
        pending.append(row)
        if MAX_ROWS > 0 and len(pending) >= MAX_ROWS:
            break

    log(
        f"Long-context plan: queue={len(all_rows)} resumed_done={res_rows} (qual_tok={res_qual_tok / 1e6:.2f}M) "
        f"pending={len(pending)} streams={STREAMS_PER_GPU} shard_rows={SHARD_ROWS} "
        f"target_qual_tokens={TARGET_TOTAL_TOKENS} smoke={SMOKE_MODE} temp={TEMPERATURE} top_p={TOP_P}"
    )
    if not SMOKE_MODE and TARGET_TOTAL_TOKENS > 0 and res_qual_tok >= TARGET_TOTAL_TOKENS:
        log(f"Resumed qualifying tokens ({res_qual_tok}) already >= target ({TARGET_TOTAL_TOKENS}); nothing to generate.")
        return 0, {"completed": 0, "resumed_done": res_rows, "resumed_qual_tokens": res_qual_tok, "token_target_reached": True}
    if not pending:
        if proc.poll() is not None:
            return 1, {"completed": 0, "resumed_done": res_rows, "pending": 0, "server_died": True}
        if SMOKE_MODE:
            ok_smoke = (res_rows == len(all_rows)) and (TARGET_TOTAL_TOKENS == 0 or res_qual_tok >= TARGET_TOTAL_TOKENS)
            return (0 if ok_smoke else 2), {
                "completed": 0,
                "resumed_done": res_rows,
                "resumed_qual_tokens": res_qual_tok,
                "pending": 0,
                "smoke_complete": ok_smoke,
            }
        if TARGET_TOTAL_TOKENS > 0 and res_qual_tok < TARGET_TOTAL_TOKENS:
            return 2, {
                "completed": 0,
                "resumed_done": res_rows,
                "resumed_qual_tokens": res_qual_tok,
                "pending": 0,
                "underfilled_target": True,
            }
        if res_qual_rows == 0 or res_qual_rows * 2 <= len(all_rows):
            return 2, {"completed": 0, "resumed_done": res_rows, "resumed_qual_rows": res_qual_rows, "pending": 0}
        return 0, {"completed": 0, "resumed_done": res_rows, "resumed_qual_tokens": res_qual_tok, "pending": 0}

    connector = aiohttp.TCPConnector(
        limit=STREAMS_PER_GPU + 32,
        limit_per_host=STREAMS_PER_GPU + 32,
        force_close=False,
        keepalive_timeout=600,
    )
    # ZERO sock_read timeout — deep long-context turns run strictly uncapped!
    timeout = aiohttp.ClientTimeout(total=None, connect=60, sock_connect=60)

    work_q: asyncio.Queue[tuple[int, dict[str, Any]]] = asyncio.Queue()
    for idx, row in enumerate(pending):
        work_q.put_nowait((idx, row))

    state: dict[str, Any] = {
        "completed": 0,
        "qualifying_rows": 0,
        "dropped": 0,
        "turns_completed": 0,
        "early_prefix_kept": 0,
        "resumed_done": res_rows,
        "resumed_qual_rows": res_qual_rows,
        "resumed_total_tokens": res_tot_tok,
        "resumed_qual_tokens": res_qual_tok,
        "total_tokens": 0,
        "qualifying_tokens": 0,
        "assistant_tokens": 0,
        "user_tokens": 0,
        "shards_published": 0,
        "server_died": False,
        "interrupted": False,
        "time_limit_reached": False,
        "drain_timeout_reached": False,
        "token_target_reached": False,
    }
    buf_lines: list[str] = []
    shard_idx = 0
    flush_tasks: set[asyncio.Task[Any]] = set()
    flush_errors: list[BaseException] = []
    soft_stop_ev = asyncio.Event()
    soft_stop_since: list[float] = []

    def _cum_qual_tokens() -> int:
        return state["resumed_qual_tokens"] + state["qualifying_tokens"]

    def _on_flush_done(t: asyncio.Task[Any]) -> None:
        flush_tasks.discard(t)
        if not t.cancelled():
            exc = t.exception()
            if exc is not None:
                flush_errors.append(exc)
                log(f"FATAL: async shard flush failed: {exc!r}")
                shutdown_ev.set()

    def _schedule_flush() -> None:
        nonlocal shard_idx
        if not buf_lines:
            return
        lines = list(buf_lines)
        buf_lines.clear()
        sidx = shard_idx
        shard_idx += 1
        payload = "".join(lines).encode("utf-8")
        nrows = len(lines)
        snap_done = state["completed"]
        snap_qtok = _cum_qual_tokens()

        async def _do_write() -> None:
            fin_p = await asyncio.to_thread(_write_shard_atomic_excl, out_dir, RUN_ID, sidx, payload)
            state["shards_published"] += 1
            log(
                f"[shard] published {fin_p.name} (rows={nrows}, run_done={snap_done}/{len(pending)}, "
                f"cum_qual_tok={snap_qtok / 1e6:.2f}M)"
            )

        t = asyncio.create_task(_do_write())
        flush_tasks.add(t)
        t.add_done_callback(_on_flush_done)

    def _flush_sync() -> None:
        nonlocal shard_idx
        if not buf_lines:
            return
        lines = list(buf_lines)
        buf_lines.clear()
        sidx = shard_idx
        shard_idx += 1
        fin_p = _write_shard_atomic_excl(out_dir, RUN_ID, sidx, "".join(lines).encode("utf-8"))
        state["shards_published"] += 1
        log(
            f"[shard] final-published {fin_p.name} (rows={len(lines)}, run_done={state['completed']}/{len(pending)}, "
            f"cum_qual_tok={_cum_qual_tokens() / 1e6:.2f}M)"
        )

    def _trigger_soft_stop(tag: str) -> None:
        if not soft_stop_ev.is_set():
            soft_stop_ev.set()
            soft_stop_since.append(time.monotonic())
            log(f"[soft-stop] {tag} — draining active turns (grace={DRAIN_GRACE_S:.0f}s)...")

    def _commit_trajectory_sync(
        worker_id: int,
        rid: str,
        item: dict[str, Any],
        effort: str,
        band: str,
        p_ids_0: list[int],
        running_ids: list[int],
        user_toks: int,
        asst_toks: int,
        turns_done: int,
        turn_spans: list[dict[str, Any]],
        tracker: IncrementalQualityTracker,
        traj_t0: float,
        stopped_early_reason: str | None,
    ) -> bool:
        min_turns = int(item["min_turns"])
        min_keep_tokens = int(item["min_keep_tokens"])
        min_asst_frac = 0.50 if SMOKE_MODE else 0.85
        if turns_done < min_turns:
            state["dropped"] += 1
            log(f"[drop] w{worker_id} id={rid} turns={turns_done} < min_turns={min_turns} early={stopped_early_reason}")
            return False
        if len(running_ids) < min_keep_tokens:
            state["dropped"] += 1
            log(f"[drop] w{worker_id} id={rid} tot={len(running_ids)} < min_keep={min_keep_tokens} turns={turns_done} early={stopped_early_reason}")
            return False
        asst_frac = asst_toks / float(len(running_ids))
        if asst_frac < min_asst_frac:
            state["dropped"] += 1
            log(f"[drop] w{worker_id} id={rid} asst_frac={asst_frac:.4f} < {min_asst_frac}")
            return False
        overall_u8 = tracker.current_uniq8()
        if tracker.total_len >= 8 and overall_u8 < MIN_UNIQ8:
            state["dropped"] += 1
            log(f"[drop] w{worker_id} id={rid} overall_u8={overall_u8:.3f} < {MIN_UNIQ8}")
            return False

        if stopped_early_reason is not None and not EARLY_REASON_RE.match(stopped_early_reason):
            stopped_early_reason = "shutdown"

        measured_band = _measured_band_for_len(len(running_ids))
        qualifies = (turns_done >= min_turns) and (len(running_ids) >= min_keep_tokens) and (asst_frac >= min_asst_frac)
        has_reasoning = CONTENT_THINKING_TOKEN_ID in running_ids[len(p_ids_0) :]
        rec: dict[str, Any] = {
            "id": rid,
            "model": MODEL_ID,
            "model_revision": MODEL_REV,
            "api_backend": "hf_jobs_vllm_nvfp4",
            "multiturn": True,
            "source": str(item.get("source") or "longctx_multiturn"),
            "domain": str(item.get("domain") or ""),
            "pillar": str(item.get("pillar") or ""),
            "task": str(item.get("task") or ""),
            "kind": str(item.get("kind") or "generated"),
            "context_band": measured_band,
            "target_context_band": band,
            "measured_context_band": measured_band,
            "qualifies_for_target_band": qualifies,
            "reasoning_effort": effort,
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "finish_reason": "stop",
            "has_reasoning": has_reasoning,
            "strip_system_in_pack": False,
            "num_turns": turns_done,
            "total_tokens": len(running_ids),
            "user_tokens": user_toks,
            "assistant_tokens": asst_toks,
            "assistant_fraction": round(asst_frac, 4),
            "overall_asst_uniq8": round(overall_u8, 4),
            "stopped_early_reason": stopped_early_reason,
            "turn_spans": turn_spans,
            "prompt_token_ids": p_ids_0,
            "token_ids": running_ids[len(p_ids_0) :],
            "request_seconds": round(time.monotonic() - traj_t0, 2),
            "at": time.time(),
            **_extract_provenance(item, rid, turns_done),
        }
        buf_lines.append(json.dumps(rec, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
        state["completed"] += 1
        state["total_tokens"] += len(running_ids)
        state["assistant_tokens"] += asst_toks
        state["user_tokens"] += user_toks
        if qualifies:
            state["qualifying_rows"] += 1
            state["qualifying_tokens"] += len(running_ids)
        if stopped_early_reason is not None:
            state["early_prefix_kept"] += 1

        log(
            f"[done] w{worker_id} id={rid} turns={turns_done} tot={len(running_ids)} band={measured_band} "
            f"asst={asst_toks} ({100.0 * asst_frac:.1f}%) u8={overall_u8:.3f} "
            f"dt={time.monotonic() - traj_t0:.1f}s early={stopped_early_reason}"
        )
        return True

    t_start = time.monotonic()
    chat_url = f"http://127.0.0.1:{port}/v1/chat/completions"
    comp_url = f"http://127.0.0.1:{port}/v1/completions"

    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        async def monitor_loop() -> None:
            m_prev = await scrape_metrics(session, port)
            t_prev = time.monotonic()
            while not shutdown_ev.is_set():
                for _ in range(30):
                    if shutdown_ev.is_set():
                        return
                    now_m = time.monotonic()
                    if STOP_AFTER_S > 0 and (now_m - job_t_start) >= STOP_AFTER_S and not soft_stop_ev.is_set():
                        state["time_limit_reached"] = True
                        _trigger_soft_stop(f"wall-clock budget {STOP_AFTER_S:.0f}s")
                    if soft_stop_since and DRAIN_GRACE_S > 0 and (now_m - soft_stop_since[0]) >= DRAIN_GRACE_S:
                        log(f"[drain-timeout] Active turns exceeded {DRAIN_GRACE_S:.0f}s grace — triggering clean shutdown.")
                        state["drain_timeout_reached"] = True
                        shutdown_ev.set()
                        return
                    await asyncio.sleep(1.0)
                if proc.poll() is not None:
                    log(f"FATAL: vLLM GPU0 exited with rc={proc.returncode}!")
                    state["server_died"] = True
                    shutdown_ev.set()
                    return
                m_now = await scrape_metrics(session, port)
                t_now = time.monotonic()
                if not m_now.get("ok") or not m_prev.get("ok"):
                    if m_now.get("ok"):
                        m_prev, t_prev = m_now, t_now
                    continue
                dt_i = max(1e-6, t_now - t_prev)
                gen_s = (m_now["gen_tok"] - m_prev["gen_tok"]) / dt_i
                hit_rate = ""
                if math.isfinite(m_now.get("prefix_hits", float("nan"))) and math.isfinite(m_now.get("prefix_queries", float("nan"))):
                    dq = m_now["prefix_queries"] - m_prev.get("prefix_queries", 0.0)
                    dh = m_now["prefix_hits"] - m_prev.get("prefix_hits", 0.0)
                    if dq > 0:
                        hit_rate = f" pfx_hit={100.0 * dh / dq:.1f}%"
                log(
                    f"[live] done={state['completed']}/{len(pending)} qual={state['qualifying_rows']} drop={state['dropped']} "
                    f"turns={state['turns_completed']} cum_qual_tok={_cum_qual_tokens() / 1e6:.2f}M | "
                    f"GEN={gen_s:.1f} tok/s run={m_now['running']:.0f} wait={m_now['waiting']:.0f} "
                    f"kv={m_now['kv_pct']:.1f}% preempt={m_now['preempt']:.0f}{hit_rate} | {query_gpu_telemetry()}"
                )
                m_prev, t_prev = m_now, t_now

        async def worker(worker_id: int) -> None:
            min_asst_frac = 0.50 if SMOKE_MODE else 0.85
            while not shutdown_ev.is_set() and not soft_stop_ev.is_set():
                if not SMOKE_MODE and TARGET_TOTAL_TOKENS > 0 and _cum_qual_tokens() >= TARGET_TOTAL_TOKENS:
                    state["token_target_reached"] = True
                    _trigger_soft_stop(f"target_qual_tokens={TARGET_TOTAL_TOKENS}")
                    return
                try:
                    idx, item = work_q.get_nowait()
                except asyncio.QueueEmpty:
                    return

                rid = str(item["id"]).strip()
                effort = str(item.get("reasoning_effort") or DEFAULT_EFFORT).strip() or DEFAULT_EFFORT
                target_tokens = int(item["target_tokens"])
                min_turns = int(item["min_turns"])
                max_turns = int(item["max_turns"])
                fu_ids_list: list[list[int]] = item["followup_token_ids"]
                band = str(item.get("context_band") or "long_256k")
                traj_t0 = time.monotonic()

                # ---------------- Turn 0: /v1/chat/completions (strictly uncapped) ----------------
                body0 = {
                    "model": "inkling-2-mini",
                    "messages": [{"role": "user", "content": item["prompt"]}],
                    "return_token_ids": True,
                    "reasoning_effort": effort,
                    "temperature": TEMPERATURE,
                    "top_p": TOP_P,
                    "seed": BASE_SEED + idx * 100,
                }
                data0, err0_code, err0_det = await _post_json_retry(session, chat_url, body0, shutdown_ev)
                if data0 is None:
                    if not shutdown_ev.is_set():
                        state["dropped"] += 1
                        log(f"[drop] w{worker_id} id={rid} turn0_{err0_code} ({err0_det})")
                    continue

                ch0 = (data0.get("choices") or [{}])[0]
                p_ids_0 = data0.get("prompt_token_ids") or ch0.get("prompt_token_ids") or []
                a_ids_0 = ch0.get("token_ids") or []
                usage0 = data0.get("usage") or {}
                fr0 = ch0.get("finish_reason")
                if (
                    not _is_valid_int_id_list(p_ids_0)
                    or not _is_valid_int_id_list(a_ids_0)
                    or len(p_ids_0) != usage0.get("prompt_tokens")
                    or len(a_ids_0) != usage0.get("completion_tokens")
                    or fr0 != "stop"
                ):
                    state["dropped"] += 1
                    log(f"[drop] w{worker_id} id={rid} turn0_bad_resp fr={fr0!r} lens=({len(p_ids_0)},{len(a_ids_0)})")
                    continue

                p0_sha = hashlib.sha256(json.dumps(p_ids_0, separators=(",", ":")).encode("utf-8")).hexdigest()
                if p0_sha != item["turn0_prompt_ids_sha256"]:
                    state["dropped"] += 1
                    log(
                        f"[drop] w{worker_id} id={rid} turn0_prompt_ids_sha_mismatch "
                        f"got={p0_sha[:16]} exp={item['turn0_prompt_ids_sha256'][:16]}"
                    )
                    continue

                tracker = IncrementalQualityTracker()
                msg0 = ch0.get("message") or {}
                raw_txt_0 = msg0.get("content") if isinstance(msg0.get("content"), str) else ""
                ok0, reason0, u8_0, _, delta0 = await asyncio.to_thread(
                    _audit_and_preview_turn_sync, tracker, a_ids_0, raw_txt_0
                )
                if not ok0 or delta0 is None:
                    state["dropped"] += 1
                    log(f"[drop] w{worker_id} id={rid} turn0_audit={reason0} len={len(a_ids_0)}")
                    continue
                tracker.commit_delta(delta0)

                running_ids: list[int] = list(p_ids_0) + list(a_ids_0)
                turn_spans: list[dict[str, Any]] = [
                    {"turn": 0, "role": "user", "n_tokens": len(p_ids_0)},
                    {"turn": 0, "role": "assistant", "n_tokens": len(a_ids_0), "uniq8": round(u8_0, 4), "finish_reason": "stop"},
                ]
                user_toks = len(p_ids_0)
                asst_toks = len(a_ids_0)
                turns_done = 1
                state["turns_completed"] += 1
                stopped_early_reason: str | None = None
                log(
                    f"[turn] w{worker_id} id={rid} t=0/{max_turns - 1} +u={len(p_ids_0)} +a={len(a_ids_0)} "
                    f"tot={len(running_ids)}/{target_tokens} u8={u8_0:.3f}"
                )

                # ---------------- Turns t >= 1: /v1/completions (bit-exact KV prefix continuation) ----------------
                cancelled_mid_traj = False
                try:
                    for t in range(1, max_turns):
                        if shutdown_ev.is_set():
                            stopped_early_reason = "shutdown"
                            break
                        if soft_stop_ev.is_set():
                            stopped_early_reason = "soft_stop_drain"
                            break
                        if turns_done >= min_turns and len(running_ids) >= target_tokens:
                            break
                        if t - 1 >= len(fu_ids_list):
                            stopped_early_reason = "exhausted_followups"
                            break

                        fu_ids = fu_ids_list[t - 1]
                        next_prompt_ids = running_ids + fu_ids
                        remaining = MAX_LEN - len(next_prompt_ids)
                        if remaining < MIN_TURN_HEADROOM:
                            stopped_early_reason = "near_max_model_len"
                            break

                        body_t = {
                            "model": "inkling-2-mini",
                            "prompt": next_prompt_ids,
                            "max_tokens": remaining,  # Full remaining physical window — zero artificial cap!
                            "temperature": TEMPERATURE,
                            "top_p": TOP_P,
                            "seed": BASE_SEED + idx * 100 + t,
                            "stop_token_ids": [MODEL_END_SAMPLING_TOKEN_ID],
                            "include_stop_str_in_output": True,
                            "skip_special_tokens": False,
                            "return_token_ids": True,
                        }
                        data_t, err_code, err_det = await _post_json_retry(session, comp_url, body_t, shutdown_ev)
                        if data_t is None:
                            stopped_early_reason = f"turn_{t}_{err_code}"
                            log(f"[stop-early] w{worker_id} id={rid} t={t} code={stopped_early_reason} ({err_det})")
                            break

                        ch_t = (data_t.get("choices") or [{}])[0]
                        p_ids_t = data_t.get("prompt_token_ids")
                        if p_ids_t is None:
                            p_ids_t = ch_t.get("prompt_token_ids")
                        if isinstance(p_ids_t, list) and len(p_ids_t) == 1 and isinstance(p_ids_t[0], list):
                            p_ids_t = p_ids_t[0]
                        a_ids_t = ch_t.get("token_ids") or []
                        usage_t = data_t.get("usage") or {}
                        fr_t = ch_t.get("finish_reason")

                        # Fail-closed bit-exact prompt echo verification (NEVER accept missing prompt_token_ids!)
                        if p_ids_t is None or p_ids_t != next_prompt_ids:
                            stopped_early_reason = f"turn_{t}_prompt_ids_mismatch"
                            log(
                                f"[stop-early] w{worker_id} id={rid} t={t} prompt_ids_mismatch "
                                f"got_none={p_ids_t is None} got_len={len(p_ids_t) if isinstance(p_ids_t, list) else -1} "
                                f"exp_len={len(next_prompt_ids)}"
                            )
                            break

                        if (
                            not _is_valid_int_id_list(a_ids_t)
                            or len(a_ids_t) != usage_t.get("completion_tokens")
                            or usage_t.get("prompt_tokens") != len(next_prompt_ids)
                            or fr_t != "stop"
                        ):
                            stopped_early_reason = f"turn_{t}_bad_resp"
                            log(f"[stop-early] w{worker_id} id={rid} t={t} fr={fr_t!r} a_len={len(a_ids_t)}")
                            break

                        # Guard per-turn assistant fraction BEFORE mutating tracker/running_ids so a short
                        # late turn never invalidates an already-qualifying prefix!
                        cand_asst_toks = asst_toks + len(a_ids_t)
                        cand_total_toks = len(running_ids) + len(fu_ids) + len(a_ids_t)
                        if (
                            turns_done >= min_turns
                            and len(running_ids) >= int(item["min_keep_tokens"])
                            and (cand_asst_toks / float(cand_total_toks)) < min_asst_frac
                        ):
                            stopped_early_reason = f"turn_{t}_low_asst_frac"
                            log(f"[stop-early] w{worker_id} id={rid} t={t} cand_asst_frac < {min_asst_frac}")
                            break

                        raw_txt_t = ch_t.get("text") if isinstance(ch_t.get("text"), str) else ""
                        ok_t, reason_t, u8_t, cum_u8, delta_t = await asyncio.to_thread(
                            _audit_and_preview_turn_sync, tracker, a_ids_t, raw_txt_t
                        )
                        if not ok_t or delta_t is None:
                            stopped_early_reason = f"turn_{t}_{reason_t}"
                            log(
                                f"[stop-early] w{worker_id} id={rid} t={t} audit={reason_t} "
                                f"a_len={len(a_ids_t)} keeping_clean_prefix={len(running_ids)}"
                            )
                            break

                        # Commit tracker + trajectory state atomically on the event loop AFTER await!
                        tracker.commit_delta(delta_t)
                        running_ids.extend(fu_ids)
                        running_ids.extend(a_ids_t)
                        user_toks += len(fu_ids)
                        asst_toks = cand_asst_toks
                        turn_spans.append({"turn": t, "role": "user", "n_tokens": len(fu_ids)})
                        turn_spans.append(
                            {"turn": t, "role": "assistant", "n_tokens": len(a_ids_t), "uniq8": round(u8_t, 4), "finish_reason": "stop"}
                        )
                        turns_done += 1
                        state["turns_completed"] += 1
                        log(
                            f"[turn] w{worker_id} id={rid} t={t}/{max_turns - 1} +u={len(fu_ids)} +a={len(a_ids_t)} "
                            f"tot={len(running_ids)}/{target_tokens} u8={u8_t:.3f} cum_u8={cum_u8:.3f}"
                        )
                except asyncio.CancelledError:
                    cancelled_mid_traj = True
                    stopped_early_reason = "cancelled_hard_stop"

                # Commit clean prefix synchronously even if cancelled mid-later-turn!
                committed = _commit_trajectory_sync(
                    worker_id, rid, item, effort, band, p_ids_0, running_ids,
                    user_toks, asst_toks, turns_done, turn_spans, tracker, traj_t0, stopped_early_reason,
                )
                if cancelled_mid_traj:
                    raise asyncio.CancelledError()
                if committed:
                    if len(buf_lines) >= SHARD_ROWS:
                        _schedule_flush()
                    if not SMOKE_MODE and TARGET_TOTAL_TOKENS > 0 and _cum_qual_tokens() >= TARGET_TOTAL_TOKENS:
                        state["token_target_reached"] = True
                        _trigger_soft_stop(f"target_qual_tokens={TARGET_TOTAL_TOKENS} (got {_cum_qual_tokens()})")
                        return

        mon_task = asyncio.create_task(monitor_loop())
        workers = [asyncio.create_task(worker(w)) for w in range(STREAMS_PER_GPU)]
        all_workers = asyncio.gather(*workers, return_exceptions=True)
        shut_waiter = asyncio.create_task(shutdown_ev.wait())
        try:
            done_set, _ = await asyncio.wait({all_workers, shut_waiter}, return_when=asyncio.FIRST_COMPLETED)
            if shut_waiter in done_set:
                if not state["server_died"] and not state["drain_timeout_reached"]:
                    state["interrupted"] = True
                log("Shutdown triggered — cancelling in-flight requests and saving any qualifying prefixes...")
                for w in workers:
                    w.cancel()
                results_w = await all_workers
                for res in results_w:
                    if isinstance(res, Exception) and not isinstance(res, asyncio.CancelledError):
                        raise res
            else:
                shut_waiter.cancel()
                await asyncio.gather(shut_waiter, return_exceptions=True)
                for res in all_workers.result():
                    if isinstance(res, Exception) and not isinstance(res, asyncio.CancelledError):
                        raise res
        finally:
            shutdown_ev.set()
            mon_task.cancel()
            await asyncio.gather(mon_task, return_exceptions=True)
            if flush_tasks:
                await asyncio.gather(*list(flush_tasks), return_exceptions=True)
            try:
                _flush_sync()
            except Exception as exc:
                flush_errors.append(exc)
                log(f"FATAL: final shard flush failed: {exc!r}")
            if flush_errors:
                raise flush_errors[0]

    if proc.poll() is not None:
        state["server_died"] = True

    dt = max(1e-6, time.monotonic() - t_start)
    cum_qual_tok = _cum_qual_tokens()
    summary = {
        **state,
        "cumulative_qualifying_tokens": cum_qual_tok,
        "pending_requested": len(pending),
        "wall_s": round(dt, 1),
        "completed_asst_tok_s": round(state["assistant_tokens"] / dt, 1),
        "run_id": RUN_ID,
    }
    total_qual_rows = res_qual_rows + state["qualifying_rows"]
    total_done_rows = res_rows + state["completed"]
    if state["server_died"]:
        rc = 1
    elif state["interrupted"]:
        rc = 143
    elif SMOKE_MODE:
        ok_smoke = (
            total_done_rows == len(all_rows)
            and state["dropped"] == 0
            and (TARGET_TOTAL_TOKENS == 0 or cum_qual_tok >= TARGET_TOTAL_TOKENS)
        )
        rc = 0 if ok_smoke else 2
    elif TARGET_TOTAL_TOKENS > 0:
        if cum_qual_tok >= TARGET_TOTAL_TOKENS:
            rc = 0
        elif state["time_limit_reached"]:
            rc = 4  # Partial progress under time limit (never fake-succeed!)
        else:
            rc = 2
    elif state["time_limit_reached"]:
        rc = 4
    elif state["qualifying_rows"] == 0 or total_qual_rows * 2 <= len(all_rows):
        rc = 2
    else:
        rc = 0
    return rc, summary


def main() -> int:
    t_start = time.monotonic()
    gpus = query_gpus()
    log(f"Detected {len(gpus)} GPU(s): {json.dumps(gpus)}")
    if len(gpus) != 1:
        raise RuntimeError(f"Expected 1 GPU on Colab G4, detected {len(gpus)}")

    if gpus[0]["cc"].startswith("12."):
        patch_sm120_kernels()

    # Pre-validate pinned tokenizer, queue, run config, and existing shards BEFORE booting vLLM
    fast_tok = _load_pinned_chroot_tokenizer()
    all_rows = _load_verified_queue(Path(QUEUE_PATH), QUEUE_SHA256)
    queue_by_id = {str(r["id"]).strip(): r for r in all_rows}
    out_p = Path(OUT_DIR)
    (out_p / "gpu0").mkdir(parents=True, exist_ok=True)
    _verify_or_write_run_config(out_p)
    _scan_validated_done(out_p, queue_by_id, fast_tok)

    port = 8000
    lp = Path("/tmp/vllm_longctx_gpu0.log")
    fh = lp.open("w", encoding="utf-8")
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0"
    cmd = [
        "vllm",
        "serve",
        MODEL_ID,
        "--revision",
        MODEL_REV,
        "--served-model-name",
        "inkling-2-mini",
        "--reasoning-parser",
        "inkling",
        "--language-model-only",
        "--tensor-parallel-size",
        "1",
        "--disable-custom-all-reduce",
        "--enable-prefix-caching",
        "--kv-cache-dtype",
        "fp8_e4m3",
        "--max-model-len",
        str(MAX_LEN),
        "--max-num-seqs",
        str(MAX_NUM_SEQS),
        "--max-num-batched-tokens",
        str(MAX_BATCHED_TOKENS),
        "--gpu-memory-utilization",
        str(GPU_UTIL),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]

    proc: subprocess.Popen[Any] | None = None
    pgid: int | None = None

    def cleanup() -> None:
        if pgid is not None:
            try:
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        if proc is not None:
            try:
                proc.wait(timeout=15)
            except Exception:
                pass
        if pgid is not None:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        try:
            fh.close()
        except Exception:
            pass

    def _on_boot_sig(signum: int, _frame: Any) -> None:
        log(f"Received signal {signum} during startup — aborting cleanly...")
        raise SystemExit(128 + signum)

    def _child_unblock_and_setsid() -> None:
        os.setsid()
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM, signal.SIGINT})

    signal.signal(signal.SIGTERM, _on_boot_sig)
    signal.signal(signal.SIGINT, _on_boot_sig)

    try:
        # Block signals ONLY in parent across Popen+pgid registration; child unblocks via preexec_fn!
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM, signal.SIGINT})
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=fh,
                stderr=subprocess.STDOUT,
                env=env,
                preexec_fn=_child_unblock_and_setsid,
            )
            pgid = proc.pid
        finally:
            signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM, signal.SIGINT})
        log(
            f"Launched vLLM GPU0 pid={proc.pid} port={port} max_len={MAX_LEN} "
            f"max_seqs={MAX_NUM_SEQS} gpu_util={GPU_UTIL}"
        )

        ready = False
        for tick in range(240):
            if proc.poll() is not None:
                fh.flush()
                log(f"vLLM GPU0 exited early with rc={proc.returncode}!")
                dump_vllm_diag(lp, full_tail=True)
                return 1
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3) as r:
                    if r.status == 200:
                        ready = True
                        log(f"vLLM GPU0 READY in {time.monotonic() - t_start:.1f}s!")
                        break
            except Exception:
                pass
            if tick > 0 and tick % 15 == 0:
                log(f"Waiting for vLLM readiness ({tick * 3}s elapsed)...")
            time.sleep(3)

        if not ready:
            fh.flush()
            log("Timed out waiting for vLLM readiness!")
            dump_vllm_diag(lp, full_tail=True)
            return 1

        fh.flush()
        dump_vllm_diag(lp, full_tail=False)

        async def _dispatch() -> tuple[int, dict[str, Any]]:
            shutdown_ev = asyncio.Event()
            loop = asyncio.get_running_loop()
            for sig in (signal.SIGTERM, signal.SIGINT):
                loop.add_signal_handler(sig, shutdown_ev.set)
            assert proc is not None
            return await run_longctx_generate(proc, port, shutdown_ev, t_start, fast_tok)

        rc, payload = asyncio.run(_dispatch())
        summary = {
            "mode": "longctx_multiturn",
            "smoke_mode": SMOKE_MODE,
            "gpus": gpus,
            "max_model_len": MAX_LEN,
            "max_num_seqs": MAX_NUM_SEQS,
            "max_num_batched_tokens": MAX_BATCHED_TOKENS,
            "boot_plus_run_s": round(time.monotonic() - t_start, 1),
            "result": payload,
        }
        print("=== LONGCTX_SUMMARY ===", flush=True)
        print(json.dumps(summary, indent=2, allow_nan=False), flush=True)
        if rc != 0:
            fh.flush()
            dump_vllm_diag(lp, full_tail=True)
        return rc
    finally:
        cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
'''
).lstrip()


def cmd_bootstrap(args: argparse.Namespace) -> int:
    session = _validate_session(args.session)
    repo, digest = _parse_pinned_image(PINNED_VLLM_IMAGE)
    _run_colab_exec_python(
        session,
        REMOTE_BOOTSTRAP_PY,
        env_overrides={
            "OCI_REPO": repo,
            "OCI_DIGEST": digest,
            "INKLING_MODEL_ID": PINNED_MODEL_ID,
            "INKLING_MODEL_REV": PINNED_MODEL_REV,
        },
        timeout_s=2400,
    )
    return 0


def cmd_start(args: argparse.Namespace) -> int:
    session = _validate_session(args.session)
    run_name = _validate_run_name(args.run_name)

    if args.max_len < 1024 or args.max_len > 1048576:
        raise ValueError(f"--max-len out of bounds: {args.max_len}")
    if args.max_num_seqs < 1 or args.max_num_seqs > 512:
        raise ValueError(f"--max-num-seqs out of bounds: {args.max_num_seqs}")
    if args.max_batched_tokens < 256 or args.max_batched_tokens > 131072:
        raise ValueError(f"--max-batched-tokens out of bounds: {args.max_batched_tokens}")
    if not math.isfinite(args.gpu_util) or not (0.1 <= args.gpu_util <= 0.99):
        raise ValueError(f"--gpu-util out of bounds: {args.gpu_util}")
    if args.streams_per_gpu < 1 or args.streams_per_gpu > 64:
        raise ValueError(f"--streams-per-gpu must be in 1..64, got {args.streams_per_gpu}")
    if args.shard_rows < 1 or args.shard_rows > 64:
        raise ValueError(f"--shard-rows must be in 1..64, got {args.shard_rows}")
    if not math.isfinite(args.temperature) or not (0.0 <= args.temperature <= 2.0):
        raise ValueError(f"--temperature out of bounds: {args.temperature}")
    if not math.isfinite(args.top_p) or not (0.0 < args.top_p <= 1.0):
        raise ValueError(f"--top-p out of bounds: {args.top_p}")
    if args.max_rows < 0 or args.stop_after_s < 0 or args.target_total_tokens < 0:
        raise ValueError("--max-rows, --stop-after-s, and --target-total-tokens must be >= 0")

    # Enforce strict native production invariants unless explicit `--smoke` is set!
    if not args.smoke:
        if args.temperature != 1.0 or args.top_p != 1.0:
            raise ValueError("Production mode requires native --temperature 1.0 and --top-p 1.0")
        if args.default_effort not in PROD_EFFORTS:
            raise ValueError(f"Production mode requires --default-effort in {sorted(PROD_EFFORTS)}")

    launch_id = secrets.token_hex(6)
    remote_queue_in_chroot = f"/outputs/queues/{run_name}_{launch_id}.jsonl"
    remote_queue_host = f"{CHROOT_ROOT}{remote_queue_in_chroot}"
    worker_name = f"remote_worker_{run_name}_{launch_id}.py"
    script_in_chroot = f"/workspace/run_{run_name}_{launch_id}.sh"
    pid_json_path = f"/content/colab_vllm_{run_name}.pid.json"
    log_path = f"/content/colab_vllm_{run_name}.log"

    preflight_py = textwrap.dedent(
        """
        import fcntl, json, os, stat
        O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
        assert O_NOFOLLOW != 0
        rfd = os.open(os.environ["PF_READY"], os.O_RDONLY | O_NOFOLLOW)
        try:
            st = os.fstat(rfd)
            if not stat.S_ISREG(st.st_mode):
                raise RuntimeError("OCI ready marker is not a regular file")
            ready = json.loads(os.read(rfd, 1 << 20).decode("utf-8"))
        finally:
            os.close(rfd)
        if ready.get("complete") is not True or ready.get("image") != os.environ["PF_IMAGE"]:
            raise RuntimeError(f"Unverified OCI rootfs: {ready!r}")
        fd = os.open(os.environ["PF_LOCK"], os.O_CREAT | os.O_RDWR | O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(fd)
        """
    ).lstrip()
    _run_colab_exec_python(
        session,
        preflight_py,
        env_overrides={
            "PF_READY": f"{CHROOT_ROOT}/.oci_ready.json",
            "PF_IMAGE": PINNED_VLLM_IMAGE,
            "PF_LOCK": GPU0_LOCK_PATH,
        },
        timeout_s=60,
        echo_stdout=False,
    )

    fast_tok = _load_local_tokenizer(Path(args.model_dir))
    queue_snap, queue_sha, queue_rows, _ = _validate_and_snapshot_multiturn_queue(
        Path(args.local_queue),
        Path(args.queue_receipt),
        fast_tok,
        smoke_mode=bool(args.smoke),
    )
    try:
        sys.stderr.write(
            f"[longctx-start] Verified receipt-bound multi-turn queue "
            f"({queue_rows} rows, smoke={args.smoke}, sha256={queue_sha[:16]}...); uploading...\n"
        )
        _colab_upload_verified(session, queue_snap, remote_queue_host, queue_sha)
    finally:
        queue_snap.unlink(missing_ok=True)

    worker_bytes = REMOTE_LONGCTX_WORKER_SCRIPT.encode("utf-8")
    worker_sha = hashlib.sha256(worker_bytes).hexdigest()
    with tempfile.NamedTemporaryFile(mode="wb", prefix="remote_longctx_worker_", suffix=".py", delete=False) as tf:
        tf.write(worker_bytes)
        tmp_worker = Path(tf.name)
    try:
        os.chmod(tmp_worker, 0o600)
        _colab_upload_verified(session, tmp_worker, f"{CHROOT_ROOT}/workspace/{worker_name}", worker_sha)
    finally:
        tmp_worker.unlink(missing_ok=True)

    env_map = {
        "INKLING_MODEL_ID": PINNED_MODEL_ID,
        "INKLING_MODEL_REV": PINNED_MODEL_REV,
        "INKLING_MAX_LEN": str(args.max_len),
        "INKLING_MAX_NUM_SEQS": str(args.max_num_seqs),
        "INKLING_MAX_BATCHED_TOKENS": str(args.max_batched_tokens),
        "INKLING_GPU_UTIL": str(args.gpu_util),
        "INKLING_QUEUE_PATH": remote_queue_in_chroot,
        "INKLING_QUEUE_SHA256": queue_sha,
        "INKLING_OUT_DIR": f"/outputs/runs/{run_name}",
        "INKLING_STREAMS_PER_GPU": str(args.streams_per_gpu),
        "INKLING_SHARD_ROWS": str(args.shard_rows),
        "INKLING_DEFAULT_EFFORT": args.default_effort,
        "INKLING_TEMPERATURE": str(args.temperature),
        "INKLING_TOP_P": str(args.top_p),
        "INKLING_SEED": str(args.seed),
        "INKLING_MAX_ROWS": str(args.max_rows),
        "INKLING_STOP_AFTER_S": str(args.stop_after_s),
        "INKLING_TARGET_TOTAL_TOKENS": str(args.target_total_tokens),
        "INKLING_SMOKE_MODE": "1" if args.smoke else "0",
    }
    wrapper_lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "source /workspace/img_env.sh",
        'export LD_LIBRARY_PATH="/host_nv:${LD_LIBRARY_PATH:-}"',
        "export PYTHONUNBUFFERED=1",
    ]
    for k, v in env_map.items():
        wrapper_lines.append(f"export {k}={shlex.quote(v)}")
    wrapper_lines.append(f"exec python3 -u /workspace/{worker_name}")
    wrapper_bytes = ("\n".join(wrapper_lines) + "\n").encode("utf-8")
    wrapper_sha = hashlib.sha256(wrapper_bytes).hexdigest()

    with tempfile.NamedTemporaryFile(mode="wb", prefix="run_longctx_wrap_", suffix=".sh", delete=False) as tf:
        tf.write(wrapper_bytes)
        tmp_wrapper = Path(tf.name)
    try:
        os.chmod(tmp_wrapper, 0o600)
        _colab_upload_verified(session, tmp_wrapper, f"{CHROOT_ROOT}{script_in_chroot}", wrapper_sha)
    finally:
        tmp_wrapper.unlink(missing_ok=True)

    prep_and_spawn_py = textwrap.dedent(
        """
        import os, shutil, subprocess
        root = os.environ["SPAWN_ROOT"]
        run_name = os.environ["SPAWN_RUN_NAME"]
        script_rel = os.environ["SPAWN_SCRIPT"]
        for src, dst in (
            ("/dev", f"{root}/dev"),
            ("/dev/pts", f"{root}/dev/pts"),
            ("/dev/shm", f"{root}/dev/shm"),
            ("/proc", f"{root}/proc"),
            ("/sys", f"{root}/sys"),
            ("/tmp", f"{root}/tmp"),
            ("/usr/lib64-nvidia", f"{root}/host_nv"),
        ):
            os.makedirs(dst, exist_ok=True)
            if subprocess.run(["mountpoint", "-q", dst]).returncode != 0:
                subprocess.run(["mount", "--bind", src, dst], check=True)
        os.makedirs(f"{root}/outputs/runs/{run_name}", exist_ok=True)
        os.makedirs(f"{root}/usr/local/bin", exist_ok=True)
        dst_smi = f"{root}/usr/local/bin/nvidia-smi"
        if not (os.path.isfile(dst_smi) and os.access(dst_smi, os.X_OK)):
            host_smi = shutil.which("nvidia-smi")
            if not host_smi:
                raise RuntimeError("nvidia-smi not found on host")
            tmp_smi = f"{root}/usr/local/bin/.nvidia-smi.tmp.{os.getpid()}"
            shutil.copy2(host_smi, tmp_smi)
            os.chmod(tmp_smi, 0o755)
            os.replace(tmp_smi, dst_smi)
        os.chmod(f"{root}{script_rel}", 0o700)
        """
    ).lstrip() + "\n" + REMOTE_SPAWN_PY

    _run_colab_exec_python(
        session,
        prep_and_spawn_py,
        env_overrides={
            "SPAWN_ROOT": CHROOT_ROOT,
            "SPAWN_SCRIPT": script_in_chroot,
            "SPAWN_WORKER_NAME": worker_name,
            "SPAWN_RUN_NAME": run_name,
            "SPAWN_LAUNCH_ID": launch_id,
            "SPAWN_LOG_PATH": log_path,
            "SPAWN_PID_JSON_PATH": pid_json_path,
            "SPAWN_LOCK_PATH": GPU0_LOCK_PATH,
            "SPAWN_EXPECTED_IMAGE": PINNED_VLLM_IMAGE,
            "SPAWN_QUEUE_SHA": queue_sha,
            "SPAWN_SESSION": session,
        },
        timeout_s=120,
    )
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    session = _validate_session(args.session)
    run_name = _validate_run_name(args.run_name)
    _run_colab_exec_python(
        session,
        REMOTE_STATUS_PY,
        env_overrides={
            "STATUS_PID_JSON_PATH": f"/content/colab_vllm_{run_name}.pid.json",
            "STATUS_LOCK_PATH": GPU0_LOCK_PATH,
            "STATUS_SHARD_DIR": f"{CHROOT_ROOT}/outputs/runs/{run_name}/gpu0",
            "STATUS_LOG_PATH": f"/content/colab_vllm_{run_name}.log",
        },
        timeout_s=60,
    )
    return 0


def cmd_sync_shards(args: argparse.Namespace) -> int:
    session = _validate_session(args.session)
    run_name = _validate_run_name(args.run_name)
    if not args.local_queue or not args.queue_receipt:
        raise ValueError("--local-queue and --queue-receipt are required for sync-shards to verify queue qualification")
    local_dir = _assert_no_symlinks(Path(args.local_out_dir))
    fast_tok = _load_local_tokenizer(Path(args.model_dir))

    snap, expected_queue_sha, _, queue_by_id = _validate_and_snapshot_multiturn_queue(
        Path(args.local_queue),
        Path(args.queue_receipt),
        fast_tok,
        smoke_mode=bool(args.smoke),
    )
    snap.unlink(missing_ok=True)

    shard_dir = f"{CHROOT_ROOT}/outputs/runs/{run_name}/gpu0"
    list_py = textwrap.dedent(
        r"""
        import hashlib, json, os, stat
        shard_dir = os.environ["SYNC_SHARD_DIR"]
        O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
        entries = []
        if os.path.isdir(shard_dir):
            dfd = os.open(shard_dir, os.O_RDONLY | os.O_DIRECTORY | O_NOFOLLOW)
            try:
                for name in sorted(os.listdir(dfd)):
                    if name.startswith(".") or not name.endswith(".jsonl"):
                        continue
                    try:
                        rfd = os.open(name, os.O_RDONLY | O_NOFOLLOW, dir_fd=dfd)
                    except OSError:
                        continue
                    try:
                        st = os.fstat(rfd)
                        if not stat.S_ISREG(st.st_mode):
                            continue
                        h = hashlib.sha256()
                        sz = 0
                        while True:
                            chunk = os.read(rfd, 1 << 20)
                            if not chunk:
                                break
                            h.update(chunk)
                            sz += len(chunk)
                        if sz != st.st_size:
                            raise RuntimeError(f"Concurrent modification on {name}")
                        entries.append({"name": name, "sha256": h.hexdigest(), "bytes": sz})
                    finally:
                        os.close(rfd)
            finally:
                os.close(dfd)
        print(os.environ["COLAB_JSON_BEGIN_MARKER"])
        print(json.dumps(entries, allow_nan=False))
        print(os.environ["COLAB_JSON_END_MARKER"])
        """
    ).lstrip()

    _, raw_entries = _run_colab_exec_python(
        session,
        list_py,
        env_overrides={"SYNC_SHARD_DIR": shard_dir},
        timeout_s=180,
        echo_stdout=False,
        expect_json=True,
    )
    if not isinstance(raw_entries, list):
        raise RuntimeError(f"Expected list of remote shards, got {type(raw_entries).__name__}")

    remote_entries: list[tuple[str, str]] = []
    for item in raw_entries:
        if not isinstance(item, dict):
            raise RuntimeError(f"Malformed remote shard entry: {item!r}")
        fname = str(item.get("name") or "")
        digest = str(item.get("sha256") or "")
        if not SAFE_SHARD_RE.match(fname) or not HEX64_RE.match(digest):
            raise RuntimeError(f"Invalid remote shard name/sha: {item!r}")
        remote_entries.append((fname, digest))
    remote_entries.sort()

    # Keep local destination directory FD pinned across the ENTIRE validation & publication!
    local_dfd = _open_dir_nofollow_walk(local_dir, create_missing=True)
    stage_name = f".stage_sync_{os.getpid()}_{secrets.token_hex(6)}"
    stage_dfd = -1
    seen_ids_global: set[str] = set()
    downloaded = 0
    skipped = 0
    total_rows = 0
    qual_rows = 0
    total_tokens = 0
    qual_tokens = 0
    asst_tokens = 0

    remote_sha_by_name = {fname: digest for fname, digest in remote_entries}
    already_synced_local: set[str] = set()
    local_only_shards = 0

    try:
        os.mkdir(stage_name, 0o700, dir_fd=local_dfd)
        stage_dfd = os.open(stage_name, os.O_RDONLY | os.O_DIRECTORY | _O_NOFOLLOW, dir_fd=local_dfd)
        stage_path = local_dir / stage_name

        # Pass 1: Pre-index and validate ALL pre-existing local `.jsonl` shards FIRST
        # (both local-only AND remote-matching!) so NO new remote shard can ever be
        # published with an ID that duplicates an already-local shard!
        for local_name in sorted(os.listdir(local_dfd)):
            if local_name.startswith(".") or not local_name.endswith(".jsonl"):
                continue
            raw_local, local_sha = _read_regular_file_bytes_dirfd(local_dfd, local_name)
            exp_remote_sha = remote_sha_by_name.get(local_name)
            if exp_remote_sha is not None and local_sha != exp_remote_sha:
                raise RuntimeError(
                    f"Local shard {local_name} digest mismatch vs remote: local={local_sha} remote={exp_remote_sha}"
                )
            r, qr, tt, qt, at = _validate_multiturn_trace_bytes(
                raw_local,
                local_name,
                fast_tok,
                seen_ids_global=seen_ids_global,
                expected_queue_sha=expected_queue_sha,
                queue_by_id=queue_by_id,
                smoke_mode=bool(args.smoke),
            )
            already_synced_local.add(local_name)
            if exp_remote_sha is None:
                local_only_shards += 1
            else:
                skipped += 1
            total_rows += r
            qual_rows += qr
            total_tokens += tt
            qual_tokens += qt
            asst_tokens += at

        # Pass 2: Download, verify, validate (against FULL `seen_ids_global`), and publish ONLY
        # truly new remote shards via kernel-atomic `/proc/self/fd/{wfd}` link!
        for fname, remote_sha in remote_entries:
            if fname in already_synced_local:
                continue

            tmp_local = stage_path / fname
            remote_full = f"{shard_dir}/{fname}"
            subprocess.run(
                ["colab", "download", "-s", session, remote_full, str(tmp_local)],
                check=True,
                timeout=600,
            )
            raw_bytes, got_sha = _read_regular_file_bytes_dirfd(stage_dfd, fname)
            if got_sha != remote_sha:
                raise RuntimeError(
                    f"Downloaded shard {fname} SHA mismatch: got={got_sha} expected={remote_sha}"
                )
            r, qr, tt, qt, at = _validate_multiturn_trace_bytes(
                raw_bytes,
                fname,
                fast_tok,
                seen_ids_global=seen_ids_global,
                expected_queue_sha=expected_queue_sha,
                queue_by_id=queue_by_id,
                smoke_mode=bool(args.smoke),
            )

            pub_tmp = f".pub.{fname}.{secrets.token_hex(6)}"
            wfd = os.open(pub_tmp, os.O_RDWR | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW, 0o600, dir_fd=local_dfd)
            linked = False
            try:
                view = memoryview(raw_bytes)
                written = 0
                while written < len(raw_bytes):
                    n = os.write(wfd, view[written:])
                    if n <= 0:
                        raise OSError(f"Short write publishing {fname}")
                    written += n
                os.fsync(wfd)
                os.lseek(wfd, 0, os.SEEK_SET)
                rb1 = hashlib.sha256()
                while True:
                    c = os.read(wfd, 1 << 20)
                    if not c:
                        break
                    rb1.update(c)
                if rb1.hexdigest() != remote_sha:
                    raise RuntimeError(f"Pre-link local readback SHA mismatch on {fname}")
                os.link(f"/proc/self/fd/{wfd}", fname, dst_dir_fd=local_dfd, follow_symlinks=True)
                linked = True
                os.lseek(wfd, 0, os.SEEK_SET)
                rb2 = hashlib.sha256()
                while True:
                    c = os.read(wfd, 1 << 20)
                    if not c:
                        break
                    rb2.update(c)
                if rb2.hexdigest() != remote_sha:
                    raise RuntimeError(f"Post-link same-inode modification on local {fname}!")
                os.fsync(local_dfd)
            except BaseException:
                if linked:
                    try:
                        os.unlink(fname, dir_fd=local_dfd)
                    except FileNotFoundError:
                        pass
                    os.fsync(local_dfd)
                raise
            finally:
                os.close(wfd)
                try:
                    os.unlink(pub_tmp, dir_fd=local_dfd)
                except OSError:
                    pass
            try:
                os.fsync(local_dfd)
                os.unlink(fname, dir_fd=stage_dfd)
            except OSError:
                pass
            downloaded += 1
            total_rows += r
            qual_rows += qr
            total_tokens += tt
            qual_tokens += qt
            asst_tokens += at
    finally:
        if stage_dfd >= 0:
            try:
                for leftover in os.listdir(stage_dfd):
                    os.unlink(leftover, dir_fd=stage_dfd)
            except OSError:
                pass
            os.close(stage_dfd)
        try:
            os.rmdir(stage_name, dir_fd=local_dfd)
        except OSError:
            pass
        os.close(local_dfd)

    sys.stdout.write(
        json.dumps(
            {
                "action": "sync-shards",
                "session": session,
                "run_name": run_name,
                "remote_shards": len(remote_entries),
                "local_only_shards": local_only_shards,
                "downloaded_new": downloaded,
                "already_synced": skipped,
                "total_rows_verified": total_rows,
                "qualifying_rows_verified": qual_rows,
                "total_tokens_verified": total_tokens,
                "qualifying_tokens_verified": qual_tokens,
                "assistant_tokens_verified": asst_tokens,
                "assistant_fraction": round(asst_tokens / max(1, total_tokens), 4),
                "local_out_dir": str(local_dir),
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return 0


def cmd_stop(args: argparse.Namespace) -> int:
    session = _validate_session(args.session)
    run_name = _validate_run_name(args.run_name)
    _run_colab_exec_python(
        session,
        REMOTE_STOP_PY,
        env_overrides={
            "STOP_PID_JSON_PATH": f"/content/colab_vllm_{run_name}.pid.json",
            "STOP_RUN_NAME": run_name,
            "STOP_ROOT": CHROOT_ROOT,
        },
        timeout_s=120,
    )
    if args.local_out_dir:
        return cmd_sync_shards(args)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--action",
        required=True,
        choices=["bootstrap", "start", "status", "sync-shards", "stop"],
    )
    p.add_argument("--session", required=True, help="Colab G4 session name (never synhalo-g4)")
    p.add_argument("--run-name", default="longctx_256k")
    p.add_argument("--local-queue", default="")
    p.add_argument("--queue-receipt", default="", help="Path to LONGCTX_QUEUE_RECEIPT.json (required for start)")
    p.add_argument("--local-out-dir", default="")
    p.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    p.add_argument("--smoke", action="store_true", help="Explicitly authorize smoke queue/mode (never inferred)")
    p.add_argument("--max-len", type=int, default=1048576)
    p.add_argument("--max-num-seqs", type=int, default=64)
    p.add_argument("--max-batched-tokens", type=int, default=16384)
    p.add_argument("--gpu-util", type=float, default=0.94)
    p.add_argument("--streams-per-gpu", type=int, default=12)
    p.add_argument("--shard-rows", type=int, default=1)
    p.add_argument("--default-effort", choices=sorted(ALLOWED_EFFORTS), default="xhigh")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=20261204)
    p.add_argument("--max-rows", type=int, default=0)
    p.add_argument("--stop-after-s", type=int, default=0)
    p.add_argument("--target-total-tokens", type=int, default=0)
    return p


def main() -> int:
    args = build_parser().parse_args()
    if args.action == "bootstrap":
        return cmd_bootstrap(args)
    if args.action == "start":
        if not args.local_queue or not args.queue_receipt:
            raise ValueError("--local-queue and --queue-receipt are both required for --action start")
        return cmd_start(args)
    if args.action == "status":
        return cmd_status(args)
    if args.action == "sync-shards":
        if not args.local_out_dir:
            raise ValueError("--local-out-dir is required for --action sync-shards")
        return cmd_sync_shards(args)
    if args.action == "stop":
        return cmd_stop(args)
    raise ValueError(f"Unknown action {args.action!r}")


if __name__ == "__main__":
    raise SystemExit(main())

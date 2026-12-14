#!/usr/bin/env bash
# SPDX-License-Identifier: FSL-1.1-ALv2
# Pinned 100%-Public T3-Teacher TQ-KV QAH Runner (`PP=1`, `PP=2`, `DP x PP=2`) for Run 4 (`fit-public_long1_v3-sculptT3-v945-bw-b5c`).
#
# Always executes the co-located `halo-private/posttrain/trellis/heal/standalone_train.py` (never `$PWD` or `inkling-runtime`),
# enforces the pinned T3 teacher sculptor basis (`Loop50_Coda100_wo_ud`, SHA-256 `441bf265...`) on EVERY train & eval stage,
# verifies `teacher_sculptor` contract equality before reusing any existing phase output, and checks Step-0 / reload gates.
#
# Modes:
#   --mode verify-step0  161/161 Box-12 byte-identity + Step-0 BF16 & TQ-KV parity on raw & replies held-out packs
#   --mode smoke         verify-step0 + 5-step Phase 1 smoke + fresh reload evaluate check (for 1x Colab G4)
#   --mode production    Full Phase 1 -> Phase 2 (1M + 64K replay) -> Phase 3 (frozen-code EMA) -> Final Reload Gate
set -euo pipefail
shopt -s nullglob
umask 077

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRELLIS_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
if [ ! -f "$TRELLIS_ROOT/heal/standalone_train.py" ]; then
  echo "FATAL: missing co-located trainer $TRELLIS_ROOT/heal/standalone_train.py" >&2
  exit 1
fi

MODE="verify-step0"
while [ $# -gt 0 ]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
case "$MODE" in
  verify-step0|smoke|production) ;;
  *) echo "FATAL: unsupported --mode '$MODE' (expected verify-step0|smoke|production)" >&2; exit 2 ;;
esac

: "${HEAL_SHIPPED_DIRECTORY:?set HEAL_SHIPPED_DIRECTORY (intact Inkling-2-Mini base dir)}"
: "${HEAL_PUBLIC_FIT_DIR:?set HEAL_PUBLIC_FIT_DIR (verified Run 4 fit-public_long1_v3-sculptT3-v945-bw-b5c dir)}"
: "${HEAL_TEACHER_SCULPTOR_BASIS:?set HEAL_TEACHER_SCULPTOR_BASIS (pinned teacher_sculptor_basis_L6_L23.pt)}"
: "${HEAL_PUBLIC_EVAL_PACK:?set HEAL_PUBLIC_EVAL_PACK (public_held1_replies_64k.pack)}"
: "${HEAL_PUBLIC_RAW_EVAL_PACK:?set HEAL_PUBLIC_RAW_EVAL_PACK (public_held1_raw_64k.pack)}"

WORK_ROOT="${HEAL_WORK_ROOT:-/workspace/heal_t3_qah}"
RUN_ID="${HEAL_RUN_ID:-t3-qah-$(date -u +%Y%m%d-%H%M%SZ)}"
OUT_DIR="${HEAL_OUTPUT_DIRECTORY:-$WORK_ROOT/runs/$RUN_ID}"
FIT_DIR="$HEAL_PUBLIC_FIT_DIR"
FIT_TAG="public-v945-bw-kkt"
DRIVE_DEST="${HEAL_DRIVE_DEST:-}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
TORCHRUN_BIN="${TORCHRUN_BIN:-torchrun}"
GPUS="${HEAL_NUM_GPUS:-$(nvidia-smi -L 2>/dev/null | wc -l)}"
PP_SIZE="${HEAL_PP_SIZE:-$([ "$GPUS" -ge 2 ] && echo 2 || echo 1)}"
if [ "$PP_SIZE" -ne 1 ] && [ "$PP_SIZE" -ne 2 ]; then
  echo "FATAL: HEAL_PP_SIZE must be 1 or 2, got $PP_SIZE" >&2
  exit 1
fi
if [ "$GPUS" -lt "$PP_SIZE" ] || [ $((GPUS % PP_SIZE)) -ne 0 ]; then
  echo "FATAL: GPUS=$GPUS must be >= PP_SIZE=$PP_SIZE and divisible by PP_SIZE" >&2
  exit 1
fi
DP_SIZE=$((GPUS / PP_SIZE))

KV_QUANT_MODE="${HEAL_KV_QUANT_MODE:-glob8_k4_v3_pk8}"
KV_QUANT_PROB="${HEAL_KV_QUANT_PROB:-0.85}"
KV_QUANT_SIGN_SEED="${HEAL_KV_QUANT_SIGN_SEED:-20261201}"
OFFLOAD_PRECISION="${HEAL_OFFLOAD_PRECISION:-int16}"
OFFLOAD_GPU_GA="${HEAL_OFFLOAD_GPU_GRAD_ACCUM:-1}"
PP_SCHEDULE="${HEAL_PP_SCHEDULE:-auto}"
AC_MODE="${HEAL_AC_MODE:-auto}"
BF16_WEIGHT_CACHE="${HEAL_BF16_WEIGHT_CACHE:-auto}"
FP8_STUDENT_MOE="${HEAL_FP8_STUDENT_MOE:-0}"
FP8_WEIGHT_CACHE="${HEAL_FP8_WEIGHT_CACHE:-auto}"
DEFER_TRELLIS_BWD="${HEAL_DEFER_TRELLIS_BWD:-auto}"
CACHE_INDICES="${HEAL_CACHE_INDICES:-0}"
DISTILL_CHUNK="${HEAL_DISTILL_CHUNK:-4096}"
Q_CHUNK="${HEAL_Q_CHUNK:-4096}"
ALLOW_MISSING_OFFLOAD_RESUME="${HEAL_ALLOW_MISSING_OFFLOAD_RESUME:-0}"

# Verify Run 4 SHA256SUMS + pinned T3 basis SHA-256 upfront (fail-closed).
PINNED_BASIS_SHA="441bf265d85ada855fcefd1f83e443535da802436ddf7e98783d4d3aead0b275"
if [ -L "$HEAL_TEACHER_SCULPTOR_BASIS" ] || [ ! -f "$HEAL_TEACHER_SCULPTOR_BASIS" ]; then
  echo "FATAL: HEAL_TEACHER_SCULPTOR_BASIS must be a regular non-symlink file: $HEAL_TEACHER_SCULPTOR_BASIS" >&2
  exit 1
fi
ACTUAL_BASIS_SHA="$(sha256sum "$HEAL_TEACHER_SCULPTOR_BASIS" | awk '{print $1}')"
if [ "$ACTUAL_BASIS_SHA" != "$PINNED_BASIS_SHA" ]; then
  echo "FATAL: T3 basis SHA-256 mismatch: got $ACTUAL_BASIS_SHA != expected $PINNED_BASIS_SHA" >&2
  exit 1
fi
if [ ! -f "$FIT_DIR/SHA256SUMS" ]; then
  echo "FATAL: missing $FIT_DIR/SHA256SUMS" >&2
  exit 1
fi
(cd "$FIT_DIR" && sha256sum -c SHA256SUMS --quiet)

mkdir -p "$OUT_DIR/logs"

echo "=== [Public T3 QAH] mode=$MODE run_id=$RUN_ID GPUS=$GPUS (DP=$DP_SIZE x PP=$PP_SIZE) trellis=$TRELLIS_ROOT ==="
echo "=== [Public T3 QAH] fit=$FIT_DIR tag=$FIT_TAG kv=$KV_QUANT_MODE (p=$KV_QUANT_PROB) basis=$ACTUAL_BASIS_SHA ==="

# Verify an existing stage metrics JSON matches BOTH the exact T3 teacher contract AND its predecessor fit SHA256SUMS.
verify_stage_contract_and_predecessor() {
  local json_path="$1"
  local stage_label="$2"
  local expected_input_fit_dir="$3"
  PYTHONSAFEPATH=1 PYTHONPATH="$TRELLIS_ROOT" "$PYTHON_BIN" -P - \
    "$TRELLIS_ROOT" "$json_path" "$stage_label" "$HEAL_TEACHER_SCULPTOR_BASIS" "$expected_input_fit_dir" <<'PYEOF'
import hashlib, json, sys
from pathlib import Path
import heal.standalone_train as st

trellis_root = Path(sys.argv[1]).resolve()
expected_trainer = (trellis_root / "heal" / "standalone_train.py").resolve()
actual_trainer = Path(st.__file__).resolve()
if actual_trainer != expected_trainer:
    raise SystemExit(f"FATAL: resolved trainer {actual_trainer} != pinned {expected_trainer}")

json_path = Path(sys.argv[2])
stage_label = sys.argv[3]
basis_path = Path(sys.argv[4])
pred_fit_dir = Path(sys.argv[5])

want = st.build_teacher_sculptor_contract(basis_path)
data = json.loads(json_path.read_text())
got = data.get("teacher_sculptor")
if not isinstance(got, dict):
    raise SystemExit(
        f"FATAL: refusing to skip/accept {stage_label}: {json_path} missing teacher_sculptor metadata (stale T0 output?)"
    )
got_contract = {k: got.get(k) for k in want.keys()}
if got_contract != want:
    raise SystemExit(
        f"FATAL: refusing to skip/accept {stage_label}: teacher_sculptor mismatch in {json_path}: "
        f"got={got_contract!r} != want={want!r}"
    )

pred_sums_path = pred_fit_dir / "SHA256SUMS"
if not pred_sums_path.is_file():
    raise SystemExit(f"FATAL: missing predecessor SHA256SUMS for {stage_label}: {pred_sums_path}")
want_pred_sums = hashlib.sha256(pred_sums_path.read_bytes()).hexdigest()
got_pred_sums = data.get("fit_dir_sha256sums")
if got_pred_sums != want_pred_sums:
    raise SystemExit(
        f"FATAL: refusing to skip/accept {stage_label}: predecessor fit_dir_sha256sums mismatch in {json_path}: "
        f"got={got_pred_sums!r} != live predecessor {pred_fit_dir} ({want_pred_sums!r})"
    )
print(f"[Contract+Chain OK] {stage_label} verified against T3 contract & predecessor {pred_fit_dir.name} ({want_pred_sums[:12]}...)")
PYEOF
}

# Validate cached Step-0 eval metrics against exact T3 contract, split digest, full window/token coverage, and KL gate.
verify_step0_eval_cache() {
  local json_path="$1"
  local stage_label="$2"
  local pack_dir="$3"
  local expected_windows="$4"
  local expected_tokens="$5"
  local expected_kl="$6"
  local max_delta="$7"
  local require_export_dir="$8"
  PYTHONSAFEPATH=1 PYTHONPATH="$TRELLIS_ROOT" "$PYTHON_BIN" -P - \
    "$TRELLIS_ROOT" "$json_path" "$stage_label" "$HEAL_TEACHER_SCULPTOR_BASIS" \
    "$pack_dir" "$expected_windows" "$expected_tokens" "$expected_kl" "$max_delta" \
    "$KV_QUANT_MODE" "$KV_QUANT_SIGN_SEED" "$FIT_DIR" "$FIT_TAG" "$require_export_dir" <<'PYEOF'
import hashlib, json, math, subprocess, sys
from pathlib import Path
import heal.standalone_train as st

trellis_root = Path(sys.argv[1]).resolve()
expected_trainer = (trellis_root / "heal" / "standalone_train.py").resolve()
actual_trainer = Path(st.__file__).resolve()
if actual_trainer != expected_trainer:
    raise SystemExit(f"FATAL: resolved trainer {actual_trainer} != pinned {expected_trainer}")

json_path = Path(sys.argv[2])
stage_label = sys.argv[3]
basis_path = Path(sys.argv[4])
pack_dir = Path(sys.argv[5])
exp_win = int(sys.argv[6])
exp_tok = int(sys.argv[7])
exp_kl_s = sys.argv[8].strip()
max_delta_s = sys.argv[9].strip()
kv_mode_raw = sys.argv[10].strip()
kv_mode = kv_mode_raw.lower()
kv_seed = int(sys.argv[11])
fit_dir = Path(sys.argv[12])
fit_tag = sys.argv[13]
req_export_dir = sys.argv[14].strip()

data = json.loads(json_path.read_text())
want_ts = st.build_teacher_sculptor_contract(basis_path)
got_ts_raw = data.get("teacher_sculptor")
if not isinstance(got_ts_raw, dict) or {k: got_ts_raw.get(k) for k in want_ts} != want_ts:
    raise SystemExit(f"FATAL: {stage_label} teacher_sculptor contract mismatch in {json_path}")

want_fit_sums = hashlib.sha256((fit_dir / "SHA256SUMS").read_bytes()).hexdigest()
if data.get("fit_dir_sha256sums") != want_fit_sums:
    raise SystemExit(
        f"FATAL: {stage_label} fit_dir SHA256SUMS mismatch: cached={data.get('fit_dir_sha256sums')} != live={want_fit_sums}"
    )

kv_cfg = st._resolve_kv_quant_cfg(kv_mode_raw, kv_seed)
want_kv = {
    "mode": kv_mode_raw,
    "sign_seed": kv_seed,
    "tag": (kv_cfg.tag() if kv_cfg is not None else "none"),
}
if data.get("kv_quant") != want_kv:
    raise SystemExit(
        f"FATAL: {stage_label} kv_quant config mismatch: cached={data.get('kv_quant')!r} != live={want_kv!r}"
    )

manifest = json.loads((pack_dir / "manifest.json").read_text())
if int(manifest["packs"]) != exp_win:
    raise SystemExit(f"FATAL: {pack_dir} manifest packs={manifest['packs']} != expected {exp_win}")
want_src_sha = st.compute_pack_source_sha256(str(pack_dir))

ev = data.get("held-v1")
if not isinstance(ev, dict):
    raise SystemExit(f"FATAL: {stage_label} missing 'held-v1' in {json_path}")
if ev.get("source_sha256") != want_src_sha:
    raise SystemExit(
        f"FATAL: {stage_label} split digest mismatch: cached={ev.get('source_sha256')} != live={want_src_sha}"
    )
if int(ev.get("windows", -1)) != exp_win or int(ev.get("tokens", -1)) != exp_tok or int(ev.get("seq_len", -1)) != 65536:
    raise SystemExit(
        f"FATAL: {stage_label} coverage mismatch: windows={ev.get('windows')}/{exp_win}, "
        f"tokens={ev.get('tokens')}/{exp_tok}, seq_len={ev.get('seq_len')}/65536"
    )
kl = float(ev["kl"])
if not math.isfinite(kl):
    raise SystemExit(f"FATAL: {stage_label} non-finite KL={kl}")
if exp_kl_s:
    exp_kl = float(exp_kl_s)
    max_delta = float(max_delta_s)
    if abs(kl - exp_kl) > max_delta:
        raise SystemExit(
            f"FATAL: {stage_label} cached KL={kl:.6f} outside tolerance {exp_kl:.6f} +/- {max_delta:.6f}"
        )

if kv_mode not in ("", "none", "off", "bf16"):
    ev_tq = data.get("held-v1-tqkv")
    if not isinstance(ev_tq, dict):
        raise SystemExit(f"FATAL: {stage_label} missing 'held-v1-tqkv' for kv_mode={kv_mode}")
    if (
        ev_tq.get("source_sha256") != want_src_sha
        or int(ev_tq.get("windows", -1)) != exp_win
        or int(ev_tq.get("tokens", -1)) != exp_tok
        or int(ev_tq.get("seq_len", -1)) != 65536
        or not math.isfinite(float(ev_tq.get("kl", float("nan"))))
    ):
        raise SystemExit(f"FATAL: {stage_label} held-v1-tqkv split/coverage/KL mismatch in {json_path}")

if req_export_dir:
    exp_p = Path(req_export_dir)
    if not (exp_p / "SHA256SUMS").is_file():
        raise SystemExit(f"FATAL: {stage_label} missing step-0 export SHA256SUMS in {exp_p}")
    subprocess.run(["sha256sum", "-c", "SHA256SUMS", "--quiet"], cwd=exp_p, check=True)
    n_ok = st._verify_step0_byte_identity(fit_dir, exp_p, fit_tag)
    print(f"[Step-0 Export OK] {n_ok}/{n_ok} expert files verified byte-identical to live fit_dir")

print(f"[Step-0 Cache OK] {stage_label}: windows={exp_win}, tokens={exp_tok}, kl={kl:.6f}, source_sha256={want_src_sha[:16]}...")
PYEOF
}

run_dist_gpus() {
  local ngpus="$1"
  local log_file="$2"
  shift 2
  local omp_threads="${HEAL_OMP_NUM_THREADS:-$(( $(nproc 2>/dev/null || echo 16) / ngpus ))}"
  [ "$omp_threads" -lt 1 ] && omp_threads=1
  local adamw_threads="${HEAL_CPU_ADAMW_THREADS:-$omp_threads}"
  [ "$adamw_threads" -lt 1 ] && adamw_threads=1
  if [ "$ngpus" -eq 1 ]; then
    OMP_NUM_THREADS="$omp_threads" \
    HEAL_CPU_ADAMW_THREADS="$adamw_threads" \
    PYTHONSAFEPATH=1 \
    PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" \
    PYTHONPATH="$TRELLIS_ROOT" "$PYTHON_BIN" -P \
      -m heal.standalone_train \
      --fit-tag "$FIT_TAG" \
      --teacher-sculptor-basis "$HEAL_TEACHER_SCULPTOR_BASIS" \
      "$@" 2>&1 | tee -a "$log_file"
  else
    OMP_NUM_THREADS="$omp_threads" \
    HEAL_CPU_ADAMW_THREADS="$adamw_threads" \
    PYTHONSAFEPATH=1 \
    TORCH_NCCL_ASYNC_ERROR_HANDLING=1 \
    PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" \
    PYTHONPATH="$TRELLIS_ROOT" "$TORCHRUN_BIN" --standalone --nproc-per-node "$ngpus" \
      -m heal.standalone_train \
      --fit-tag "$FIT_TAG" \
      --teacher-sculptor-basis "$HEAL_TEACHER_SCULPTOR_BASIS" \
      "$@" 2>&1 | tee -a "$log_file"
  fi
}

run_dist() {
  local log_file="$1"
  shift
  run_dist_gpus "$GPUS" "$log_file" "$@"
}

GPU_GA_FLAG="--offload-gpu-grad-accum"
[ "$OFFLOAD_GPU_GA" = "0" ] && GPU_GA_FLAG="--no-offload-gpu-grad-accum"

EXTRA_TRAIN_FLAGS=(
  --pp-schedule "$PP_SCHEDULE"
  --ac-mode "$AC_MODE"
  --bf16-weight-cache "$BF16_WEIGHT_CACHE"
  --fp8-weight-cache "$FP8_WEIGHT_CACHE"
  --distill-chunk "$DISTILL_CHUNK"
  --q-chunk "$Q_CHUNK"
  --kv-quant-mode "$KV_QUANT_MODE"
  --kv-quant-prob "$KV_QUANT_PROB"
  --kv-quant-sign-seed "$KV_QUANT_SIGN_SEED"
)
if [ "$FP8_STUDENT_MOE" = "1" ]; then
  EXTRA_TRAIN_FLAGS+=(--fp8-student-moe)
fi
if [ "$CACHE_INDICES" = "1" ]; then
  EXTRA_TRAIN_FLAGS+=(--cache-indices)
fi
if [ "$ALLOW_MISSING_OFFLOAD_RESUME" = "1" ]; then
  EXTRA_TRAIN_FLAGS+=(--allow-missing-offload-resume)
fi
if [ "$DEFER_TRELLIS_BWD" = "1" ]; then
  EXTRA_TRAIN_FLAGS+=(--defer-trellis-bwd)
elif [ "$DEFER_TRELLIS_BWD" = "0" ]; then
  EXTRA_TRAIN_FLAGS+=(--no-defer-trellis-bwd)
fi

INITIAL_DENSE_FILE="$FIT_DIR/dense.fit-attn-b5c-out-b5c.safetensors"
if [ -L "$INITIAL_DENSE_FILE" ] || [ ! -f "$INITIAL_DENSE_FILE" ]; then
  echo "FATAL: missing verified Run 4 dense file: $INITIAL_DENSE_FILE" >&2
  exit 1
fi

# ---- Mode 1: verify-step0 (161/161 byte identity + exact full-split BF16 & TQ-KV baselines) ----
run_step0_gate() {
  local s0_out="$OUT_DIR/step0_verify"
  local raw_exp_kl="${HEAL_STEP0_RAW_EXPECTED_KL:-0.01098}"
  local raw_max_delta="${HEAL_STEP0_RAW_MAX_KL_DELTA:-0.0020}"
  local raw_exp_win="${HEAL_STEP0_RAW_EXPECTED_WINDOWS:-14}"
  local raw_exp_tok="${HEAL_STEP0_RAW_EXPECTED_TOKENS:-872789}"
  if [ -f "$s0_out/step0_metrics.json" ]; then
    verify_step0_eval_cache \
      "$s0_out/step0_metrics.json" "step0_verify" "$HEAL_PUBLIC_RAW_EVAL_PACK" \
      "$raw_exp_win" "$raw_exp_tok" "$raw_exp_kl" "$raw_max_delta" "$s0_out/export/step-0"
  else
    echo "=== [Step-0 Gate] Running verify-step0 on raw ($HEAL_PUBLIC_RAW_EVAL_PACK) & replies ($HEAL_PUBLIC_EVAL_PACK) ==="
    # Evaluate full 14-pack raw split (872,789 positions) as primary `--eval-windows` so we gate directly
    # against Run 4's verified Stage-7 full-split raw BF16 KL (0.010980 +/- 0.0020).
    run_dist "$OUT_DIR/logs/step0_raw.log" \
      --mode verify-step0 \
      --shipped-dir "$HEAL_SHIPPED_DIRECTORY" \
      --fit-dir "$FIT_DIR" \
      --dense-file "$INITIAL_DENSE_FILE" \
      --eval-windows "$HEAL_PUBLIC_RAW_EVAL_PACK" \
      --eval-seq-len 65536 \
      --highctx-eval-windows "$HEAL_PUBLIC_EVAL_PACK" \
      --highctx-eval-seq-len 65536 \
      --pp-size "$PP_SIZE" \
      --kv-quant-mode "$KV_QUANT_MODE" \
      --kv-quant-sign-seed "$KV_QUANT_SIGN_SEED" \
      --step0-expected-kl "$raw_exp_kl" \
      --step0-max-kl-delta "$raw_max_delta" \
      --output-dir "$s0_out"
    verify_step0_eval_cache \
      "$s0_out/step0_metrics.json" "step0_verify" "$HEAL_PUBLIC_RAW_EVAL_PACK" \
      "$raw_exp_win" "$raw_exp_tok" "$raw_exp_kl" "$raw_max_delta" "$s0_out/export/step-0"
  fi

  local rep_out="$OUT_DIR/step0_replies_eval"
  local rep_exp_win="${HEAL_STEP0_REPLIES_EXPECTED_WINDOWS:-7}"
  local rep_exp_tok="${HEAL_STEP0_REPLIES_EXPECTED_TOKENS:-404761}"
  if [ -f "$rep_out/eval_metrics.json" ]; then
    verify_step0_eval_cache \
      "$rep_out/eval_metrics.json" "step0_replies_eval" "$HEAL_PUBLIC_EVAL_PACK" \
      "$rep_exp_win" "$rep_exp_tok" "" "" ""
  else
    echo "=== [Step-0 Replies Baseline] Measuring full-token-mean BF16 & TQ-KV KL on replies split ==="
    run_dist "$OUT_DIR/logs/step0_replies.log" \
      --mode evaluate \
      --shipped-dir "$HEAL_SHIPPED_DIRECTORY" \
      --fit-dir "$FIT_DIR" \
      --dense-file "$INITIAL_DENSE_FILE" \
      --eval-windows "$HEAL_PUBLIC_EVAL_PACK" \
      --eval-seq-len 65536 \
      --pp-size "$PP_SIZE" \
      --kv-quant-mode "$KV_QUANT_MODE" \
      --kv-quant-sign-seed "$KV_QUANT_SIGN_SEED" \
      --output-dir "$rep_out"
    verify_step0_eval_cache \
      "$rep_out/eval_metrics.json" "step0_replies_eval" "$HEAL_PUBLIC_EVAL_PACK" \
      "$rep_exp_win" "$rep_exp_tok" "" "" ""
  fi
}

if [ "$MODE" = "verify-step0" ]; then
  run_step0_gate
  echo "=== VERIFY-STEP0 COMPLETE: $OUT_DIR/step0_verify/step0_metrics.json ==="
  exit 0
fi

: "${HEAL_PUBLIC_P1_MIX:?--mode $MODE requires HEAL_PUBLIC_P1_MIX (public .pack:weight list)}"

# ---- Mode 2: smoke (verify-step0 + short 5-step Phase 1 smoke + strict reload KL parity check) ----
if [ "$MODE" = "smoke" ]; then
  run_step0_gate
  SMOKE_STEPS="${HEAL_SMOKE_STEPS:-5}"
  SMOKE_SEQ="${HEAL_SMOKE_SEQ_LEN:-16384}"
  SMOKE_GA="${HEAL_SMOKE_GA:-8}"
  SMOKE_WAVE="${HEAL_SMOKE_WAVE_SIZE:-$([ "$PP_SIZE" -eq 2 ] && echo 2 || echo 1)}"
  echo "=== [Smoke] Running $SMOKE_STEPS-step Phase 1 T3 TQ-KV smoke (S=$SMOKE_SEQ, GA=$SMOKE_GA, wave=$SMOKE_WAVE, fp8=$FP8_STUDENT_MOE, ac=$AC_MODE, cache_idx=$CACHE_INDICES) ==="
  run_dist "$OUT_DIR/logs/smoke_train.log" \
    --mode train \
    --shipped-dir "$HEAL_SHIPPED_DIRECTORY" \
    --fit-dir "$FIT_DIR" \
    --dense-file "$INITIAL_DENSE_FILE" \
    --windows "$HEAL_PUBLIC_P1_MIX" \
    --eval-windows "$HEAL_PUBLIC_EVAL_PACK" \
    --highctx-eval-windows "$HEAL_PUBLIC_RAW_EVAL_PACK" \
    --seq-len "$SMOKE_SEQ" \
    --eval-seq-len 65536 \
    --highctx-eval-seq-len 65536 \
    --pp-size "$PP_SIZE" \
    --wave-size "$SMOKE_WAVE" \
    --grad-accum "$SMOKE_GA" \
    --offload-u-lat \
    --offload-precision "$OFFLOAD_PRECISION" \
    "$GPU_GA_FLAG" \
    "${EXTRA_TRAIN_FLAGS[@]}" \
    --max-steps "$SMOKE_STEPS" \
    --warmup-steps 2 \
    --resnap-every 4 \
    --eval-every 0 \
    --save-every 0 \
    --output-dir "$OUT_DIR/smoke"
  verify_stage_contract_and_predecessor "$OUT_DIR/smoke/export/final/metrics.json" "smoke" "$FIT_DIR"

  echo "=== [Smoke Reload] Fresh --mode evaluate on smoke export ==="
  run_dist "$OUT_DIR/logs/smoke_reload.log" \
    --mode evaluate \
    --shipped-dir "$HEAL_SHIPPED_DIRECTORY" \
    --fit-dir "$OUT_DIR/smoke/export/final" \
    --eval-windows "$HEAL_PUBLIC_EVAL_PACK" \
    --highctx-eval-windows "$HEAL_PUBLIC_RAW_EVAL_PACK" \
    --eval-seq-len 65536 \
    --highctx-eval-seq-len 65536 \
    --pp-size "$PP_SIZE" \
    --kv-quant-mode "$KV_QUANT_MODE" \
    --kv-quant-sign-seed "$KV_QUANT_SIGN_SEED" \
    --output-dir "$OUT_DIR/smoke_reload"
  verify_stage_contract_and_predecessor "$OUT_DIR/smoke_reload/eval_metrics.json" "smoke_reload" "$OUT_DIR/smoke/export/final"

  PYTHONSAFEPATH=1 PYTHONPATH="$TRELLIS_ROOT" "$PYTHON_BIN" -P - \
    "$TRELLIS_ROOT" "$OUT_DIR/smoke/export/final" "$OUT_DIR/smoke_reload/eval_metrics.json" "$KV_QUANT_MODE" <<'PYEOF'
import json, math, subprocess, sys
from pathlib import Path
import heal.standalone_train as st

trellis_root = Path(sys.argv[1]).resolve()
if Path(st.__file__).resolve() != (trellis_root / "heal" / "standalone_train.py").resolve():
    raise SystemExit("FATAL: trainer module path mismatch in smoke reload parity check")

smoke_exp = Path(sys.argv[2])
reload_json = Path(sys.argv[3])
kv_mode = str(sys.argv[4]).strip().lower()

subprocess.run(["sha256sum", "-c", "SHA256SUMS", "--quiet"], cwd=smoke_exp, check=True)
sm = json.loads((smoke_exp / "metrics.json").read_text())
rl = json.loads(reload_json.read_text())

sm_bf16 = float(sm["selected_metrics"]["held-v1"]["kl"])
rl_bf16 = float(rl["held-v1"]["kl"])
if not (math.isfinite(sm_bf16) and math.isfinite(rl_bf16)):
    raise SystemExit(f"FATAL: non-finite smoke BF16 KL: exported={sm_bf16}, reload={rl_bf16}")
if abs(rl_bf16 - sm_bf16) >= 5e-4:
    raise SystemExit(f"FATAL: smoke reload BF16 KL mismatch: reload={rl_bf16:.6f} vs exported={sm_bf16:.6f}")
msg = f"SMOKE RELOAD PARITY PASSED: BF16 exported={sm_bf16:.6f} reload={rl_bf16:.6f} (|d|={abs(rl_bf16 - sm_bf16):.6f})"
if kv_mode not in ("", "none", "off", "bf16"):
    sm_tq = float(sm["selected_metrics"]["held-v1-tqkv"]["kl"])
    rl_tq = float(rl["held-v1-tqkv"]["kl"])
    if not (math.isfinite(sm_tq) and math.isfinite(rl_tq)):
        raise SystemExit(f"FATAL: non-finite smoke TQ-KV KL: exported={sm_tq}, reload={rl_tq}")
    if abs(rl_tq - sm_tq) >= 5e-4:
        raise SystemExit(f"FATAL: smoke reload TQ-KV KL mismatch: reload={rl_tq:.6f} vs exported={sm_tq:.6f}")
    msg += f" | TQ-KV exported={sm_tq:.6f} reload={rl_tq:.6f} (|d|={abs(rl_tq - sm_tq):.6f})"
print(msg)
PYEOF
  echo "=== SMOKE COMPLETE: $OUT_DIR/smoke/export/final ==="
  exit 0
fi

# ---- Mode 3: production (Phase 1 -> Phase 2 -> Phase 3 -> Final Reload Gate) ----
: "${HEAL_PUBLIC_ULTRA_1M_PACK:?--mode production requires HEAL_PUBLIC_ULTRA_1M_PACK (public 1M pack)}"
P3_MIX="${HEAL_PUBLIC_P3_MIX:-$HEAL_PUBLIC_P1_MIX}"
P1_SEQ="${HEAL_P1_SEQ_LEN:-16384}"
P1_GA="${HEAL_P1_GA:-$((16 / DP_SIZE > 0 ? 16 / DP_SIZE : 1))}"
P1_WAVE="${HEAL_P1_WAVE:-$([ "$PP_SIZE" -eq 2 ] && echo 2 || echo 1)}"
P1_STEPS="${HEAL_P1_STEPS:-2800}"
P2_STEPS="${HEAL_P2_STEPS:-48}"
P3_STEPS="${HEAL_P3_STEPS:-800}"

run_step0_gate

RCLONE_P1=()
[ -n "$DRIVE_DEST" ] && RCLONE_P1=(--rclone-remote "$DRIVE_DEST/phase1")
if [ -f "$OUT_DIR/phase1/export/final/metrics.json" ]; then
  verify_stage_contract_and_predecessor "$OUT_DIR/phase1/export/final/metrics.json" "phase1" "$FIT_DIR"
  (cd "$OUT_DIR/phase1/export/final" && sha256sum -c SHA256SUMS --quiet)
  echo "=== [Production 1/3] Phase 1 ALREADY COMPLETE & T3+chain verified; skipping ==="
else
  echo "=== [Production 1/3] Phase 1: $P1_STEPS steps (S=$P1_SEQ, GA=$P1_GA, wave=$P1_WAVE) ==="
  run_dist "$OUT_DIR/logs/phase1.log" \
    --mode train \
    --shipped-dir "$HEAL_SHIPPED_DIRECTORY" \
    --fit-dir "$FIT_DIR" \
    --dense-file "$INITIAL_DENSE_FILE" \
    --windows "$HEAL_PUBLIC_P1_MIX" \
    --eval-windows "$HEAL_PUBLIC_EVAL_PACK" \
    --highctx-eval-windows "$HEAL_PUBLIC_RAW_EVAL_PACK" \
    --seq-len "$P1_SEQ" \
    --eval-seq-len 65536 \
    --highctx-eval-seq-len 65536 \
    --pp-size "$PP_SIZE" \
    --wave-size "$P1_WAVE" \
    --grad-accum "$P1_GA" \
    --offload-u-lat \
    --offload-precision "$OFFLOAD_PRECISION" \
    "$GPU_GA_FLAG" \
    "${EXTRA_TRAIN_FLAGS[@]}" \
    --max-steps "$P1_STEPS" \
    --warmup-steps "${HEAL_P1_WARMUP:-60}" \
    --resnap-every "${HEAL_P1_RESNAP_EVERY:-8}" \
    --eval-every "${HEAL_P1_EVAL_EVERY:-200}" \
    --save-every "${HEAL_P1_SAVE_EVERY:-120}" \
    --output-dir "$OUT_DIR/phase1" \
    "${RCLONE_P1[@]}"
  verify_stage_contract_and_predecessor "$OUT_DIR/phase1/export/final/metrics.json" "phase1" "$FIT_DIR"
fi

P2_GPUS="${HEAL_P2_GPUS:-$PP_SIZE}"
if [ "$P2_GPUS" -lt "$PP_SIZE" ] || [ "$P2_GPUS" -gt "$GPUS" ] || [ $((P2_GPUS % PP_SIZE)) -ne 0 ]; then
  echo "FATAL: HEAL_P2_GPUS=$P2_GPUS must be in [$PP_SIZE, $GPUS] and divisible by PP_SIZE=$PP_SIZE" >&2
  exit 1
fi
P2_DP_SIZE=$((P2_GPUS / PP_SIZE))
P2_INPUT_FIT="$OUT_DIR/phase1/export/final"
if [ -n "${HEAL_PUBLIC_256K_PACK:-}" ]; then
  P2A_STEPS="${HEAL_P2A_STEPS:-27}"
  RCLONE_P2A=()
  [ -n "$DRIVE_DEST" ] && RCLONE_P2A=(--rclone-remote "$DRIVE_DEST/phase2a_256k")
  if [ -f "$OUT_DIR/phase2a_256k/export/final/metrics.json" ]; then
    verify_stage_contract_and_predecessor "$OUT_DIR/phase2a_256k/export/final/metrics.json" "phase2a_256k" "$P2_INPUT_FIT"
    (cd "$OUT_DIR/phase2a_256k/export/final" && sha256sum -c SHA256SUMS --quiet)
    echo "=== [Production 2A/3] Phase 2A (256K) ALREADY COMPLETE & T3+chain verified; skipping ==="
  else
    echo "=== [Production 2A/3] Phase 2A: $P2A_STEPS steps on $P2_GPUS GPUs (256K native NVFP4 traces + 64K replay) ==="
    run_dist_gpus "$P2_GPUS" "$OUT_DIR/logs/phase2a_256k.log" \
      --mode train \
      --shipped-dir "$HEAL_SHIPPED_DIRECTORY" \
      --fit-dir "$P2_INPUT_FIT" \
      --windows "$HEAL_PUBLIC_256K_PACK" \
      --replay-windows "$HEAL_PUBLIC_P1_MIX" \
      --eval-windows "$HEAL_PUBLIC_EVAL_PACK" \
      --highctx-eval-windows "$HEAL_PUBLIC_RAW_EVAL_PACK" \
      --seq-len 262144 \
      --replay-seq-len 65536 \
      --replay-every 4 \
      --eval-seq-len 65536 \
      --highctx-eval-seq-len 65536 \
      --pp-size "$PP_SIZE" \
      --pp-schedule gpipe \
      --ac-mode full \
      --bf16-weight-cache none \
      --no-defer-trellis-bwd \
      --wave-size 1 \
      --grad-accum 1 \
      --replay-grad-accum $((4 / P2_DP_SIZE > 0 ? 4 / P2_DP_SIZE : 1)) \
      --no-train-codes \
      --no-offload-u-lat \
      --save-ac-on-cpu \
      --q-chunk 4096 \
      --distill-chunk 4096 \
      --lr-scale 6.0e-6 \
      --lr-table 5.0e-5 \
      --lr-controllers 1.2e-5 \
      --lr-sconv 1.2e-5 \
      --lr-queries 2.0e-5 \
      --max-steps "$P2A_STEPS" \
      --warmup-steps "${HEAL_P2A_WARMUP:-4}" \
      --resnap-every 0 \
      --save-every "${HEAL_P2A_SAVE_EVERY:-9}" \
      --kv-quant-mode "$KV_QUANT_MODE" \
      --kv-quant-prob "$KV_QUANT_PROB" \
      --kv-quant-sign-seed "$KV_QUANT_SIGN_SEED" \
      --output-dir "$OUT_DIR/phase2a_256k" \
      "${RCLONE_P2A[@]}"
    verify_stage_contract_and_predecessor "$OUT_DIR/phase2a_256k/export/final/metrics.json" "phase2a_256k" "$P2_INPUT_FIT"
  fi
  P2_INPUT_FIT="$OUT_DIR/phase2a_256k/export/final"
fi

RCLONE_P2=()
[ -n "$DRIVE_DEST" ] && RCLONE_P2=(--rclone-remote "$DRIVE_DEST/phase2")
if [ -f "$OUT_DIR/phase2/export/final/metrics.json" ]; then
  verify_stage_contract_and_predecessor "$OUT_DIR/phase2/export/final/metrics.json" "phase2" "$P2_INPUT_FIT"
  (cd "$OUT_DIR/phase2/export/final" && sha256sum -c SHA256SUMS --quiet)
  echo "=== [Production 2/3] Phase 2 ALREADY COMPLETE & T3+chain verified; skipping ==="
else
  echo "=== [Production 2/3] Phase 2: $P2_STEPS steps on $P2_GPUS GPUs (DP=$P2_DP_SIZE x PP=$PP_SIZE, True 1M ultra_1m + 64K replay) ==="
  run_dist_gpus "$P2_GPUS" "$OUT_DIR/logs/phase2.log" \
    --mode train \
    --shipped-dir "$HEAL_SHIPPED_DIRECTORY" \
    --fit-dir "$P2_INPUT_FIT" \
    --windows "$HEAL_PUBLIC_ULTRA_1M_PACK" \
    --replay-windows "$HEAL_PUBLIC_P1_MIX" \
    --eval-windows "$HEAL_PUBLIC_EVAL_PACK" \
    --highctx-eval-windows "$HEAL_PUBLIC_RAW_EVAL_PACK" \
    --seq-len 1048576 \
    --replay-seq-len 65536 \
    --replay-every 4 \
    --eval-seq-len 65536 \
    --highctx-eval-seq-len 65536 \
    --pp-size "$PP_SIZE" \
    --pp-schedule gpipe \
    --ac-mode full \
    --bf16-weight-cache none \
    --no-defer-trellis-bwd \
    --wave-size 1 \
    --grad-accum 1 \
    --replay-grad-accum $((4 / P2_DP_SIZE > 0 ? 4 / P2_DP_SIZE : 1)) \
    --no-train-codes \
    --no-offload-u-lat \
    --save-ac-on-cpu \
    --q-chunk 4096 \
    --distill-chunk 2048 \
    --lr-scale 6.0e-6 \
    --lr-table 5.0e-5 \
    --lr-controllers 1.2e-5 \
    --lr-sconv 1.2e-5 \
    --lr-queries 2.0e-5 \
    --max-steps "$P2_STEPS" \
    --warmup-steps "${HEAL_P2_WARMUP:-4}" \
    --resnap-every 0 \
    --save-every "${HEAL_P2_SAVE_EVERY:-4}" \
    --kv-quant-mode "$KV_QUANT_MODE" \
    --kv-quant-prob "$KV_QUANT_PROB" \
    --kv-quant-sign-seed "$KV_QUANT_SIGN_SEED" \
    --output-dir "$OUT_DIR/phase2" \
    "${RCLONE_P2[@]}"
  verify_stage_contract_and_predecessor "$OUT_DIR/phase2/export/final/metrics.json" "phase2" "$P2_INPUT_FIT"
fi

RCLONE_P3=()
[ -n "$DRIVE_DEST" ] && RCLONE_P3=(--rclone-remote "$DRIVE_DEST/phase3")
if [ -f "$OUT_DIR/phase3/export/final/metrics.json" ]; then
  verify_stage_contract_and_predecessor "$OUT_DIR/phase3/export/final/metrics.json" "phase3" "$OUT_DIR/phase2/export/final"
  (cd "$OUT_DIR/phase3/export/final" && sha256sum -c SHA256SUMS --quiet)
  echo "=== [Production 3/3] Phase 3 ALREADY COMPLETE & T3+chain verified; skipping ==="
else
  echo "=== [Production 3/3] Phase 3: $P3_STEPS steps (Frozen-Code Continuous EMA + RAW-vs-EMA Select) ==="
  run_dist "$OUT_DIR/logs/phase3.log" \
    --mode train \
    --shipped-dir "$HEAL_SHIPPED_DIRECTORY" \
    --fit-dir "$OUT_DIR/phase2/export/final" \
    --windows "$P3_MIX" \
    --eval-windows "$HEAL_PUBLIC_EVAL_PACK" \
    --highctx-eval-windows "$HEAL_PUBLIC_RAW_EVAL_PACK" \
    --seq-len "$P1_SEQ" \
    --eval-seq-len 65536 \
    --highctx-eval-seq-len 65536 \
    --pp-size "$PP_SIZE" \
    --wave-size "$P1_WAVE" \
    --grad-accum "$P1_GA" \
    --no-train-codes \
    --no-offload-u-lat \
    "${EXTRA_TRAIN_FLAGS[@]}" \
    --phase3-freeze-step 0 \
    --ema-decay 0.99 \
    --hidden-align-weight 0.0 \
    --lr-scale 5.0e-6 \
    --lr-table 3.0e-5 \
    --lr-controllers 1.0e-5 \
    --lr-sconv 1.0e-5 \
    --lr-queries 1.5e-5 \
    --max-steps "$P3_STEPS" \
    --warmup-steps "${HEAL_P3_WARMUP:-20}" \
    --resnap-every 0 \
    --eval-every "${HEAL_P3_EVAL_EVERY:-100}" \
    --save-every "${HEAL_P3_SAVE_EVERY:-100}" \
    --output-dir "$OUT_DIR/phase3" \
    "${RCLONE_P3[@]}"
  verify_stage_contract_and_predecessor "$OUT_DIR/phase3/export/final/metrics.json" "phase3" "$OUT_DIR/phase2/export/final"
fi

if [ -f "$OUT_DIR/final_reload/eval_metrics.json" ]; then
  verify_stage_contract_and_predecessor "$OUT_DIR/final_reload/eval_metrics.json" "final_reload" "$OUT_DIR/phase3/export/final"
  echo "=== [Production Reload Gate] ALREADY COMPLETE & T3+chain verified; skipping eval ==="
else
  echo "=== [Production Reload Gate] Fresh --mode evaluate on Phase 3 final export (T3 teacher + TQ-KV) ==="
  run_dist "$OUT_DIR/logs/final_reload_eval.log" \
    --mode evaluate \
    --shipped-dir "$HEAL_SHIPPED_DIRECTORY" \
    --fit-dir "$OUT_DIR/phase3/export/final" \
    --eval-windows "$HEAL_PUBLIC_EVAL_PACK" \
    --highctx-eval-windows "$HEAL_PUBLIC_RAW_EVAL_PACK" \
    --eval-seq-len 65536 \
    --highctx-eval-seq-len 65536 \
    --pp-size "$PP_SIZE" \
    --kv-quant-mode "$KV_QUANT_MODE" \
    --kv-quant-sign-seed "$KV_QUANT_SIGN_SEED" \
    --output-dir "$OUT_DIR/final_reload"
  verify_stage_contract_and_predecessor "$OUT_DIR/final_reload/eval_metrics.json" "final_reload" "$OUT_DIR/phase3/export/final"
fi

PYTHONSAFEPATH=1 PYTHONPATH="$TRELLIS_ROOT" "$PYTHON_BIN" -P - "$TRELLIS_ROOT" "$OUT_DIR" "$KV_QUANT_MODE" "$HEAL_TEACHER_SCULPTOR_BASIS" "$FIT_DIR" "${HEAL_PUBLIC_256K_PACK:-}" <<'PYEOF'
import hashlib, json, math, subprocess, sys
from pathlib import Path
import heal.standalone_train as st

trellis_root = Path(sys.argv[1]).resolve()
expected_trainer = (trellis_root / "heal" / "standalone_train.py").resolve()
actual_trainer = Path(st.__file__).resolve()
if actual_trainer != expected_trainer:
    raise SystemExit(f"FATAL: resolved trainer {actual_trainer} != pinned {expected_trainer}")

out_dir = Path(sys.argv[2])
kv_mode = str(sys.argv[3]).strip().lower()
want_ts = st.build_teacher_sculptor_contract(Path(sys.argv[4]))
initial_fit_dir = Path(sys.argv[5])
has_p2a = bool(sys.argv[6].strip())

def _sha_sums(d: Path) -> str:
    return hashlib.sha256((d / "SHA256SUMS").read_bytes()).hexdigest()

subprocess.run(["sha256sum", "-c", "SHA256SUMS", "--quiet"], cwd=out_dir / "phase3/export/final", check=True)
p1 = json.loads((out_dir / "phase1/export/final/metrics.json").read_text())
p2 = json.loads((out_dir / "phase2/export/final/metrics.json").read_text())
p3 = json.loads((out_dir / "phase3/export/final/metrics.json").read_text())
ev = json.loads((out_dir / "final_reload/eval_metrics.json").read_text())

chain: list[tuple[str, dict, Path]] = [("phase1", p1, initial_fit_dir)]
if has_p2a:
    p2a = json.loads((out_dir / "phase2a_256k/export/final/metrics.json").read_text())
    chain.append(("phase2a_256k", p2a, out_dir / "phase1/export/final"))
    chain.append(("phase2", p2, out_dir / "phase2a_256k/export/final"))
else:
    chain.append(("phase2", p2, out_dir / "phase1/export/final"))
chain.append(("phase3", p3, out_dir / "phase2/export/final"))
chain.append(("final_reload", ev, out_dir / "phase3/export/final"))

for lbl, doc, pred_dir in chain:
    got = {k: (doc.get("teacher_sculptor") or {}).get(k) for k in want_ts.keys()}
    if got != want_ts:
        raise SystemExit(f"FATAL: {lbl} teacher_sculptor contract mismatch: {got} != {want_ts}")
    want_pred = _sha_sums(pred_dir)
    if doc.get("fit_dir_sha256sums") != want_pred:
        raise SystemExit(
            f"FATAL: {lbl} predecessor chain mismatch: {doc.get('fit_dir_sha256sums')} != {pred_dir} ({want_pred})"
        )

s0_kl = float(p1["step0_metrics"]["held-v1"]["kl"])
fin_sel_kl = float(p3["selected_metrics"]["held-v1"]["kl"])
reload_kl = float(ev["held-v1"]["kl"])
if not (math.isfinite(s0_kl) and math.isfinite(fin_sel_kl) and math.isfinite(reload_kl)):
    raise SystemExit(f"FATAL: non-finite BF16 KLs: step0={s0_kl}, final={fin_sel_kl}, reload={reload_kl}")
if abs(reload_kl - fin_sel_kl) >= 5e-4:
    raise SystemExit(f"FATAL: reload BF16 KL mismatch: {reload_kl} vs {fin_sel_kl}")
if not (reload_kl < s0_kl):
    raise SystemExit(f"FATAL: final reload BF16 KL ({reload_kl:.6f}) did not improve over step-0 ({s0_kl:.6f})!")
tq_msg = ""
if kv_mode not in ("", "none", "off", "bf16"):
    s0_tq = float(p1["step0_metrics"]["held-v1-tqkv"]["kl"])
    fin_tq = float(p3["selected_metrics"]["held-v1-tqkv"]["kl"])
    rel_tq = float(ev["held-v1-tqkv"]["kl"])
    if not (math.isfinite(s0_tq) and math.isfinite(fin_tq) and math.isfinite(rel_tq)):
        raise SystemExit(f"FATAL: non-finite TQ-KV KLs: step0={s0_tq}, final={fin_tq}, reload={rel_tq}")
    if abs(rel_tq - fin_tq) >= 5e-4:
        raise SystemExit(f"FATAL: reload TQ-KV KL mismatch: {rel_tq} vs {fin_tq}")
    if not (rel_tq < s0_tq):
        raise SystemExit(f"FATAL: final reload TQ-KV KL ({rel_tq:.6f}) did not improve over step-0 ({s0_tq:.6f})!")
    tq_msg = f" | TQ-KV: step0={s0_tq:.6f} -> final={rel_tq:.6f} (-{100.0*(s0_tq-rel_tq)/s0_tq:.2f}%)"
print(f"T3 PRODUCTION RELOAD GATE PASSED: BF16 step0={s0_kl:.6f} -> final({p3['selected_mode']})={reload_kl:.6f} (-{100.0*(s0_kl-reload_kl)/s0_kl:.2f}%){tq_msg}")
PYEOF

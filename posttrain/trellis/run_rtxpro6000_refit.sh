#!/usr/bin/env bash
# SPDX-License-Identifier: FSL-1.1-ALv2
# Standalone launcher for 1x RTX PRO 6000 (96 GB SM120) fresh-fit quantization (`refit_v2`).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/.venv/bin/python}"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="$(command -v python3)"
fi

MODEL_DIR="${MODEL_DIR:-${INKLING_MODEL_DIR:-${REPO_ROOT}/models/Inkling-2-Mini}}"
DATA_DIR="${DATA_DIR:-${REPO_ROOT}/public_data/public_long1_v3}"
WORK_ROOT="${WORK_ROOT:-${REPO_ROOT}/.scratch/refit_v2_rtxpro6000}"
EXPORT_DIR="${EXPORT_DIR:-}"

TARGET_EXPERT_GB="${TARGET_EXPERT_GB:-8.61}"
MAX_LOADER_WEIGHT_GB="${MAX_LOADER_WEIGHT_GB:-9.45}"
BW_MODE="${BW_MODE:-routing_mtp0}"
BW_WEIGHT="${BW_WEIGHT:-0.35}"
HIP_LOOKUP_WEIGHT="${HIP_LOOKUP_WEIGHT:-0.0}"
SCULPT_T3="${SCULPT_T3:-1}"
ALLOW_OFFLINE="${ALLOW_OFFLINE:-1}"
DENSE_HSCALE="${DENSE_HSCALE:-1}"
REFINE_SCALE="${REFINE_SCALE:-1}"
POLISH_CHOICES="${POLISH_CHOICES:-0}"
POLISH_PASSES="${POLISH_PASSES:-1}"
JOINT_SCALES="${JOINT_SCALES:-1}"
SUPER_BATCH_TOKENS="${SUPER_BATCH_TOKENS:-500000}"
POSITIONS_AT_ONCE="${POSITIONS_AT_ONCE:-8192}"
STAGES="${STAGES:-all}"

EXTRA_ARGS=()
if [[ -n "${MAX_LOADER_WEIGHT_GB}" ]]; then
  EXTRA_ARGS+=(--max-loader-weight-gb "${MAX_LOADER_WEIGHT_GB}")
fi
if [[ -n "${EXPORT_DIR}" ]]; then
  EXTRA_ARGS+=(--export-dir "${EXPORT_DIR}")
fi
if [[ "${SCULPT_T3}" == "1" ]]; then
  EXTRA_ARGS+=(--sculpt-t3)
fi
if [[ "${ALLOW_OFFLINE}" == "1" ]]; then
  EXTRA_ARGS+=(--allow-offline)
fi
if [[ "${DENSE_HSCALE}" == "0" ]]; then
  EXTRA_ARGS+=(--no-dense-hscale)
fi
if [[ "${REFINE_SCALE}" == "0" ]]; then
  EXTRA_ARGS+=(--no-refine-scale)
fi
if [[ "${POLISH_CHOICES}" == "1" ]]; then
  EXTRA_ARGS+=(--polish-choices --polish-passes "${POLISH_PASSES}")
fi
if [[ "${JOINT_SCALES}" == "0" ]]; then
  EXTRA_ARGS+=(--no-joint-scales)
fi

export PYTHONPATH="${SCRIPT_DIR}:${SCRIPT_DIR}/../excision:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

echo "[run_rtxpro6000_refit] MODEL_DIR=${MODEL_DIR}"
echo "[run_rtxpro6000_refit] DATA_DIR=${DATA_DIR}"
echo "[run_rtxpro6000_refit] WORK_ROOT=${WORK_ROOT}"
echo "[run_rtxpro6000_refit] GPU check:"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader || true
else
  echo "  (nvidia-smi not present on this host)"
fi

exec "${PYTHON_BIN}" "${SCRIPT_DIR}/refit_v2_rtxpro6000.py" \
  --model-dir "${MODEL_DIR}" \
  --data-dir "${DATA_DIR}" \
  --work-root "${WORK_ROOT}" \
  --target-expert-gb "${TARGET_EXPERT_GB}" \
  --bw-mode "${BW_MODE}" \
  --bw-weight "${BW_WEIGHT}" \
  --hip-lookup-weight "${HIP_LOOKUP_WEIGHT}" \
  --super-batch-tokens "${SUPER_BATCH_TOKENS}" \
  --positions-at-once "${POSITIONS_AT_ONCE}" \
  --stages "${STAGES}" \
  "${EXTRA_ARGS[@]}" \
  "$@"

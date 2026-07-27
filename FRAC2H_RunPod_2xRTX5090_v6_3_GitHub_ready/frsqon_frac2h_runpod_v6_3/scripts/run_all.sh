#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${FRSQON_ENV_FILE:-${ROOT}/configs/runpod_2x_rtx5090.env}"

if [[ -f "${ENV_FILE}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
  set +a
fi

WORKSPACE="${FRSQON_WORKSPACE:-/workspace}"
VENV="${FRSQON_VENV:-${WORKSPACE}/venvs/frsqon-frac2h}"

if [[ ! -x "${VENV}/bin/python" ]]; then
  echo "Virtual environment not found at ${VENV}. Run scripts/install_runpod.sh first." >&2
  exit 1
fi

source "${VENV}/bin/activate"
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export HF_HOME="${HF_HOME:-${WORKSPACE}/.cache/huggingface}"
export TORCH_HOME="${TORCH_HOME:-${WORKSPACE}/.cache/torch}"

LOG_DIR="${WORKSPACE}/frsqon_runs/frsqon_frac2h_wikitext103_runpod_v6_3/orchestrator_logs"
mkdir -p "${LOG_DIR}"
MASTER_LOG="${LOG_DIR}/master_$(date -u +%Y%m%dT%H%M%SZ).log"

echo "Master log: ${MASTER_LOG}"
echo "Status command: ${ROOT}/scripts/status.sh"
echo "GPU monitor: watch -n 2 nvidia-smi"
echo "Execution: two independent single-GPU workers; fixed steps; no DDP"

set +e
python -u -m frsqon_runpod.pipeline "$@" 2>&1 | tee -a "${MASTER_LOG}"
status=${PIPESTATUS[0]}
set -e
exit "${status}"

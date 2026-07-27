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
  echo "Virtual environment not found at ${VENV}." >&2
  exit 1
fi
source "${VENV}/bin/activate"
python -m frsqon_runpod.status
printf '\nGPU utilization:\n'
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader,nounits || true

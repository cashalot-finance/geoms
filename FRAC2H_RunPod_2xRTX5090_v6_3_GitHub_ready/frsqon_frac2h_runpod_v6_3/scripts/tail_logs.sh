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
LOG_DIR="${WORKSPACE}/frsqon_runs/frsqon_frac2h_wikitext103_runpod_v6_3/orchestrator_logs"
latest=$(find "${LOG_DIR}" -maxdepth 1 -type f \( -name 'master_*.log' -o -name 'detached_*.log' \) -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -n1 | cut -d' ' -f2-)
if [[ -z "${latest:-}" ]]; then
  echo "No pipeline log found in ${LOG_DIR}" >&2
  exit 1
fi
echo "Following ${latest}"
tail -f "${latest}"

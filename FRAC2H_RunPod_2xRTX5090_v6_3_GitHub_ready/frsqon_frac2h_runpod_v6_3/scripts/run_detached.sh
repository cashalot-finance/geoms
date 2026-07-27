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
mkdir -p "${LOG_DIR}"
DETACHED_LOG="${LOG_DIR}/detached_$(date -u +%Y%m%dT%H%M%SZ).log"
nohup "${ROOT}/scripts/run_all.sh" "$@" >"${DETACHED_LOG}" 2>&1 &
pid=$!
printf '%s\n' "${pid}" >"${LOG_DIR}/pipeline.pid"
echo "Started PID ${pid}"
echo "Log: ${DETACHED_LOG}"
echo "Follow: tail -f ${DETACHED_LOG}"

#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INTERVAL="${1:-5}"
while true; do
  clear || true
  date -u '+UTC %Y-%m-%d %H:%M:%S'
  echo
  "${ROOT}/scripts/status.sh" || true
  echo
  echo "Refresh every ${INTERVAL}s; Ctrl-C to stop monitoring."
  sleep "${INTERVAL}"
done

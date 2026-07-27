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
PYTHON_BIN="${PYTHON_BIN:-python3}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-${WORKSPACE}/.cache/pip}"

mkdir -p "${WORKSPACE}/venvs" "${WORKSPACE}/frsqon_runs" "${WORKSPACE}/frsqon_data" "${WORKSPACE}/frsqon_artifacts" "${WORKSPACE}/.cache/pip"

available_kib=$(df -Pk "${WORKSPACE}" | awk 'NR==2 {print $4}')
minimum_kib=$((25 * 1024 * 1024))
if [[ -z "${available_kib}" || "${available_kib}" -lt "${minimum_kib}" ]]; then
  echo "At least 25 GiB free space is required below ${WORKSPACE}." >&2
  df -h "${WORKSPACE}" >&2 || true
  exit 1
fi
echo "Workspace storage:"
df -h "${WORKSPACE}"

if ! "${PYTHON_BIN}" -m venv --help >/dev/null 2>&1; then
  if command -v apt-get >/dev/null 2>&1; then
    apt-get update -qq
    apt-get install -y -qq python3-venv
  else
    echo "python venv is unavailable and apt-get is not present" >&2
    exit 1
  fi
fi

if [[ ! -x "${VENV}/bin/python" ]]; then
  "${PYTHON_BIN}" -m venv "${VENV}"
fi

source "${VENV}/bin/activate"
python -m pip install --upgrade pip setuptools wheel

# RTX 5090 is Blackwell/sm_120. Install an official PyTorch build with CUDA 13.0.
# The check is idempotent and avoids re-downloading the wheel on subsequent setup runs.
if ! python - <<'PY'
import sys
try:
    import torch
    version_ok = tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2]) >= (2, 12)
    cuda = torch.version.cuda or "0.0"
    cuda_ok = tuple(int(x) for x in cuda.split('.')[:2]) >= (12, 8)
    arch_list = torch.cuda.get_arch_list() if torch.cuda.is_available() else []
    blackwell_ok = (not torch.cuda.is_available()) or ("sm_120" in arch_list)
    print({
        "torch": torch.__version__,
        "cuda": cuda,
        "version_ok": version_ok,
        "cuda_ok": cuda_ok,
        "compiled_architectures": arch_list,
        "blackwell_ok": blackwell_ok,
    })
    sys.exit(0 if version_ok and cuda_ok and blackwell_ok else 1)
except Exception as exc:
    print(type(exc).__name__, exc)
    sys.exit(1)
PY
then
  python -m pip uninstall -y torch torchvision torchaudio >/dev/null 2>&1 || true
  python -m pip install --no-cache-dir torch==2.12.1 --index-url https://download.pytorch.org/whl/cu130
fi

python -m pip install -e "${ROOT}" --no-build-isolation

python - <<'PY'
import json
import torch

result = {
    "torch": torch.__version__,
    "torch_cuda": torch.version.cuda,
    "cuda_available": torch.cuda.is_available(),
    "device_count": torch.cuda.device_count(),
    "compiled_architectures": torch.cuda.get_arch_list() if torch.cuda.is_available() else [],
    "devices": [],
}
if torch.cuda.is_available():
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        x = torch.randn(1024, 1024, device=f"cuda:{index}", dtype=torch.float16)
        y = x @ x
        torch.cuda.synchronize(index)
        result["devices"].append({
            "index": index,
            "name": props.name,
            "memory_gib": props.total_memory / 2**30,
            "capability": list(torch.cuda.get_device_capability(index)),
            "finite_smoke": bool(torch.isfinite(y).all().item()),
        })
print(json.dumps(result, indent=2))
if not result["cuda_available"] or result["device_count"] < 2:
    raise SystemExit("Two visible CUDA GPUs are required by the default RunPod configuration")
if any(tuple(row["capability"]) == (12, 0) for row in result["devices"]) and "sm_120" not in result["compiled_architectures"]:
    raise SystemExit("The installed PyTorch wheel does not contain sm_120 support")
PY

python -m pytest -q "${ROOT}/tests"

echo
echo "Installation complete."
echo "Virtual environment: ${VENV}"
echo "Launch command:      ${ROOT}/scripts/run_all.sh"

#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
LOG_DIR="${REPO_ROOT}/output/sweep_logs/$(date +%Y%m%d_%H%M%S)"
mkdir -p "${LOG_DIR}"

DEFAULT_CONFIGS=(
  "${SCRIPT_DIR}/offline_16_grad_steps_1_epoch.yaml"
  "${SCRIPT_DIR}/offline_16_grad_steps_2_epoch.yaml"
  "${SCRIPT_DIR}/offline_16_grad_steps_4_epoch.yaml"
  "${SCRIPT_DIR}/offline_16_grad_steps_8_epoch.yaml"
  "${SCRIPT_DIR}/offline_16_grad_steps_16_epoch.yaml"
  "${SCRIPT_DIR}/offline_32_grad_steps_1_epoch.yaml"
  "${SCRIPT_DIR}/offline_32_grad_steps_2_epoch.yaml"
  "${SCRIPT_DIR}/offline_32_grad_steps_4_epoch.yaml"
  "${SCRIPT_DIR}/offline_32_grad_steps_8_epoch.yaml"
  "${SCRIPT_DIR}/offline_32_grad_steps_16_epoch.yaml"
)

if [[ $# -gt 0 ]]; then
  CONFIGS=("$@")
else
  CONFIGS=("${DEFAULT_CONFIGS[@]}")
fi

cd "${REPO_ROOT}"

PASSED=()
FAILED=()

echo "Starting GRPO sweep (${#CONFIGS[@]} configs). Logs: ${LOG_DIR}"

for cfg in "${CONFIGS[@]}"; do
  name="$(basename "${cfg}" .yaml)"
  log_file="${LOG_DIR}/${name}.log"
  echo "========================================================================"
  echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] Running ${name} (${cfg})"
  echo "========================================================================"

  if python -u cs336_alignment/grpo.py --config "${cfg}" 2>&1 | tee "${log_file}"; then
    echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] SUCCEEDED: ${name}"
    PASSED+=("${name}")
  else
    status=$?
    echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] FAILED (exit ${status}): ${name}"
    FAILED+=("${name} (exit ${status})")
  fi
done

echo "========================================================================"
echo "Sweep finished. Passed: ${#PASSED[@]}, Failed: ${#FAILED[@]}"
if [[ ${#PASSED[@]} -gt 0 ]]; then
  printf '  PASS: %s\n' "${PASSED[@]}"
fi
if [[ ${#FAILED[@]} -gt 0 ]]; then
  printf '  FAIL: %s\n' "${FAILED[@]}"
  exit 1
fi

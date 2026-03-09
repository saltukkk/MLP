#!/usr/bin/env bash
set -euo pipefail

PYTHON_EXE="${PYTHON_EXE:-python3}"
DEVICE="${DEVICE:-cpu}"
EPOCHS="${EPOCHS:-10}"
RESULTS_DIR="${RESULTS_DIR:-results/experiments}"
TUNE_SEED="${TUNE_SEED:-42}"
EVAL_SEEDS="${EVAL_SEEDS:-42,123,999}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

"${PYTHON_EXE}" "${PROJECT_ROOT}/experiments/run_experiments.py" \
  --project-root "${PROJECT_ROOT}" \
  --python-exe "${PYTHON_EXE}" \
  --device "${DEVICE}" \
  --epochs "${EPOCHS}" \
  --results-dir "${RESULTS_DIR}" \
  --tune-seed "${TUNE_SEED}" \
  --eval-seeds "${EVAL_SEEDS}"

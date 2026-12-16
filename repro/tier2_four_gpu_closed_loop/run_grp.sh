#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

exec "${PYTHON_BIN}" "${SCRIPT_DIR}/benchmark_grp.py" \
  --model "${MODEL:-Qwen/Qwen3-4B}" \
  --dataset "${DATASET:-${SCRIPT_DIR}/sample_data/dapo_math_mini.jsonl}" \
  --output-dir "${OUTPUT_DIR:-./logs/tier2_8gpu_grp}" \
  --python-bin "${PYTHON_BIN}" \
  "$@"

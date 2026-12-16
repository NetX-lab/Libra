#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

exec "${PYTHON_BIN}" "${SCRIPT_DIR}/benchmark_ehp.py" \
  --model "${MODEL:-Qwen/Qwen3-4B}" \
  --dataset "${DATASET:-${SCRIPT_DIR}/sample_data/dapo_math_mini.jsonl}" \
  --output-dir "${OUTPUT_DIR:-./logs/tier2_8gpu_ehp}" \
  --steps "${STEPS:-3}" \
  --warmup-steps "${WARMUP_STEPS:-1}" \
  --seq-len "${SEQ_LEN:-1536}" \
  --micro-batch-size "${MICRO_BATCH_SIZE:-2}" \
  "$@"

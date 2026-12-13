#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

exec "${PYTHON_BIN}" "${SCRIPT_DIR}/benchmark_ehp.py" \
  --model "${MODEL:-/mnt/tidal-alsh-hilab/dataset/diandian/model/qwen3/Qwen3-4B}" \
  --dataset "${DATASET:-${SCRIPT_DIR}/sample_data/dapo_math_mini.jsonl}" \
  --output-dir "${OUTPUT_DIR:-/workspace/libra-tier2-eval/runs/h20_8gpu_ehp}" \
  --steps "${STEPS:-3}" \
  --warmup-steps "${WARMUP_STEPS:-1}" \
  --seq-len "${SEQ_LEN:-1536}" \
  --micro-batch-size "${MICRO_BATCH_SIZE:-2}" \
  "$@"

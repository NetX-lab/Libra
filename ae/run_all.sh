#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
DRY_RUN=0
SKIP_KICK_THE_TIRES=0
MODEL="${MODEL:-Qwen/Qwen3-14B}"
SMALL_MODEL="${SMALL_MODEL:-Qwen/Qwen3-4B}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
E3_STEPS="${E3_STEPS:-2}"
E4_STEPS="${E4_STEPS:-2}"
E4_SYNC_INTERVAL="${E4_SYNC_INTERVAL:-2}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/ae/outputs}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --python)
      PYTHON_BIN="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --skip-kick-the-tires)
      SKIP_KICK_THE_TIRES=1
      shift
      ;;
    --model)
      MODEL="$2"
      shift 2
      ;;
    --small-model)
      SMALL_MODEL="$2"
      shift 2
      ;;
    --gpus)
      GPUS="$2"
      shift 2
      ;;
    --e3-steps)
      E3_STEPS="$2"
      shift 2
      ;;
    --e4-steps)
      E4_STEPS="$2"
      shift 2
      ;;
    --e4-sync-interval)
      E4_SYNC_INTERVAL="$2"
      shift 2
      ;;
    --output-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

START_TS=$(date +%s)
mkdir -p "$OUT_DIR"

if [[ "$SKIP_KICK_THE_TIRES" -eq 0 ]]; then
  echo "=== Step 0: Kick-the-Tires ==="
  PYTHON_BIN="$PYTHON_BIN" bash "$REPO_ROOT/ae/kick_the_tires.sh" --output-dir "$OUT_DIR/kick_the_tires"
else
  echo "=== Step 0: Kick-the-Tires skipped (--skip-kick-the-tires) ==="
fi

echo "=== Step 1 (E1): Causality-Guided Bucket Scheduler ==="
if [[ "$DRY_RUN" -eq 1 ]]; then
  PYTHON_BIN="$PYTHON_BIN" bash "$REPO_ROOT/ae/run_e1_routing.sh" \
    --eval-mode analytic --output-dir "$OUT_DIR/e1"
else
  PYTHON_BIN="$PYTHON_BIN" bash "$REPO_ROOT/ae/run_e1_routing.sh" \
    --eval-mode vllm --model "$MODEL" --gpus "$GPUS" --output-dir "$OUT_DIR/e1"
fi

echo "=== Step 2 (E2): Global Resource Planner & Cost Evaluator ==="
if [[ "$DRY_RUN" -eq 1 ]]; then
  PYTHON_BIN="$PYTHON_BIN" bash "$REPO_ROOT/ae/run_e2_planner_ce.sh" --output-dir "$OUT_DIR/e2"
else
  PYTHON_BIN="$PYTHON_BIN" bash "$REPO_ROOT/ae/run_e2_planner_ce.sh" \
    --live-gpu-calibrate --model "$MODEL" --output-dir "$OUT_DIR/e2"
fi

echo "=== Step 3 (E3): Elastic Hybrid Pool & Non-Blocking Join ==="
if [[ "$DRY_RUN" -eq 1 ]]; then
  PYTHON_BIN="$PYTHON_BIN" bash "$REPO_ROOT/ae/run_e3_elastic_overhead.sh" \
    --dry-run --output-dir "$OUT_DIR/e3"
else
  PYTHON_BIN="$PYTHON_BIN" bash "$REPO_ROOT/ae/run_e3_elastic_overhead.sh" \
    --model "$SMALL_MODEL" --steps "$E3_STEPS" --output-dir "$OUT_DIR/e3"
fi

echo "=== Step 4 (E4): End-to-End & Ablation ==="
if [[ "$DRY_RUN" -eq 1 ]]; then
  PYTHON_BIN="$PYTHON_BIN" bash "$REPO_ROOT/ae/run_e4_ablation_e2e.sh" \
    --mode 16gpu --dry-run --output-dir "$OUT_DIR/e4"
else
  PYTHON_BIN="$PYTHON_BIN" bash "$REPO_ROOT/ae/run_e4_ablation_e2e.sh" \
    --mode 8gpu-grp --model "$SMALL_MODEL" --steps "$E4_STEPS" --sync-interval "$E4_SYNC_INTERVAL" --output-dir "$OUT_DIR/e4"
fi

END_TS=$(date +%s)
ELAPSED_S=$((END_TS - START_TS))
echo "[PASS] Full AE suite finished in $((ELAPSED_S / 60))m $((ELAPSED_S % 60))s. Artifacts saved under: $OUT_DIR"

#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
source "$REPO_ROOT/ae/_env.sh"

PYTHON_BIN="${PYTHON_BIN:-python3}"
PLOT_PYTHON_BIN="${PLOT_PYTHON_BIN:-$PYTHON_BIN}"
MODE="${MODE:-8gpu-grp}"
DRY_RUN=0
MODEL="${MODEL:-}"
TASKS="${TASKS:-}"
RUN_DIR="${RUN_DIR:-$REPO_ROOT/ae/outputs/e4/run}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/ae/outputs/e4}"
STEPS="${STEPS:-4}"
SYNC_INTERVAL="${SYNC_INTERVAL:-2}"
SUITE="${SUITE:-e2e2}"
DEFAULT_16GPU_CFG="$REPO_ROOT/configs/r2e_qwen3_14b_16gpu_waterlevel.yaml"
if [[ ! -f "$DEFAULT_16GPU_CFG" ]]; then
  DEFAULT_16GPU_CFG="$REPO_ROOT/configs/r2e_qwen3_14b_16gpu.yaml"
fi
CONFIG_16GPU="${CONFIG_16GPU:-$DEFAULT_16GPU_CFG}"
PROFILE_16GPU="${PROFILE_16GPU:-$REPO_ROOT/examples/r2e_qwen3_14b_waterlevel/startup-lengths.jsonl}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --python) PYTHON_BIN="$2"; shift 2 ;;
    --plot-python) PLOT_PYTHON_BIN="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --model) MODEL="$2"; shift 2 ;;
    --tasks) TASKS="$2"; shift 2 ;;
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    --output-dir) OUT_DIR="$2"; shift 2 ;;
    --config) CONFIG_16GPU="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --sync-interval) SYNC_INTERVAL="$2"; shift 2 ;;
    --suite) SUITE="$2"; shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "$MODEL" ]]; then
  if [[ "$MODE" == "8gpu-grp" ]]; then
    MODEL="$MONZA_DEFAULT_MODEL_4B"
  else
    MODEL="$MONZA_DEFAULT_MODEL_14B"
  fi
fi

mkdir -p "$OUT_DIR"

case "$MODE" in
  8gpu-grp)
    CMD=(
      "$PYTHON_BIN" "$REPO_ROOT/repro/tier2_four_gpu_closed_loop/benchmark_grp.py"
      --model "$MODEL"
      --suite "$SUITE"
      --multi-gpu-train
      --steps "$STEPS"
      --sync-interval "$SYNC_INTERVAL"
      --output-dir "$OUT_DIR"
    )
    if [[ "$DRY_RUN" -eq 1 ]]; then
      CMD+=(--dry-run)
    fi
    echo "[E4] Running 8-GPU ${SUITE} closed-loop benchmark (steps=${STEPS}, sync=${SYNC_INTERVAL}, dry_run=${DRY_RUN})..."
    "${CMD[@]}"
    if [[ "$DRY_RUN" -eq 1 ]]; then
      echo "[E4] Validating 16-GPU reference configuration (${CONFIG_16GPU})..."
      "$PYTHON_BIN" -c "
from RL_Framework.config import AsyncRLConfig
cfg = AsyncRLConfig.from_yaml('$CONFIG_16GPU')
assert cfg.n_total_gpus == 16, f'Expected 16-GPU config, got {cfg.n_total_gpus}'
print('Loaded 16-GPU config OK (train:', cfg.train_gpus, 'rollout:', cfg.rollout_gpus, ')')
"
    fi
    ;;
  16gpu|16gpu-slurm)
    if [[ "$DRY_RUN" -eq 1 ]]; then
      echo "[E4] Validating 16-GPU Qwen3-14B configuration & waterlevel reference artifacts..."
      "$PYTHON_BIN" -c "
from RL_Framework.config import AsyncRLConfig
cfg = AsyncRLConfig.from_yaml('$CONFIG_16GPU')
print('Loaded 16-GPU config:', '$CONFIG_16GPU')
print('train_gpus:', cfg.train_gpus, 'rollout_gpus:', cfg.rollout_gpus, 'total:', cfg.n_total_gpus)
assert cfg.n_total_gpus == 16, f'Expected 16-GPU config, got {cfg.n_total_gpus}'
"
      echo "[E4] Dry-run 16-GPU config check passed."
    else
      if [[ -z "$TASKS" ]]; then
        echo "[ERROR] --tasks /path/to/r2e-tasks.jsonl is required for live 16gpu-slurm run." >&2
        exit 2
      fi
      echo "[E4] Submitting 16-GPU Qwen3-14B Slurm job..."
      sbatch "$REPO_ROOT/scripts/submit_r2e_qwen3_14b_16gpu.slurm" \
        --source "$REPO_ROOT" \
        --model "$MODEL" \
        --tasks "$TASKS" \
        --config "$CONFIG_16GPU" \
        --run-dir "$RUN_DIR" \
        --history-jsonl "$PROFILE_16GPU"
    fi
    ;;
  *)
    echo "Unsupported --mode '$MODE'. Use '8gpu-grp', '16gpu', or '16gpu-slurm'." >&2
    exit 1
    ;;
esac

echo "[E4] Generating Fig. 7 & Fig. 9 plots..."
PLOT_ARGS=(--output-dir "$OUT_DIR" --run-dir "$RUN_DIR" --reference-csv "$REPO_ROOT/examples/r2e_qwen3_14b_waterlevel/reference-updates.csv")
if [[ -f "$OUT_DIR/grp_summary.json" ]]; then
  PLOT_ARGS+=(--grp-json "$OUT_DIR/grp_summary.json")
fi

if "$PLOT_PYTHON_BIN" -c "import matplotlib" >/dev/null 2>&1; then
  "$PLOT_PYTHON_BIN" "$REPO_ROOT/ae/plot_e4_ablation_e2e.py" "${PLOT_ARGS[@]}"
elif command -v python3 >/dev/null 2>&1 && python3 -c "import matplotlib" >/dev/null 2>&1; then
  python3 "$REPO_ROOT/ae/plot_e4_ablation_e2e.py" "${PLOT_ARGS[@]}"
else
  "$PYTHON_BIN" "$REPO_ROOT/ae/plot_e4_ablation_e2e.py" "${PLOT_ARGS[@]}" --no-plot
fi

echo "[PASS] E4 finished. Outputs in $OUT_DIR"

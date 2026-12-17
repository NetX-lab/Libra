#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
source "$REPO_ROOT/ae/_env.sh"

PYTHON_BIN="${PYTHON_BIN:-python3}"
PLOT_PYTHON_BIN="${PLOT_PYTHON_BIN:-$PYTHON_BIN}"
HARDWARE="${HARDWARE:-}"
MODEL_ARCH="${MODEL_ARCH:-configs/model_arch_config/qwen3-14b.yaml}"
MODEL="${MODEL:-$MONZA_DEFAULT_MODEL_14B}"
LIVE_CALIBRATE=0
OUT_DIR="${OUT_DIR:-$REPO_ROOT/ae/outputs/e2}"
ROLLOUT_CALIBS=()
TRAIN_CALIBS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --python) PYTHON_BIN="$2"; shift 2 ;;
    --plot-python) PLOT_PYTHON_BIN="$2"; shift 2 ;;
    --hardware) HARDWARE="$2"; shift 2 ;;
    --model-arch) MODEL_ARCH="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --live-gpu-calibrate) LIVE_CALIBRATE=1; shift ;;
    --rollout-calib-json) ROLLOUT_CALIBS+=("$2"); shift 2 ;;
    --train-calib-json) TRAIN_CALIBS+=("$2"); shift 2 ;;
    --output-dir) OUT_DIR="$2"; shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "$HARDWARE" ]]; then
  HARDWARE="$("$PYTHON_BIN" -c '
try:
    import torch
    name = torch.cuda.get_device_name(0).upper() if torch.cuda.is_available() else ""
except Exception:
    name = ""
for tok, p in [("H200", "configs/hardware_config/h200_141g.yaml"),
               ("H100", "configs/hardware_config/h100_80g.yaml"),
               ("H20", "configs/hardware_config/h20_3e_141g.yaml"),
               ("A100", "configs/hardware_config/a100_80g.yaml")]:
    if tok in name:
        print(p); break
else:
    print("configs/hardware_config/h200_141g.yaml")
' 2>/dev/null || echo "configs/hardware_config/h200_141g.yaml")"
fi

mkdir -p "$OUT_DIR"
OUT_JSON="$OUT_DIR/e2_metrics.json"

CMD=(
  "$PYTHON_BIN" "$REPO_ROOT/ae/bench_e2_planner_ce.py"
  --hardware "$HARDWARE"
  --model-arch "$MODEL_ARCH"
  --model "$MODEL"
  --output "$OUT_JSON"
)
if [[ "$LIVE_CALIBRATE" -eq 1 ]]; then
  CMD+=(--live-gpu-calibrate)
fi
if [[ "${#ROLLOUT_CALIBS[@]}" -gt 0 ]]; then
  CMD+=(--rollout-calib-json "${ROLLOUT_CALIBS[@]}")
fi
if [[ "${#TRAIN_CALIBS[@]}" -gt 0 ]]; then
  CMD+=(--train-calib-json "${TRAIN_CALIBS[@]}")
fi

echo "[E2] Running Planner memoization scaling & Cost Evaluator fidelity benchmark (live_calib=${LIVE_CALIBRATE})..."
"${CMD[@]}"

if "$PLOT_PYTHON_BIN" -c "import matplotlib" >/dev/null 2>&1; then
  "$PLOT_PYTHON_BIN" "$REPO_ROOT/ae/plot_e2_planner_ce.py" --input "$OUT_JSON" --output-dir "$OUT_DIR"
elif command -v python3 >/dev/null 2>&1 && python3 -c "import matplotlib" >/dev/null 2>&1; then
  python3 "$REPO_ROOT/ae/plot_e2_planner_ce.py" --input "$OUT_JSON" --output-dir "$OUT_DIR"
else
  echo "[E2] matplotlib not available; generating e2_summary.md (--no-plot)..."
  "$PYTHON_BIN" "$REPO_ROOT/ae/plot_e2_planner_ce.py" --input "$OUT_JSON" --output-dir "$OUT_DIR" --no-plot
fi

echo "[PASS] E2 finished. Outputs in $OUT_DIR"

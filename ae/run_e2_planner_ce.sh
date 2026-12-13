#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
PLOT_PYTHON_BIN="${PLOT_PYTHON_BIN:-$PYTHON_BIN}"
HARDWARE="${HARDWARE:-configs/hardware_config/h20_3e_141g.yaml}"
MODEL_ARCH="${MODEL_ARCH:-configs/model_arch_config/qwen3-14b.yaml}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/ae/outputs/e2}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --python) PYTHON_BIN="$2"; shift 2 ;;
    --plot-python) PLOT_PYTHON_BIN="$2"; shift 2 ;;
    --hardware) HARDWARE="$2"; shift 2 ;;
    --model-arch) MODEL_ARCH="$2"; shift 2 ;;
    --output-dir) OUT_DIR="$2"; shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

mkdir -p "$OUT_DIR"
OUT_JSON="$OUT_DIR/e2_metrics.json"

echo "[E2] Running Planner memoization scaling & Cost Evaluator fidelity benchmark..."
"$PYTHON_BIN" "$REPO_ROOT/ae/bench_e2_planner_ce.py" \
  --hardware "$HARDWARE" \
  --model-arch "$MODEL_ARCH" \
  --output "$OUT_JSON"

if "$PLOT_PYTHON_BIN" -c "import matplotlib" >/dev/null 2>&1; then
  "$PLOT_PYTHON_BIN" "$REPO_ROOT/ae/plot_e2_planner_ce.py" --input "$OUT_JSON" --output-dir "$OUT_DIR"
elif command -v python3 >/dev/null 2>&1 && python3 -c "import matplotlib" >/dev/null 2>&1; then
  python3 "$REPO_ROOT/ae/plot_e2_planner_ce.py" --input "$OUT_JSON" --output-dir "$OUT_DIR"
else
  echo "[E2] matplotlib not available; skipping plot rendering (JSON saved at $OUT_JSON)."
fi

echo "[PASS] E2 finished. Outputs in $OUT_DIR"

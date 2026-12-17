#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
source "$REPO_ROOT/ae/_env.sh"

PYTHON_BIN="${PYTHON_BIN:-python3}"
PLOT_PYTHON_BIN="${PLOT_PYTHON_BIN:-$PYTHON_BIN}"
DRY_RUN=0
MODEL="${MODEL:-$MONZA_DEFAULT_MODEL_4B}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/ae/outputs/e3}"
STEPS="${STEPS:-3}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --python) PYTHON_BIN="$2"; shift 2 ;;
    --plot-python) PLOT_PYTHON_BIN="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --model) MODEL="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --output-dir) OUT_DIR="$2"; shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

mkdir -p "$OUT_DIR"

CMD=(
  "$PYTHON_BIN" "$REPO_ROOT/repro/tier2_four_gpu_closed_loop/benchmark_ehp.py"
  --model "$MODEL"
  --steps "$STEPS"
  --output-dir "$OUT_DIR"
)
KV_CMD=(
  "$PYTHON_BIN" "$REPO_ROOT/ae/bench_e3_kv_migration.py"
  --output "$OUT_DIR/kv_migration.json"
)
if [[ "$DRY_RUN" -eq 1 ]]; then
  CMD+=(--dry-run)
  KV_CMD+=(--dry-run)
fi

echo "[E3] Running Elastic Hybrid Pool (EHP) benchmark (dry_run=${DRY_RUN})..."
"${CMD[@]}"

echo "[E3] Running KV-cache TP-resharding migration vs. recomputation microbenchmark (dry_run=${DRY_RUN})..."
"${KV_CMD[@]}"

echo "[E3] Generating Table 3, Fig. 10(a), and Fig. 12 outputs..."
PLOT_ARGS=(
  --input "$OUT_DIR/ehp_summary.json"
  --kv-json "$OUT_DIR/kv_migration.json"
  --output-dir "$OUT_DIR"
)
if "$PLOT_PYTHON_BIN" -c "import matplotlib" >/dev/null 2>&1; then
  "$PLOT_PYTHON_BIN" "$REPO_ROOT/ae/plot_e3_elastic_overhead.py" "${PLOT_ARGS[@]}"
elif command -v python3 >/dev/null 2>&1 && python3 -c "import matplotlib" >/dev/null 2>&1; then
  python3 "$REPO_ROOT/ae/plot_e3_elastic_overhead.py" "${PLOT_ARGS[@]}"
else
  "$PYTHON_BIN" "$REPO_ROOT/ae/plot_e3_elastic_overhead.py" "${PLOT_ARGS[@]}" --no-plot
fi

echo "[PASS] E3 finished. Outputs in $OUT_DIR"

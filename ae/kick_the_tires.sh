#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
source "$REPO_ROOT/ae/_env.sh"

PYTHON_BIN="${PYTHON_BIN:-python3}"
WITH_DRY_RUNS=0
OUT_DIR="${OUT_DIR:-$REPO_ROOT/ae/outputs/kick_the_tires}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --python)
      PYTHON_BIN="$2"
      shift 2
      ;;
    --with-dry-runs)
      WITH_DRY_RUNS=1
      shift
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

mkdir -p "$OUT_DIR"

echo "============================================================"
echo " Monza NSDI '27 AE — Kick-the-Tires Verification"
echo "============================================================"
echo "[1/4] Checking environment & hardware visibility..."
"$PYTHON_BIN" -c '
import sys, torch
print("Python:", sys.version.split()[0])
print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
try:
    import matplotlib
    print("Matplotlib:", matplotlib.__version__)
except Exception:
    print("Matplotlib: not installed in main python (pass --plot-python if plotting from separate python)")
if torch.cuda.is_available():
    print("GPU count:", torch.cuda.device_count(), "| Device 0:", torch.cuda.get_device_name(0))
'
if command -v ibv_devices >/dev/null 2>&1; then
  ibv_devices || true
else
  echo "ibv_devices not found (RDMA hardware optional for CPU/single-node kick-the-tires)"
fi

echo ""
echo "[2/4] Running CPU unit & integration test suite (scripts/test_cpu_ci.sh)..."
mkdir -p "$REPO_ROOT/reports"
CUDA_VISIBLE_DEVICES="" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$PYTHON_BIN" -m pytest -q --strict-markers -o cache_dir=/tmp/monza_pytest_cache tests/

echo ""
echo "[3/4] Running Tier 1 0-GPU analytic scheduling replay (Table 2 / Fig. 8 smoke)..."
"$PYTHON_BIN" "$REPO_ROOT/repro/tier1_zero_gpu_replay/run_replay.py" \
  --eval-mode analytic \
  --output "$OUT_DIR/tier1_analytic.json"

if [[ "$WITH_DRY_RUNS" -eq 1 ]]; then
  echo ""
  echo "[4/4] Running dry-run checks for E2, E3, and E4..."
  PYTHON_BIN="$PYTHON_BIN" bash "$REPO_ROOT/ae/run_e2_planner_ce.sh" --output-dir "$OUT_DIR/e2"
  PYTHON_BIN="$PYTHON_BIN" bash "$REPO_ROOT/ae/run_e3_elastic_overhead.sh" --dry-run --output-dir "$OUT_DIR/e3"
  PYTHON_BIN="$PYTHON_BIN" bash "$REPO_ROOT/ae/run_e4_ablation_e2e.sh" --mode 8gpu-grp --dry-run --output-dir "$OUT_DIR/e4"
else
  echo ""
  echo "[4/4] Skipping optional dry-runs (pass --with-dry-runs to include E2/E3/E4 dry-runs)."
fi

echo ""
echo "[PASS] Monza Kick-the-Tires completed successfully."
echo "Outputs written to: $OUT_DIR"

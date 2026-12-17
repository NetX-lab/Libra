#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
source "$REPO_ROOT/ae/_env.sh"

PYTHON_BIN="${PYTHON_BIN:-python3}"
PLOT_PYTHON_BIN="${PLOT_PYTHON_BIN:-$PYTHON_BIN}"
EVAL_MODE="${EVAL_MODE:-vllm}"
MODEL="${MODEL:-$MONZA_DEFAULT_MODEL_14B}"
TOKENIZER="${TOKENIZER:-$MODEL}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
TP_LAYOUT="${TP_LAYOUT:-1,1,2,4}"
POLICIES="${POLICIES:-round_robin least_connections length_aware la_mlfq cmlfq_cost}"
HARDWARE="${HARDWARE:-}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/ae/outputs/e1}"
SKIP_GRP=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --python) PYTHON_BIN="$2"; shift 2 ;;
    --plot-python) PLOT_PYTHON_BIN="$2"; shift 2 ;;
    --eval-mode) EVAL_MODE="$2"; shift 2 ;;
    --model) MODEL="$2"; TOKENIZER="$2"; shift 2 ;;
    --tokenizer) TOKENIZER="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --tp-layout) TP_LAYOUT="$2"; shift 2 ;;
    --policies) POLICIES="$2"; shift 2 ;;
    --hardware) HARDWARE="$2"; shift 2 ;;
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
OUT_JSON="$OUT_DIR/e1_routing_results.json"

read -r -a POLICY_ARR <<< "$POLICIES"

CMD=(
  "$PYTHON_BIN" "$REPO_ROOT/repro/tier1_zero_gpu_replay/run_replay.py"
  --eval-mode "$EVAL_MODE"
  --policies "${POLICY_ARR[@]}"
  --tp-layout "$TP_LAYOUT"
  --hardware "$HARDWARE"
  --output "$OUT_JSON"
)

if [[ "$EVAL_MODE" == "vllm" ]]; then
  CMD+=(
    --launch-vllm
    --vllm-gpus "$GPUS"
    --vllm-base-port "${VLLM_BASE_PORT:-18900}"
    --vllm-model "$MODEL"
    --vllm-tokenizer "$TOKENIZER"
  )
  if [[ "$SKIP_GRP" -eq 1 ]]; then
    CMD+=(--skip-grp)
  fi
fi

echo "[E1] Running Tier 1 routing benchmark (eval_mode=${EVAL_MODE}, tp_layout=${TP_LAYOUT}, policies=${POLICIES})..."
"${CMD[@]}"

echo "[E1] Generating Table 2 & Fig. 8 plots..."
if "$PLOT_PYTHON_BIN" -c "import matplotlib" >/dev/null 2>&1; then
  "$PLOT_PYTHON_BIN" "$REPO_ROOT/ae/plot_e1_routing.py" --input "$OUT_JSON" --output-dir "$OUT_DIR"
elif command -v python3 >/dev/null 2>&1 && python3 -c "import matplotlib" >/dev/null 2>&1; then
  python3 "$REPO_ROOT/ae/plot_e1_routing.py" --input "$OUT_JSON" --output-dir "$OUT_DIR"
else
  "$PYTHON_BIN" "$REPO_ROOT/ae/plot_e1_routing.py" --input "$OUT_JSON" --output-dir "$OUT_DIR" --no-plot
fi

echo "[PASS] E1 finished. Outputs in $OUT_DIR"

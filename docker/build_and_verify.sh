#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE_TAG="${IMAGE_TAG:-monza-nsdi27-ae:latest}"
VERIFY_ONLY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tag)
      IMAGE_TAG="$2"
      shift 2
      ;;
    --verify-only)
      VERIFY_ONLY=1
      shift
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

if [[ "$VERIFY_ONLY" -eq 0 ]]; then
  echo "[docker] Building image ${IMAGE_TAG} from ${REPO_ROOT}..."
  docker build -t "${IMAGE_TAG}" -f "${REPO_ROOT}/docker/Dockerfile" "${REPO_ROOT}"
fi

GPU_FLAGS=()
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_FLAGS=(--gpus all)
fi

echo "[docker] Running container verification (imports + CPU CI)..."
docker run --rm "${GPU_FLAGS[@]}" "${IMAGE_TAG}" bash -lc '
  python -c "import torch, vllm, transformers, megatron.core, matplotlib; print(\"torch:\", torch.__version__, \"cuda:\", torch.cuda.is_available(), \"vllm:\", vllm.__version__)"
  bash scripts/test_cpu_ci.sh
'
echo "[docker] Verification passed for ${IMAGE_TAG}"

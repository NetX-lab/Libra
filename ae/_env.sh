#!/usr/bin/env bash
# Ensure RL_Framework package alias resolves even when checkout dir is named Monza/
if [ -n "${BASH_VERSION:-}" ]; then
  _AE_SRC="${BASH_SOURCE[0]}"
elif [ -n "${ZSH_VERSION:-}" ]; then
  eval '_AE_SRC="${(%):-%N}"'
else
  _AE_SRC="$0"
fi
_AE_REPO_ROOT="$(cd "$(dirname "$_AE_SRC")/.." && pwd)"
mkdir -p "$_AE_REPO_ROOT/build/pypkg"
if [ ! -L "$_AE_REPO_ROOT/build/pypkg/RL_Framework" ] || [ "$(readlink "$_AE_REPO_ROOT/build/pypkg/RL_Framework")" != "$_AE_REPO_ROOT" ]; then
  ln -sfn "$_AE_REPO_ROOT" "$_AE_REPO_ROOT/build/pypkg/RL_Framework"
fi
export PYTHONPATH="$_AE_REPO_ROOT/build/pypkg:$_AE_REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-0}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
export VLLM_USE_V1="${VLLM_USE_V1:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

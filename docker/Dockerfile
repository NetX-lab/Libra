# NSDI '27 Artifact Evaluation Container for Monza
# Target environment: CUDA 12.6+ / PyTorch 2.7.0 / vLLM 0.9.2 / Megatron-Core 0.14.0
ARG BASE_IMAGE=nvidia/cuda:12.6.3-cudnn-devel-ubuntu22.04
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    CUDA_DEVICE_ORDER=PCI_BUS_ID \
    NCCL_CUMEM_ENABLE=0 \
    VLLM_WORKER_MULTIPROC_METHOD=spawn \
    VLLM_USE_V1=1 \
    TOKENIZERS_PARALLELISM=false

# System, RDMA/IBverbs, and build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-dev \
    python3.11-venv \
    python3-pip \
    git \
    curl \
    wget \
    patch \
    build-essential \
    cmake \
    ninja-build \
    pkg-config \
    libibverbs-dev \
    librdmacm-dev \
    rdma-core \
    infiniband-diags \
    ibverbs-utils \
    openssh-client \
    openssh-server \
    && rm -rf /var/lib/apt/lists/*

RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1 && \
    update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1 && \
    python -m pip install --upgrade pip setuptools wheel

WORKDIR /workspace/Monza

# Copy dependency manifests first for layer caching
COPY requirements.txt requirements-ci.txt requirements-megatron.txt pyproject.toml ./

# Install core Python stack matching paper evaluation (Section 6)
RUN pip install --no-cache-dir \
    "torch==2.7.0" \
    "torchaudio==2.7.0" \
    "torchvision==0.22.0" \
    --index-url https://download.pytorch.org/whl/cu126 && \
    pip install --no-cache-dir -r requirements.txt

# Copy repository source
COPY . /workspace/Monza

# Install Monza in editable mode without re-resolving pinned torch/vllm wheels
RUN pip install --no-cache-dir --no-deps -e . && \
    mkdir -p /workspace/Monza/build/pypkg && \
    ln -sfn /workspace/Monza /workspace/Monza/build/pypkg/RL_Framework

# Apply Megatron-Core deferred DDP grad allocation patch if applicable
RUN python - <<'PY'
import pathlib, subprocess, importlib.util
spec = importlib.util.find_spec("megatron.core")
patch_file = pathlib.Path("/workspace/Monza/patches/mcore-defer-ddp-grad-allocation.patch")
if spec and spec.origin and patch_file.exists():
    mcore_root = pathlib.Path(spec.origin).resolve().parents[2]
    res = subprocess.run(
        ["patch", "-p1", "--forward", "--dry-run", "-i", str(patch_file)],
        cwd=mcore_root,
        capture_output=True,
        text=True,
    )
    if res.returncode == 0:
        subprocess.run(["patch", "-p1", "--forward", "-i", str(patch_file)], cwd=mcore_root, check=True)
        print("Applied Megatron-Core patch successfully.")
    else:
        print("Megatron-Core patch already applied or skipped:", res.stdout.strip())
PY

# Pre-build native RDMA verbs & 2-SM decoupled ring host/CUDA shared objects
RUN mkdir -p /workspace/Monza/build && \
    gcc -O3 -fPIC -shared -o /workspace/Monza/build/libra_ibverbs.so \
        /workspace/Monza/infra/elastic/csrc/libra_ibverbs.c -libverbs -lpthread && \
    g++ -O3 -std=c++17 -fPIC -shared -o /workspace/Monza/build/decoupled_ring_host.so \
        /workspace/Monza/infra/elastic/csrc/decoupled_ring_host.cpp -lpthread && \
    nvcc -O3 -std=c++17 -Xcompiler -fPIC -shared \
        -gencode arch=compute_80,code=sm_80 \
        -gencode arch=compute_90,code=sm_90 \
        -o /workspace/Monza/build/decoupled_ring_kernel.so \
        /workspace/Monza/infra/elastic/csrc/decoupled_ring_kernel.cu -lcudart

ENV PYTHONPATH=/workspace/Monza/build/pypkg:/workspace/Monza:/workspace

CMD ["/bin/bash"]

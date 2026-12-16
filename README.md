# Monza — NSDI '27 Artifact Evaluation

This repository hosts **Monza**, an adaptive runtime for disaggregated, asynchronous agentic RL post-training.

We provide a turnkey Artifact Evaluation suite under [`ae/`](ae/README.md) targeting the **Artifacts Available** and **Artifacts Functional** badges, featuring container definitions (`docker/Dockerfile`, `docker/apptainer.def`), a ~3-minute kick-the-tires smoke check (`bash ae/kick_the_tires.sh`), and a **~38-minute (`< 1 hour`) single-node `8× NVIDIA H200 (141GB)` live functional verification suite** (`bash ae/run_all.sh`) exercising all core components (`E1`–`E4`) and generating all figures and tables.

## Quick Start

```bash
# 1. Environment & Kick-the-Tires (~2–3 mins on CPU or GPU)
bash ae/kick_the_tires.sh

# 2. Dry-run all AE pipelines & figure generation without GPUs (~2 mins)
bash ae/run_all.sh --dry-run

# 3. Full live 8× H200 functional verification suite (~38 mins, < 1 hour)
bash ae/run_all.sh --model /path/to/Qwen3-14B --small-model /path/to/Qwen3-4B --gpus 0,1,2,3,4,5,6,7
```

See [the AE Guide](ae/README.md) and [Reproduction Suite](repro/README.md) for detailed instructions and outputs.

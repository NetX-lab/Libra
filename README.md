<h1 align="center">Libra</h1>

<h3 align="center">Efficient Resource Management for Agentic RL Post-Training</h3>

<p align="center">
  A resource-aware systems framework for disaggregated, asynchronous
  post-training of agentic language models.
</p>

<p align="center">
  <a href="#documentation">
    <img alt="Documentation" src="https://img.shields.io/badge/Docs-Guides-2563EB?style=for-the-badge&logo=readthedocs&logoColor=white">
  </a>
  <a href="https://arxiv.org/abs/2606.03077">
    <img alt="Paper" src="https://img.shields.io/badge/Paper-PDF-B31B1B?style=for-the-badge&logo=adobeacrobatreader&logoColor=white">
  </a>
  <a href="./LICENSE">
    <img alt="MIT License" src="https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge">
  </a>
  <a href="https://github.com/NetX-lab/Libra/stargazers">
    <img alt="GitHub Stars" src="https://img.shields.io/github/stars/NetX-lab/Libra?style=for-the-badge&logo=github&label=Stars">
  </a>
</p>

<p align="center">
  <a href="#latest-news">Latest News</a> ·
  <a href="#features">Features</a> ·
  <a href="#system-overview">Architecture</a> ·
  <a href="#evaluation-highlights">Evaluation</a> ·
  <a href="#installation">Installation</a> ·
  <a href="docs/manual.md">Manual</a> ·
  <a href="#citation">Citation</a>
</p>

Libra coordinates training and rollout clusters, routes requests across
heterogeneous vLLM workers, and adapts resource allocation as workload pressure
changes during training. Across three agentic RL benchmarks on both GPU and NPU
clusters, Libra delivers up to **4.2x higher throughput** and **2.7x faster
reward convergence**.

This repository accompanies the paper **"Libra: Efficient Resource Management
for Agentic RL Post-Training"**. Read the [paper](https://arxiv.org/abs/2606.03077) for the full design.

## Latest News

- **2026-09-16** -- arXiv v3 adds GPU and NPU evaluation, causality-guided
  scheduling, and non-blocking elastic coordination.
- **2026-08-11** -- The `NPU_Support` branch added NPU support for all core
  functionalities.
- **2026-08-03** -- Libra was officially open sourced.

## System Overview

![Libra overview](docs/assets/libra-overview.png)

Libra splits RL post-training into a core training pool, a core rollout pool,
and an elastic hybrid pool. The Global Resource Planner chooses how many GPUs
belong to training and rollout, then jointly selects the training parallelism
(TP/EP/PP/DP) and heterogeneous rollout TP buckets. The Causality-Guided Bucket
Scheduler uses tool-return states to estimate residual sequence length and route
requests to suitable buckets. Elastic execution moves complete data-parallel
replicas between rollout and training through decoupled communication domains
and a non-blocking RDMA joining protocol, keeping the core training topology
stable.

## Repository Layout

```text
RL_Framework/
├── config.py                         # Dataclass configuration loader
├── trainer/async_rl_trainer.py       # Asynchronous GRPO training loop
├── engine/                           # vLLM, FSDP, and Megatron adapters
├── infra/
│   ├── cost_model/                   # Cost evaluator and global planner
│   ├── elastic/                      # Hybrid pool, runtime executor, IPC
│   ├── execution/                    # Async runner and batch dispatcher
│   ├── observability/                # Runtime history collection
│   ├── scheduling/                   # C-MLFQ and baseline schedulers
│   └── sync/                         # Staleness and weight synchronization
├── workflow/                         # Agentic workload implementations
├── env/                              # Tools, prompts, graders, and rewards
├── configs/                          # Hardware, model, and experiment configs
├── examples/                         # Training entrypoints and validation examples
├── scripts/                          # Local and Slurm launchers
├── data/                             # Dataset preparation utilities
└── tests/                            # Unit and integration tests
```


## Features

- **Global Resource Planner (GRP).** Searches training and rollout allocations
  under a fixed GPU budget, including training TP/PP/DP choices and rollout TP
  bucket layouts.
- **Online dynamic replanning.** Periodically consumes runtime history and queue
  pressure, evaluates candidate allocations, and applies a new plan only when
  the expected benefit exceeds the configured transition cost.
- **Causality-Guided Bucket Scheduler.** Maintains a causality-aware prefix tree
  over tool type, payload size, and execution status. It uses the resulting
  residual-length distribution to route or migrate requests across TP buckets
  without a separately trained length predictor.
- **Heterogeneous rollout cluster.** Runs multiple OpenAI-compatible vLLM
  instances with different tensor-parallel degrees, such as TP-1, TP-2, TP-4,
  and TP-8 buckets.
- **Elastic Hybrid Pool.** Moves complete data-parallel replicas between rollout
  and training without changing the fixed core training topology.
- **Decoupled communication domains.** Keeps core training collectives separate
  from elastic hybrid-worker gradient exchange, so dynamic training-side
  changes do not perturb Megatron-Core or FSDP process groups.
- **Two-tier reconfiguration.** Handles transient imbalance by switching hybrid
  workers between roles, while persistent workload shifts trigger planned core
  pool repartitioning during pipeline slack windows.
- **Megatron-Core training backend.** Supports tensor parallelism, distributed
  optimizer, sharded checkpoint metadata, precision-aware optimizer settings,
  and CPU optimizer offload for large models.
- **Async GRPO pipeline.** Decouples rollout and training, tracks policy
  versions, bounds off-policyness, and can recompute log probabilities before
  policy updates.
- **Agentic workloads.** Includes workflows and rewards for R2E-Gym,
  Search-R1, DAPO-Math-17K, GSM8K, and code-agent style experiments.
- **Observability.** Records history, runtime planner decisions, throughput,
  rewards, scheduler prefix trees, rollout manifests, and reconfiguration events.

## Evaluation Highlights

The updated paper evaluates Libra with Qwen3-14B and Qwen3-30B-A3B on
Search-R1, R2E-Gym, and DAPO-Math-17K:

- **48x NVIDIA A800-SXM4-80GB GPUs:** 4.2x peak throughput improvement and up
  to 2.73x faster end-to-end reward convergence.
- **160x Ascend 910B3 NPUs:** 18%-37% higher throughput than DynaRL and up to
  2.26x faster end-to-end reward convergence.
- **Online causality-aware routing:** reacts to tool payloads and failures at
  runtime, avoiding repeated threshold-based migrations as trajectories grow.

## Documentation

| Guide | What it covers |
| --- | --- |
| [Cluster manual](docs/manual.md) | End-to-end configuration and launch workflow |
| [Data preparation](docs/data_preparation.md) | R2E-Gym, Search-R1, and DAPO-Math datasets |
| [Configuration reference](docs/configuration_reference.md) | Core, Megatron-Core, planner, and elastic options |
| [Observability](docs/observability.md) | Logs, manifests, planner decisions, and runtime history |
| [Environment setup](docs/env_creation.md) | Base software environment and dependencies |
| [Compute-node setup](docs/env_creation_compute_node.md) | Environment preparation on cluster compute nodes |
| [Multi-node Slurm guide](docs/slurm_multi_node_guide.md) | Distributed launch configuration and operational notes |
| [Megatron-Core backend](docs/megatron_core_backend.md) | Backend architecture, configuration, and stability guidance |
| [Runtime history collection](docs/history_data_collection.md) | Metrics and history data used by the online planner |
> Libra is a research artifact. The supplied launchers target multi-node NVIDIA
> GPU clusters. Paths, partitions, node names, network devices, container
> runtimes, and model locations should be adapted to your own cluster.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e .
```

If your platform has a compatible vLLM wheel, you can simplify installation by
using that wheel instead of a source build. On clusters, install inside the same
environment that Slurm jobs will activate.

## Qwen3-14B elastic R2E run on 16 GPUs

This example runs 100 updates with the corrected learner and the training settings from job 1938329. A group contains four responses, and each update consumes 96 responses. The Core uses four GPUs with tensor parallelism of four. The other three four-GPU nodes start with the observed rollout layout (one TP4, two TP2 and four TP1 services). The scheduler can lend GPUs to a four-GPU Hybrid replica during training. [Experiment configuration](configs/r2e_qwen3_14b_16gpu.yaml)

Use a shared checkout, a shared GPU Python environment with Megatron-Core and vLLM, and a local copy of Qwen3-14B accessible on all four nodes. Prepare the task index from the directory containing the 13 R2E-Gym V1 Parquet shards. The example uses seed 42 to choose 800 training tasks and a separate held-out cohort. It scores the same 20 held-out tasks before training and every 20 updates. [R2E-Gym V1 dataset](https://huggingface.co/datasets/R2E-Gym/R2E-Gym-V1)

```bash
python data/prepare_r2e_gym.py /shared/data/R2E-Gym-V1/data
sbatch scripts/submit_r2e_qwen3_14b_16gpu.slurm \
  --source "$PWD" --model /shared/models/Qwen3-14B \
  --tasks /shared/data/R2E-Gym-V1/data/index.jsonl \
  --run-dir /shared/runs/r2e-14b-001
```

Use a new run directory visible to every node. It contains `planned.yaml` with the physical layout, `train.log`, and `logs/eval/heldout-step-*.json` with per-task rewards and their mean. The original job used an earlier gradient implementation and its own frozen task split.

To use the TP4 waterlevel policy, launch the same Slurm wrapper with the alternate configuration and a fresh run directory.

```bash
sbatch scripts/submit_r2e_qwen3_14b_16gpu.slurm \
  --source "$PWD" --model /shared/models/Qwen3-14B \
  --tasks /shared/data/R2E-Gym-V1/data/index.jsonl \
  --run-dir /shared/runs/r2e-14b-waterlevel-001 \
  --config "$PWD/configs/r2e_qwen3_14b_16gpu_tp4_waterlevel.yaml"
```

With this preset the scheduler withdraws the four-GPU service `rollout-0` when at most 80 trajectories remain unfinished in the current update. The six remaining services admit up to 80 concurrent trajectories as existing work drains. A Hybrid replica prepared on CPU loads the Core revision over NCCL, claims complete groups and sends gradients back over NCCL. The Core applies one optimizer update across all 96 responses.

After the update, the scheduler retains the Hybrid when at most 80 trajectories remain unfinished in the next batch. Otherwise it returns the service before publication. After every target confirms installation, the dispatcher reopens generation. The Core can train ready groups during the preceding publication and waits for confirmation before its next optimizer update. The last update returns the service and waits for all seven targets. This preset disables held-out evaluation and writes step receipts under the run directory's `phases/`.

For the 100-update run with two Hybrid replicas, use the [Qwen3-14B waterlevel example](examples/r2e_qwen3_14b_waterlevel/README.md). It includes the public task-index preparation script, measured startup lengths, four-node Slurm commands, per-update reference results and a completed-run checker.

## Testing

Run CPU-friendly tests first:

```bash
pytest -q \
  tests/test_cmlfq_scheduler.py \
  tests/test_preflight_planner.py \
  tests/test_global_resource_planner_simulators.py \
  tests/test_grpo_grouping.py \
  tests/test_runtime_elastic_executor.py
```

GPU, distributed, native-RDMA, and end-to-end tests are environment dependent.
See the production Slurm launchers under `scripts/` and the distributed or
elastic test suites under `tests/`.


## Citation

If Libra is useful in your research, please cite:

```bibtex
@misc{chen2026libraefficientresourcemanagement,
      title={Libra: Efficient Resource Management for Agentic RL Post-Training},
      author={Kaiwen Chen and Xin Tan and Jingzong Li and Zhi Zhou and Cen Li and
              Jiang Liu and Jie Meng and Jiazhi Jiang and Hong Xu},
      year={2026},
      eprint={2606.03077},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2606.03077},
}
```
## Contact
If you have any questions or feedback, please email Kaiwen Chen (kwchen@link.cuhk.edu.hk).

## Acknowledgements

We gratefully acknowledge Huawei's 2012 Laboratories for their collaboration
and support.

Libra builds on ideas and components from the broader open-source RL and
distributed-systems ecosystem, including verl, vLLM, Megatron-LM, AReaL, Sailor,
and Vidur. Please cite the corresponding projects when using those components.

## License

Libra is released under the [MIT License](LICENSE).

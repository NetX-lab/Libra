# Tier 2 — 8-GPU & 4-GPU Heterogeneous Closed-Loop RL & Google Colab Quickstart

Tier 2 provides **Slurm-free** real-GPU **end-to-end closed-loop RL** entry points (`AsyncRLTrainer` + `FSDPTrainEngine` + `DAPOMathWorkflow` + supervised `vllm_hot_reload_api_server.py` with confirmed in-place weight reloads):

1. **Mode 1 — 3-Tier Heterogeneous Closed Loop (`TP=[1, 2, 4]`)**: Real end-to-end GRPO closed-loop training across three heterogeneous serving tiers (`TP=1`, `TP=2`, `TP=4`) with confirmed in-place vLLM weight reloads — supporting both a **single-node 8-GPU `Qwen3-4B` quickstart (`1 Train + 7 Rollout`)** and the **long-tail `Qwen3-32B` 5-policy benchmark (`4 FSDP Train + 7 Rollout`, `gpu_memory_utilization=0.80`, `max_model_len=40,960`, `max_num_seqs=48`)**.
2. **Mode 2 — 2-Tier Heterogeneous Closed Loop (`TP=[1, 2]`)**: Smaller 2-tier heterogeneous closed-loop setup (`1 Train + 3 Rollout` on 4 GPUs for `Qwen3-4B`, or `4 FSDP Train + 3 Rollout` on a single 8-GPU node for `Qwen3-32B`).
3. **Mode 3 — Google Colab 1-GPU Co-Located Startup**: Single-GPU closed-loop verification with automatic VRAM/SM tier detection (`T4 16GB`, `L4 24GB`, `A100 40GB`, `A100 80GB`).

> Looking for zero-GPU analytic or pure rollout replay (`repro/tier1_zero_gpu_replay/`)? See [../tier1_zero_gpu_replay/README.md](../tier1_zero_gpu_replay/README.md). Below, Tier 2 covers real-GPU end-to-end closed-loop RL (including the `Qwen3-32B` 5-policy long-tail suite) plus the 8-GPU **GRP** and **EHP** system benchmarks.

---

## Mode 1: 3-Tier Heterogeneous Closed Loop (`TP=[1, 2, 4]`)

Mode 1 runs end-to-end closed-loop RL across three heterogeneous serving tiers (`TP=1` + `TP=2` + `TP=4` = `7` Rollout GPUs) with supervised in-place weight reloads (`rollout_weight_reload_method=inplace`), supporting all 5 rollout scheduling policies (`round_robin`, `least_connections`, `la_mlfq`, `cmlfq`, `cmlfq_cost`).

### 1A. Single-Node 8-GPU Quickstart (`--preset qwen3-4b`, default)

Runs `1 × FSDPTrainEngine` on GPU `0` + `TP=1` on GPU `1` + `TP=2` on GPUs `2,3` + `TP=4` on GPUs `4..7` (`bfloat16`, `batch_size=16`, `micro_batch_size=1`, `max_model_len=6144`):

```bash
# Dry-run: validate topology, CostModel profile, seeded trees, and commands without GPUs
python3 repro/tier2_four_gpu_closed_loop/launch_4gpu.py \
  --mode 8gpu \
  --policy all \
  --gpus 0,1,2,3,4,5,6,7 \
  --dry-run

# End-to-end real-GPU closed-loop RL run on 8x H20-3e
bash repro/tier2_four_gpu_closed_loop/run_8gpu.sh \
  --gpus 0,1,2,3,4,5,6,7 \
  --model Qwen/Qwen3-4B \
  --output-dir ./logs/tier2_8gpu
```

### 1B. Native `Qwen3-32B` Long-Tail 5-Policy Closed Loop (`--preset qwen3-32b-longtail`)

Evaluates native **`Qwen3-32B`** (`61.03 GiB` BF16 weights, 64 layers, GQA `64/8`) with **4-GPU full-parameter FSDP training** (centralized rank-0 rollout scheduling) + **7-GPU 3-tier vLLM V1 serving (`TP=1`, `TP=2`, `TP=4`)** at standard **`gpu_memory_utilization = 0.80`**, **`max_model_len = 40,960`**, and uniform **`max_num_seqs = 48`** (CUDA Graphs + Prefix Caching enabled):

- **Natural vLLM V1 KV Capacities at `gpu_memory_utilization = 0.80` (`max_model_len = 40,960`)**:
  - `TP=1` (1 × H20-3e): **`~201,000` KV tokens** (`4.91x` full-length concurrency — natural head-of-line blocking tier)
  - `TP=2` (2 × H20-3e): **`~646,000` KV tokens** (`15.78x` concurrency)
  - `TP=4` (4 × H20-3e): **`~1,538,000` KV tokens** (`37.57x` concurrency)
- **Long-Tail Multi-Turn Workload**: `6 steps × 16 = 96` trajectories (`31.25%` 4-turn `>15k–22k` token `<think>` reasoning rollouts [`18.75%` `long_unambig` + `12.5%` bimodal `long_cascading`], `18.75%` `~5.1k` `medium`, `50%` short; `~761k–764k` generated reasoning tokens per policy run; `sync_interval = 2`, `3` confirmed in-place weight reloads).

```bash
# CPU dry-run: materialize 5-policy configs, long-tail JSONL dataset, and seeded causal trees
python3 repro/tier2_four_gpu_closed_loop/launch_4gpu.py \
  --mode 8gpu \
  --preset qwen3-32b-longtail \
  --policy all \
  --dry-run \
  --output-dir /tmp/tier2_qwen3_32b_dry

# 2-Node execution (4 FSDP Train GPUs on Node 0 + 7 Rollout GPUs [TP=1, 2, 4] on Node 1, shared output-dir):
# On Rollout Node (Node 1):
bash repro/tier2_four_gpu_closed_loop/run_8gpu.sh \
  --preset qwen3-32b-longtail \
  --launch-role rollout-only \
  --rollout-bind-host 0.0.0.0 \
  --gpus 0,1,2,3,4,5,6 \
  --policy all \
  --model /path/to/Qwen3-32B \
  --output-dir /shared/logs/tier2_qwen3_32b

# On Train Node (Node 0):
bash repro/tier2_four_gpu_closed_loop/run_8gpu.sh \
  --preset qwen3-32b-longtail \
  --launch-role train-only \
  --rollout-host <NODE1_IP> \
  --train-gpus 0,1,2,3 \
  --policy all \
  --model /path/to/Qwen3-32B \
  --output-dir /shared/logs/tier2_qwen3_32b
```

#### Verified `Qwen3-32B` Mode 1 Results on `NVIDIA H20-3e` (`4 FSDP Train + 7 Rollout [TP=1, 2, 4]`)

| Rank | Policy | Closed-Loop `loop_s` | Pure Rollout `rollout_s` | 4-GPU FSDP `train_s` | Weight Sync `sync_s` | Throughput (`tok/s`) | Generated Tokens | Max Episode (tok) | TP Migrations | Route Counts (`TP=1 / 2 / 4`) |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **1** | **`cmlfq_cost`** | **`3283.61 s`** | **`1686.11 s`** (`1.56x`) | `1405.25 s` | `192.16 s` | **`231.8`** | `761,100` | `22,042` | **`89`** | `97 / 22 / 127` |
| **2** | **`cmlfq`** | **`3415.84 s`** | **`1772.30 s`** (`1.48x`) | `1407.48 s` | `233.07 s` | **`222.9`** | `761,558` | `22,052` | **`68`** | `128 / 18 / 100` |
| **3** | `la_mlfq` | `3675.58 s` | `2069.39 s` (`1.27x`) | `1402.50 s` | `203.59 s` | `207.8` | `763,804` | `22,044` | `0` | `186 / 0 / 60` |
| **4** | `least_connections` | `4055.96 s` | `2476.72 s` (`1.06x`) | `1406.29 s` | `172.86 s` | `188.2` | `763,209` | `22,056` | `0` | `72 / 82 / 92` |
| **5** | `round_robin` | `4226.37 s` | `2623.01 s` (`1.00x`) | `1400.63 s` | `202.67 s` | `180.4` | `762,518` | `22,032` | `0` | `82 / 82 / 82` |

---

## Mode 2: 4-GPU Heterogeneous Closed Loop (No Slurm Required)

Runs 1 FSDP trainer on GPU 0 and 2 heterogeneous vLLM rollout instances on GPUs `1` (`TP=1`) and `2,3` (`TP=2`):

```bash
# Single policy run (default: cmlfq_cost on DAPO-Math mini + Qwen3-4B)
bash repro/tier2_four_gpu_closed_loop/run_4gpu.sh \
  --model Qwen/Qwen3-4B \
  --gpus 0,1,2,3

# Full policy sweep across round_robin, least_connections, and cmlfq_cost
bash repro/tier2_four_gpu_closed_loop/run_4gpu.sh \
  --model Qwen/Qwen3-4B \
  --policy all \
  --gpus 0,1,2,3 \
  --output-dir ./logs/tier2_ab

# Example: single-node 8x H20 Qwen3-32B 2-tier long-tail run (4 FSDP Train GPUs 0..3 + TP=[1,2] on GPUs 4..6)
bash repro/tier2_four_gpu_closed_loop/run_4gpu.sh \
  --preset qwen3-32b-longtail \
  --gpus 0,1,2,3,4,5,6 \
  --policy all \
  --model /path/to/Qwen3-32B \
  --output-dir ./logs/tier2_h20_qwen3_32b_2tier
```

Validate configs and inspect exact commands without starting GPUs:

```bash
python3 repro/tier2_four_gpu_closed_loop/launch_4gpu.py --dry-run
```

---

## Mode 3: Google Colab 1-GPU Co-Located Startup

Open [colab_quickstart.ipynb](colab_quickstart.ipynb) directly in Google Colab:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NetX-lab/Libra/blob/main/repro/tier2_four_gpu_closed_loop/colab_quickstart.ipynb)

Or launch locally on any single GPU (`T4` / `L4` / `A100` / `RTX`):

```bash
python3 repro/tier2_four_gpu_closed_loop/launch_4gpu.py \
  --mode colab-1gpu \
  --colab-tier auto \
  --steps 4
```

### Automatic Colab Presets (`--colab-tier auto`)

| Preset | Trigger Condition | Model | vLLM / FSDP Dtype | KV Utilization | `max_model_len` |
| :--- | :--- | :--- | :--- | :---: | :---: |
| `t4` | `SM < 8.0` or `< 20 GiB` | `Qwen/Qwen2.5-0.5B-Instruct` | `half` / `float32` | `0.30` | `1024` |
| `l4` | `>= 20 GiB` (`SM >= 8.0`) | `Qwen/Qwen2.5-1.5B-Instruct` | `bfloat16` / `bfloat16` | `0.35` | `1536` |
| `a100-40g` | `>= 36 GiB` (`SM >= 8.0`) | `Qwen/Qwen3-1.7B` | `bfloat16` / `bfloat16` | `0.38` | `2048` |
| `a100-80g` | `>= 70 GiB` (`SM >= 8.0`) | `Qwen/Qwen3-4B` | `bfloat16` / `bfloat16` | `0.38` | `2048` |

> Why `float32` FSDP on T4? T4 (`sm_75`) lacks hardware `bfloat16` Tensor Cores. `engine/train_engine.py` reads `FSDP_DTYPE` (`auto` falls back to `float32` when `not torch.cuda.is_bf16_supported()`), while vLLM runs in `half`.

---

## GRP (Global Resource Planner) 8-GPU Benchmark

Evaluates `PreflightPlanner` / `TwoLevelNestedOptimizer` configuration selection and closed-loop multi-GPU allocation efficiency on `8 × NVIDIA H20-3e` (`Qwen/Qwen3-4B`, `4 steps × 16 trajectories`, `n_samples=2`, `max_new_tokens=1792`, `sync_interval=4`, `inplace` weight reload):

- **Phase 1 (Cost-Model Preflight Planning)**: Evaluates 8-GPU allocations against skewed DAPO length quartiles (`prompt=512`, `response=[128, 384, 1536, 4096]`). `PreflightPlanner` explores candidate training/rollout partitions in `15.0 ms` and selects **`1 Train (DP=1, GPU 0) + 7 Rollout (TP=[4, 2, 1], GPUs 1–7)`** (`-56.21%` predicted step time vs. fixed `4/4 TP=1`).
- **Phase 2 (Real `vLLM + FSDP` Closed-Loop Execution on `8 × H20-3e`)**:

| Allocation | Train GPUs (Active / Reserved) | Rollout Layout & Policy | Wall Time (`steps.jsonl`) | Rollout / Train / Sync (s) | Throughput | Reload ACKs | Speedup vs `4/4 TP=1` |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `fixed_4train_4rollout_tp1` | `1 / 4` | `TP=[1,1,1,1]` (`round_robin + prefix_affinity`) | `222.275 s` | `176.315 / 29.538 / 16.404` | `17.276 rollouts/min` (`314.06 tok/s`) | `4/4` | `1.000x` |
| `fixed_2train_6rollout_tp2` | `1 / 2` | `TP=[2,2,2]` (`least_connections + prefix_affinity`) | `266.654 s` | `220.797 / 29.535 / 16.304` | `14.401 rollouts/min` (`262.03 tok/s`) | `3/3` | `0.834x` (`-19.97%`) |
| **`grp_optimal_1train_7rollout_hetero`** | **`1 / 1`** | **`TP=[1,2,4]` (`cmlfq_cost`)** | **`115.375 s`** | **`69.981 / 29.353 / 16.020`** | **`33.283 rollouts/min` (`607.22 tok/s`)** | **`3/3`** | **`1.927x` (`+48.09%`)** |

```bash
# CPU dry-run (Phase 1 planning + Phase 2 config validation without GPUs):
python3 repro/tier2_four_gpu_closed_loop/benchmark_grp.py --dry-run --output-dir /tmp/grp_dry

# Full 8 x H20 closed-loop benchmark:
bash repro/tier2_four_gpu_closed_loop/run_grp.sh
```

---

## EHP (Elastic Hybrid Parallelism) 8-GPU Benchmark

Verifies elastic GPU borrowing from the heterogeneous rollout pool to accelerate RL policy updates across three phases:

- **Phase 1 (Lending Capacity & Cost Horizon)**: Verifies `loan_replica_capacity` reserve guards across an 8-GPU GRP layout (`TP=[4, 2, 1]`: lends `0`, `1`, `3` GPUs with reserve satisfied, returns `0` when breaching reserve) and `bounded_update_time` (`111.2 s -> 104.2 s -> 101.2 s`).
- **Phase 2 (`ElasticHybridPool`, `ZERO_SYNC` Safety & Gradient IPC)**: Joins `hybrid_0..2` into `HYBRID_TRAINING / ACTIVE` state, confirms `ZERO_SYNC` placeholder rejection on `step >= 0` (`ValueError`), verifies loopback `ElasticGradientClient -> ElasticGradientServer` (`3/3` ACKs, `4.586 ms` mean latency on H20), and asserts exact weighted `InterReplicaGradientDomain.reduce_core_gradients` output (`2.500000`).
- **Phase 3 (Real `Qwen/Qwen3-4B` Elastic Data-Parallel Training on `8 × H20-3e`)**: Runs `partition_complete_grpo_groups` + `ThreadPoolExecutor` (`bf16`, `sdpa`, `16` trajectories × `seq_len=1536`, `micro_batch_size=2`, `warmup=1`, `steps=3`) + compact TCP norm IPC + GPU `in_place=True` NVLink `reduce_core_gradients` + Core `AdamW` step & parameter sync:

| Mode | Devices | Hybrid Activation | Avg Step (s) | Steady-State Step 1–2 (s) | Compute / IPC / Reduce / Opt+Sync (s) | Peak VRAM | Speedup vs `1 GPU` | `grad_norm` (Steps 0/1/2) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `static_core_1gpu` | `cuda:0` | `0.0001 s` | `8.3562 s` | `8.3562 s` | `8.2611 / 0.0000 / 0.0023 / 0.0895` | `60.322 GB` | `1.000x` | `1.460938 / 1.46875 / 1.476562` |
| `ehp_borrow_1gpu` | `cuda:0–1` | `0.2828 s` | `4.3236 s` | `4.3234 s` | `4.1505 / 0.0026 / 0.0508 / 0.1167` | `60.239 GB` | **`1.933x`** | `1.46875 / 1.46875 / 1.476562` |
| **`ehp_borrow_3gpus`** | **`cuda:0–3`** | **`0.8206 s`** | **`3.0834 s`** | **`2.4020 s` (`3.48x`)** | `2.7612 / 0.0039 / 0.1421 / 0.1719` | `60.195 GB` | **`2.710x`** | `1.46875 / 1.46875 / 1.476562` |

```bash
# CPU dry-run (Phase 1, Phase 2, and CPU gradient-parity verification):
python3 repro/tier2_four_gpu_closed_loop/benchmark_ehp.py --dry-run --output-dir /tmp/ehp_dry

# Full multi-GPU H20 EHP benchmark:
bash repro/tier2_four_gpu_closed_loop/run_ehp.sh
```

---

## Bundled Sample Data, Scripts & Templates

- [launch_4gpu.py](launch_4gpu.py), [qwen3_32b_longtail.py](qwen3_32b_longtail.py), [run_8gpu.sh](run_8gpu.sh), & [run_4gpu.sh](run_4gpu.sh): Slurm-free 3-tier (`--mode 8gpu`) and 2-tier (`--mode 4gpu`) closed-loop RL launcher (`--preset qwen3-4b` & `--preset qwen3-32b-longtail`) and 1-GPU Colab (`--mode colab-1gpu`) launcher.
- [benchmark_grp.py](benchmark_grp.py) & [run_grp.sh](run_grp.sh): GRP `PreflightPlanner` cost-model verification and 3-way `8 × H20` closed-loop allocation benchmark.
- [benchmark_ehp.py](benchmark_ehp.py) & [run_ehp.sh](run_ehp.sh): EHP 3-phase rollout lending, `ElasticHybridPool` / `ZERO_SYNC` / IPC safety, and real `Qwen3-4B` multi-GPU elastic training benchmark.
- [colab_quickstart.ipynb](colab_quickstart.ipynb): End-to-end Google Colab notebook (Tier 1 replay + Tier 2 closed-loop RL).
- [sample_data/dapo_math_mini.jsonl](sample_data/dapo_math_mini.jsonl): 64 deterministic math verification problems with multi-turn rollout profiles (works offline out of the box; `--preset qwen3-32b-longtail` auto-generates 22k-token long-tail multi-turn traces).
- [sample_data/dapo_cost_profile.json](sample_data/dapo_cost_profile.json), [sample_data/dapo_qwen3_32b_cost_profile_3tier.json](sample_data/dapo_qwen3_32b_cost_profile_3tier.json), & [sample_data/dapo_qwen3_32b_cost_profile_2tier.json](sample_data/dapo_qwen3_32b_cost_profile_2tier.json): Empirical H20-3e tier latency profiles for `cmlfq_cost` across `Qwen3-4B` and `Qwen3-32B` 3-tier / 2-tier evaluations.
- [config_qwen3_32b_longtail.yaml](config_qwen3_32b_longtail.yaml): Static Mode 1 `Qwen3-32B` long-tail configuration template (`4 FSDP Train + TP=1 + TP=2 + TP=4`, `gpu_memory_utilization=0.80`, `max_model_len=40960`).
- [config_8gpu_qwen3_4b.yaml](config_8gpu_qwen3_4b.yaml): Static 8-GPU configuration template (`1 Train + TP=1 + TP=2 + TP=4`).
- [config_4gpu_qwen3_4b.yaml](config_4gpu_qwen3_4b.yaml): Static 4-GPU configuration template (`1 Train + TP=1 + TP=2`).
- [config_colab_1gpu.yaml](config_colab_1gpu.yaml): Static 1-GPU Colab co-located configuration template.
- **Runtime dependencies**: In addition to CPU CI deps, GPU execution requires `vllm`, `transformers`, `datasets`, `sympy`, `regex`, `latex2sympy2`, and `word2number` (pre-installed by Colab notebook Cell 1).

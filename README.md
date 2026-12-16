# Monza — NSDI '27 Artifact Evaluation

This repository hosts **Monza**, an adaptive runtime for disaggregated, asynchronous agentic RL post-training, and contains the self-contained Artifact Evaluation (AE) suite for the NSDI '27 paper:

> **Monza: Efficient Resource Management for Agentic RL Post-Training**  
> Kaiwen Chen, Xin Tan, Jingzong Li, Zhi Zhou, Cen Li, Jiang Liu, Jie Meng, Jiazhi Jiang, Hong Xu

* **Paper PDF**: Submitted directly via the USENIX NSDI '27 Artifact Evaluation HotCRP portal (not hosted in this public Git repository).
* **Badges Claimed**:
  1. **Artifacts Available** — Source code permanently archived via GitHub Release + Zenodo DOI (`MIT` License).
  2. **Artifacts Functional** — Containerized environment (`docker/Dockerfile` & `docker/apptainer.def`), comprehensive documentation, a ~3-minute CPU/0-GPU kick-the-tires check (`bash ae/kick_the_tires.sh`), and a **< 1-hour (~38-minute) single-node `8× NVIDIA H200 (141GB)` live GPU suite** (`bash ae/run_all.sh`) exercising all core Monza modules end-to-end (`E1`–`E4`).

## Quick Start

```bash
# 1. Environment & Kick-the-Tires (~2–3 mins on CPU or GPU)
bash ae/kick_the_tires.sh

# 2. Dry-run all AE pipelines & figure generation without GPUs (~2 mins)
bash ae/run_all.sh --dry-run

# 3. Full live 8× H200 functional verification suite (~38 mins, < 1 hour)
bash ae/run_all.sh --model /path/to/Qwen3-14B --small-model /path/to/Qwen3-4B --gpus 0,1,2,3,4,5,6,7
```

---

## Artifact Claims, Scope & `< 1 Hour` `8× H200` Time Budget

In the paper (§7), full convergence trajectories were trained on a **48× NVIDIA A800 (80GB)** cluster and a **160× Ascend 910B3 (64GB)** cluster over 16–74 hours per run. For NSDI '27 Artifact Evaluation, we target **`Artifacts Available`** and **`Artifacts Functional`**: all scripts exercise Monza's real execution paths (vLLM heterogeneous serving, causality prefix-tree routing, FSDP/DP RL closed-loop training, DP resource planner + GPU Cost Evaluator calibration, Elastic Hybrid Pool non-blocking join, and CUDA KV-cache migration) within **< 1 hour on a single `8× NVIDIA H200 (141GB)` node**:

| Step | Script / Component Exercised | Configuration | Est. `8× H200` Time |
| :--- | :--- | :--- | ---: |
| **Step 0** (`kick_the_tires.sh`) | Env sanity, CPU unit/integration suite (`pytest`), 0-GPU Tier-1 analytic replay | CPU only (`--strict-markers`) | **~2 min** |
| **Step 1 (`E1`)** | Live `vLLM` heterogeneous serving (`TP=[1,1,2,4]`, `Qwen3-14B`), all 5 policies (Table 2, Fig. 8) | 64 multi-turn R2E traces on 8 GPUs | **~12 min** |
| **Step 2 (`E2`)** | Planner DP memoization (`16..128` GPUs) + parallel live `Qwen3-14B` `vLLM` (`TP=1,2,4`) & FSDP CE calibration (Fig. 10b, Fig. 11) | Parallel `TP=1,2,4` (`7 <= 8` GPUs) + `4`-GPU FSDP | **~6 min** |
| **Step 3 (`E3`)** | Live 8-GPU Elastic Hybrid Pool (`1->2->4` GPUs, `ZERO_SYNC`) + CUDA KV migration `1K..32K` (Table 3, Fig. 10a, Fig. 12) | `--steps 2` (`Qwen3-4B`) | **~3 min** |
| **Step 4 (`E4`)** | Live 8-GPU 4-stage progressive closed-loop RL + in-place `vLLM` hot-reload (Fig. 7, Fig. 9) | `--mode 8gpu-grp --steps 2 --sync-interval 2` | **~15 min** |
| **Total (`ae/run_all.sh`)** | **Complete live functional verification (`E1`–`E4` + tests)** | Single `8× H200 (141GB)` node | **~38 min (`< 1 h`)** |

* **Multi-Node & Ascend 910B3 NPU Scope**: Multi-node `16× GPU` Slurm launchers (`scripts/submit_r2e_qwen3_14b_16gpu.slurm`, `--mode 16gpu-slurm`) and Ascend 910B3 NPU adaptation (`engine/device_utils.py`) remain included for completeness and research reuse; public access to the 48-GPU/160-NPU intranet clusters is not required to verify **`Artifacts Functional`**.
* **Hardware Auto-Detection**: Launchers automatically detect `H200` (`configs/hardware_config/h200_141g.yaml`), `H100`, `H20`, or `A100/A800` at runtime. Absolute wall-clock seconds naturally depend on GPU SKU, while relative trends and functional correctness checks pass cleanly.

---

## Code-to-Paper Terminology Map

| Paper Terminology (§5, §7, Table 2, Fig. 8) | Codebase Flag / Class Name |
| :--- | :--- |
| **Causality-Guided Bucket Scheduler (Ours)** | `cmlfq_cost` (`CMLFQCostScheduler` + `CausalPrefixTree`) |
| **Causality-Guided (Heuristic Tiers)** | `cmlfq` (`CMLFQScheduler`) |
| **MLFQ** | `la_mlfq` (`LengthAwareMLFQScheduler`) |
| **Length-Aware (Static)** | `length_aware` (`LengthAwareScheduler`) |
| **Load Balancing** | `round_robin` / `least_connections` |
| **Global Resource Planner (GRP)** | `GlobalResourcePlanner` / `TwoLevelNestedOptimizer` |
| **Elastic Hybrid Pool (EHP)** | `ElasticHybridPool` + `DecoupledRingTransport` |

---

## 1. Getting Started Instructions (≤ 30 Minutes)

### Step 1.1: Environment Setup

**Option A — Pre-built Docker / Apptainer Container (Recommended):**

```bash
# Build (or pull) the AE Docker image
bash docker/build_and_verify.sh --tag monza-nsdi27-ae:latest

# Start an interactive GPU container
docker run --gpus all --ipc=host --net=host -it --rm \
  -v /path/to/models:/models \
  monza-nsdi27-ae:latest
```

**Option B — Existing Conda / Virtual Environment:**

```bash
source /path/to/venv/bin/activate
pip install --no-deps -e .
# Verify Python plotting & test dependencies:
python -c "import torch, pytest, matplotlib; print('Env OK')"
```

### Step 1.2: Kick-the-Tires Smoke Test (5–20 Minutes)

Run the automated kick-the-tires script to verify dependencies, CPU unit/integration tests, and the 0-GPU Tier 1 analytic scheduling replay:

```bash
bash ae/kick_the_tires.sh
```

To also run a quick dry-run check of the GPU launchers and Cost Evaluator / Planner benchmarks:

```bash
bash ae/kick_the_tires.sh --with-dry-runs
```

**Expected Output:**
- All tests in `scripts/test_cpu_ci.sh` pass.
- Tier 1 analytic replay completes in ~2s and writes `ae/outputs/kick_the_tires/tier1_analytic.json` showing `cmlfq_cost` achieving ~3.1× speedup over `round_robin`.
- Terminal ends with `[PASS] Monza Kick-the-Tires completed successfully.`

---

## 2. Detailed Instructions (Single-Node `8× H200` Live Suite, `< 1 Hour`)

You can run each experiment individually below, or execute the turnkey end-to-end master runner (~38 minutes total on `8× H200`):

```bash
# Dry-run all AE pipelines (validates all scripts and configs without GPUs)
bash ae/run_all.sh --dry-run

# Run full AE functional suite (< 1 hour on 8x H200)
bash ae/run_all.sh --model /path/to/Qwen3-14B --small-model /path/to/Qwen3-4B --gpus 0,1,2,3,4,5,6,7
```

*(Pass `--e3-steps 3 --e4-steps 4` if you wish to extend E3/E4 step counts beyond the `< 1h` defaults.)*

### E1: Causality-Guided Bucket Scheduler (Table 2 & Fig. 8) — ~12 mins on `8× H200`

Launches heterogeneous `vLLM` servers (`TP=[1, 1, 2, 4]`) serving **`Qwen3-14B`** on 8 GPUs and replays the 64-trajectory multi-turn R2E trace across all scheduling policies:

```bash
bash ae/run_e1_routing.sh \
  --eval-mode vllm \
  --model /path/to/Qwen3-14B \
  --gpus 0,1,2,3,4,5,6,7
```

*(For a 3-second CPU-only sanity check, pass `--eval-mode analytic`.)*

* **Outputs**:
  * `ae/outputs/e1/e1_routing_results.json`
  * `ae/outputs/e1/table2_routing.md` & `table2_routing.csv`
  * `ae/outputs/e1/fig8_routing_comparison.png` / `.pdf`

### E2: Global Resource Planner & Cost Evaluator Fidelity (Fig. 10b & Fig. 11) — ~1–6 mins

Benchmarks `TwoLevelNestedOptimizer` search latency with vs. without rollout DP memoization across 16, 32, 64, and 128 GPUs, and validates Cost Evaluator prediction MAPE (runs `TP=1, 2, 4` live `vLLM` calibrations in parallel when `7+` GPUs are available):

```bash
# Option A: Fast 0-GPU Planner scaling + analytical CE self-check (<1 min)
bash ae/run_e2_planner_ce.sh

# Option B: Parallel live GPU calibration + CE fidelity validation (~6 mins on 8x H200)
bash ae/run_e2_planner_ce.sh \
  --live-gpu-calibrate \
  --model /path/to/Qwen3-14B
```

* **Outputs**:
  * `ae/outputs/e2/e2_metrics.json` & `ae/outputs/e2/e2_summary.md`
  * `ae/outputs/e2/fig10b_planner_search_time.png` / `.pdf`
  * `ae/outputs/e2/fig11_ce_fidelity.png` / `.pdf`

### E3: Elastic Hybrid Pool Overhead & KV Migration (Table 3, Fig. 10a & Fig. 12) — ~3 mins on `8× H200`

Measures Elastic Hybrid Pool activation, RDMA/IPC gradient equivalence, non-blocking vs. synchronous join overhead, and live CUDA KV-cache migration (`D2H + CPU head resharding + H2D`) vs. prefill recomputation across `1K..32K` tokens:

```bash
# Dry-run (CPU phase-1/2 + gradient parity verification)
bash ae/run_e3_elastic_overhead.sh --dry-run

# Fast live 8-GPU functional run + CUDA KV-migration benchmark (~3 mins with --steps 2)
bash ae/run_e3_elastic_overhead.sh --model /path/to/Qwen3-4B --steps 2
```

* **Outputs**:
  * `ae/outputs/e3/ehp_summary.json` & `ae/outputs/e3/kv_migration.json`
  * `ae/outputs/e3/table3_ehp_breakdown.md`
  * `ae/outputs/e3/fig10a_kv_migration.png` / `.pdf` & `ae/outputs/e3/fig12_nonblocking_join.png` / `.pdf`

### E4: Closed-Loop RL & 4-Stage Progressive Ablation (Fig. 7 & Fig. 9) — ~15 mins (`8× H200`, 2 steps) / ~22 mins (4 steps)

Evaluates the 8-GPU 4-stage progressive ablation (`Static-Uniform 4T+4R` -> `+Planner Homo 2T+6R, TP=2` -> `+Planner Hetero 1T+7R, TP=[1,2,4]` -> `Monza Full +Bucket Sched`) in closed-loop RL (including in-place `/dev/shm` weight reload), and optionally includes multi-node 16-GPU `Qwen3-14B` Slurm scripts:

```bash
# Dry-run 16-GPU placement & ablation configs (0 GPUs)
bash ae/run_e4_ablation_e2e.sh --mode 16gpu --dry-run

# Run 8-GPU 4-stage GRP closed-loop progressive ablation (~15 mins on 8x H200)
bash ae/run_e4_ablation_e2e.sh --mode 8gpu-grp --model /path/to/Qwen3-4B --steps 2 --sync-interval 2

# Optional: Run 16-GPU Qwen3-14B end-to-end R2E-Gym (Slurm 4x4 or 2x8 cluster)
bash ae/run_e4_ablation_e2e.sh --mode 16gpu-slurm \
  --model /path/to/Qwen3-14B \
  --tasks /path/to/r2e-tasks.jsonl \
  --run-dir /shared/runs/ae_e4_16gpu

# Re-plot Fig. 7 & Fig. 9 directly from the 8-GPU outputs (and optional 16-GPU eval dir)
python3 ae/plot_e4_ablation_e2e.py \
  --grp-json ae/outputs/e4/grp_summary.json \
  --output-dir ae/outputs/e4
```

* **Note on Data Sources**: `plot_e4_ablation_e2e.py` reads live closed-loop metrics from `grp_summary.json` (plus `steps.jsonl` per-step curves) and live held-out evaluations from `<run-dir>/logs/eval/heldout-step-*.json`; when no 16-GPU `--run-dir` eval logs exist (e.g., single-node 8-GPU mode), the 16-GPU reward subplot renders the pre-recorded reference trace `examples/r2e_qwen3_14b_waterlevel/reference-updates.csv`.
* **Outputs**:
  * `ae/outputs/e4/grp_summary.json` & `ae/outputs/e4/e4_summary.md`
  * `ae/outputs/e4/fig7_e2e_convergence.png` / `.pdf`
  * `ae/outputs/e4/fig9_ablation_waterfall.png` / `.pdf`

---

## Verified Reference Results (8× NVIDIA H20-3e, Live Suite)

- **E1 (`Qwen3-14B`, `TP=[1,1,2,4]` live `vLLM 0.9.2`, 5 policies)**: `Bucket Scheduler (cmlfq_cost)` finishes in **101.36 s** (**946.0 tok/s**, **2.00×** speedup vs. `round_robin` at 203.04 s / 472.3 tok/s), outperforming `least_connections` (187.94 s / 510.2 tok/s, `1.08×`), `length_aware` (175.64 s / 545.9 tok/s, `1.16×`), and `la_mlfq` (140.80 s / 681.0 tok/s, `1.44×`) with **100.0%** long-tail high-TP routing rate.
- **E2 (`Qwen3-14B`, Real GPU Calibration + Planner Scaling)**: Rollout DP memoization achieves **19.45× / 17.45× / 18.85× / 13.26×** speedup across `16 / 32 / 64 / 128` GPUs (`165.367 s -> 12.467 s` at 128 GPUs); Cost Evaluator achieves **2.36% Mean MAPE** across 39 live rollout points (`TP=1, 2, 4`) and **1.68% Mean MAPE** across 8 live FSDP (`DP=4`) training points.
- **E3 (`Qwen3-4B` EHP + Live CUDA KV Migration)**: `ehp_borrow_3gpus` reduces steady step time from **8.3531 s** to **2.4683 s** (**3.384×** steady speedup, **0.5425 s** activation, `ZERO_SYNC` safety verified); CUDA KV migration (`D2H + CPU Reshard + H2D`) outperforms prefill recomputation by **13.20×** at `1K` (`4.64 ms` vs `61.19 ms`) up to **20.44×** at `32K` (`146.64 ms` vs `2996.88 ms`).
- **E4 (8-GPU Live Closed-Loop Progressive Ablation)**: Strictly monotonic progression from `Static-Uniform (4T+4R, TP=1)` (**266.8 tok/s, 1.00×**, 262.07 s) -> `+Planner Homo (2T+6R, TP=2)` (**484.7 tok/s, 1.81×**, 144.39 s) -> `+Planner Hetero (1T+7R, TP=[1,2,4])` (**557.3 tok/s, 2.08×**, 125.78 s) -> `Monza Full (+Bucket Sched)` (**560.3 tok/s, 2.11×**, 124.11 s).

---

## 3. Clean Packaging for Zenodo (`Artifacts Available`)

To create a sanitized source archive free of local logs, `.venv`, or untracked workspace files:

```bash
bash ae/package_for_zenodo.sh --tag HEAD --output ae/outputs/monza-nsdi27-ae.tar.gz
```

# Libra — NSDI '27 Artifact Evaluation Guide

This directory contains the self-contained Artifact Evaluation (AE) suite for the NSDI '27 paper:

> **Libra: Efficient Resource Management for Agentic RL Post-Training**  
> Kaiwen Chen, Xin Tan, Jingzong Li, Zhi Zhou, Cen Li, Jiang Liu, Jie Meng, Jiazhi Jiang, Hong Xu

* **Paper PDF (Accepted Version)**: Placed alongside the release archive (`ae/Libra_NSDI27_accepted.pdf`, or see [arXiv:2606.03077](https://arxiv.org/abs/2606.03077)).
* **Badges Claimed**:
  1. **Artifacts Available** — Source code permanently archived via GitHub Release + Zenodo DOI (`MIT` License).
  2. **Artifacts Functional** — Containerized environment (`docker/Dockerfile` & `docker/apptainer.def`), comprehensive documentation, and a <30-minute kick-the-tires suite covering all core components.
  3. **Results Reproduced** — End-to-end automated scripts reproducing all main paper claims on **16 NVIDIA GPUs (`2×8` or `4×4` nodes) with `Qwen3-14B`** (plus 8-GPU single-node and 0-GPU CPU-only modes).

---

## Artifact Claims & Scaling Rationale

In the paper (§7), full-scale training curves were measured on a **48× NVIDIA A800 (80GB)** cluster and a **160× Ascend 910B3 (64GB)** cluster over 16–74 hours per run. To make independent verification practical within the AE review window while preserving every system bottleneck and claim:

1. **16-GPU `Qwen3-14B` Live Reproduction (Primary AE Target, ~3–4 hours total)**:
   - Uses the exact **`Qwen3-14B`** model from the paper across **16 GPUs** (e.g., `2×8` GPUs or `4×4` GPUs: `4` Core Training GPUs with `TP=4, DP=1` + `12` Heterogeneous Rollout GPUs with `TP=[4, 2, 1]` + `2` Elastic Hybrid `TP=4` replicas).
   - Evaluates steady-state throughput (20–30 steps) and 100-step R2E-Gym convergence (`configs/r2e_qwen3_14b_16gpu.yaml` / `examples/r2e_qwen3_14b_waterlevel/`), validating all four core claims:
     - **Claim 1 (Table 2, Fig. 8)**: Causality-Guided Bucket Scheduler achieves higher per-decision routing accuracy, lower migration overhead, and ~1.8×–2.1× rollout speedup over static/reactive baselines.
     - **Claim 2 (Fig. 10b, Fig. 11)**: Cost Evaluator polynomial fitting achieves <7% MAPE and Planner memoization reduces search time by ~6× across 16–128 GPUs.
     - **Claim 3 (Table 3, Fig. 10a, Fig. 12)**: Elastic Hybrid Pool non-blocking joining eliminates ~150s synchronization spikes while preserving exact gradient/parameter equivalence.
     - **Claim 4 (Fig. 7, Fig. 9)**: Progressive ablation and end-to-end closed-loop execution demonstrate significant throughput and convergence speedups over static-uniform partitioning.
2. **Ascend 910B3 NPU Results**:
   - Due to enterprise intranet security compliance, public SSH access to the 160× Ascend 910B3 NPU cluster cannot be exposed externally. We provide the complete NPU runtime/vLLM-Ascend adaptation code (`engine/device_utils.py`, `NPU_Support` branch history) in the repository and verify all core system claims independently on NVIDIA GPUs.
3. **Acceptable Tolerance**:
   - Due to stochastic LLM decoding, asynchronous rollout timing, and hardware differences (e.g., H20-3e / A100 / A800), absolute wall-clock seconds and exact token counts may vary within ±15–20%, while relative trends (e.g., `Causality-Guided Bucket Scheduler` > `MLFQ` > `Load Balancing`, non-blocking flat step times, and end-to-end speedup ordering) hold consistently.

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
bash docker/build_and_verify.sh --tag libra-nsdi27-ae:latest

# Start an interactive GPU container
docker run --gpus all --ipc=host --net=host -it --rm \
  -v /path/to/models:/models \
  libra-nsdi27-ae:latest
```

**Option B — Existing Conda / Virtual Environment:**

```bash
source /path/to/venv/bin/activate
pip install --no-deps -e .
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
- Terminal ends with `[PASS] Libra Kick-the-Tires completed successfully.`

---

## 2. Detailed Instructions (Reproducing Paper Figures & Tables)

You can run each experiment individually below, or use the master runner:

```bash
# Dry-run all AE pipelines (validates all scripts and configs without GPUs)
bash ae/run_all.sh --dry-run

# Run full AE suite (CPU + E1..E4)
bash ae/run_all.sh --model /path/to/Qwen3-14B --gpus 0,1,2,3,4,5,6,7
```

### E1: Causality-Guided Bucket Scheduler (Table 2 & Fig. 8) — ~25 mins, 8 GPUs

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

### E2: Global Resource Planner & Cost Evaluator Fidelity (Fig. 10b & Fig. 11) — ~2–15 mins

Benchmarks `TwoLevelNestedOptimizer` search latency with vs. without rollout DP memoization across 16, 32, 64, and 128 GPUs, and validates Cost Evaluator prediction MAPE.

```bash
# Option A: Fast 0-GPU Planner scaling + analytical CE self-check (~1 min)
bash ae/run_e2_planner_ce.sh

# Option B: Validate Cost Evaluator against real GPU calibration measurements
python scripts/calibrate_cost_model.py measure-rollout --model /path/to/Qwen3-14B --tp 1 --output ae/outputs/e2/rollout_tp1.json
python scripts/calibrate_cost_model.py measure-training --model /path/to/Qwen3-14B --tp 4 --dp 1 --output ae/outputs/e2/train_tp4.json
bash ae/run_e2_planner_ce.sh \
  --rollout-calib-json ae/outputs/e2/rollout_tp1.json \
  --train-calib-json ae/outputs/e2/train_tp4.json
```

* **Outputs**:
  * `ae/outputs/e2/e2_metrics.json`
  * `ae/outputs/e2/fig10b_planner_search_time.png` / `.pdf`
  * `ae/outputs/e2/fig11_ce_fidelity.png` / `.pdf`

### E3: Elastic Hybrid Pool Overhead & Non-Blocking Joining (Table 3, Fig. 10a & Fig. 12) — ~30 mins, 8 GPUs

Measures Elastic Hybrid Pool activation, RDMA/IPC gradient equivalence, and non-blocking vs. synchronous join overhead:

```bash
# Dry-run (CPU phase-1/2 + gradient parity verification)
bash ae/run_e3_elastic_overhead.sh --dry-run

# Full 8-GPU execution (with Qwen3-4B or Qwen3-14B)
bash ae/run_e3_elastic_overhead.sh --model /path/to/Qwen3-4B
```

* **Outputs**:
  * `ae/outputs/e3/ehp_benchmark.json`
  * `ae/outputs/e3/table3_ehp_breakdown.md`
  * `ae/outputs/e3/fig10a_kv_migration.png` & `ae/outputs/e3/fig12_nonblocking_join.png`

### E4: 16-GPU `Qwen3-14B` End-to-End & Component Ablation (Fig. 7 & Fig. 9) — ~2.5 hours, 16 GPUs

Evaluates the 16-GPU `Qwen3-14B` configuration (`4` Core Train `TP=4` + `12` Rollout `TP=[4, 2, 1]` + `2` Elastic Hybrid `TP=4` replicas) on R2E-Gym, plus 8-GPU GRP closed-loop ablation:

```bash
# Dry-run 16-GPU placement & ablation configs (0 GPUs)
bash ae/run_e4_ablation_e2e.sh --mode 16gpu --dry-run

# Run 8-GPU GRP closed-loop ablation (Single node, ~30 mins)
bash ae/run_e4_ablation_e2e.sh --mode 8gpu-grp --model /path/to/Qwen3-4B

# Run 16-GPU Qwen3-14B end-to-end R2E-Gym (Slurm 4x4 or 2x8 cluster)
bash ae/run_e4_ablation_e2e.sh --mode 16gpu-slurm \
  --model /path/to/Qwen3-14B \
  --tasks /path/to/r2e-tasks.jsonl \
  --run-dir /shared/runs/ae_e4_16gpu

# Re-plot Fig. 7 directly from a live run directory (reads logs/eval/heldout-step-*.json, steps 0..100)
python3 ae/plot_e4_ablation_e2e.py \
  --run-dir /shared/runs/ae_e4_16gpu \
  --output-dir ae/outputs/e4
```

* **Note on Data Sources**: `plot_e4_ablation_e2e.py` prioritizes live `<run-dir>/logs/eval/heldout-step-*.json` checkpoints (including Step 0); only when `--run-dir` has no live eval logs (e.g., `--dry-run`) does it fall back to `examples/r2e_qwen3_14b_waterlevel/reference-updates.csv`.

---

## Verified Reference Results (8× NVIDIA H20-3e)

- **E1 (`Qwen3-14B`, `TP=[1,1,2,4]` live `vLLM 0.9.2`)**: `Bucket Scheduler (cmlfq_cost)` achieves **103.46 s** makespan (**926.8 tok/s**, **1.97×** speedup vs. `round_robin` at 203.82 s / 470.5 tok/s, **100%** long-tail high-TP rate).
- **E3 (`Qwen3-4B`, Elastic Hybrid Pool CUDA)**: `ehp_borrow_3gpus` reduces steady step time from **8.3474 s** to **2.4973 s** (**3.343×** speedup, 0.6739 s activation) with `ZERO_SYNC` safety guard verified and bit-identical gradient norms across 1/2/4 GPUs.

* **Outputs**:
  * `ae/outputs/e4/fig7_e2e_convergence.png` / `.pdf`
  * `ae/outputs/e4/fig9_ablation_waterfall.png` / `.pdf`
  * `ae/outputs/e4/e4_summary.md`

---

## 3. Clean Packaging for Zenodo (`Artifacts Available`)

To create a sanitized source archive free of local logs, `.venv`, or untracked workspace files:

```bash
bash ae/package_for_zenodo.sh --tag HEAD --output ae/outputs/libra-nsdi27-ae.tar.gz
```

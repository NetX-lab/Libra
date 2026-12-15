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

# Option B: One-shot live GPU calibration + CE fidelity validation (~10 mins)
bash ae/run_e2_planner_ce.sh \
  --live-gpu-calibrate \
  --model /path/to/Qwen3-14B
```

* **Outputs**:
  * `ae/outputs/e2/e2_metrics.json` & `ae/outputs/e2/e2_summary.md`
  * `ae/outputs/e2/fig10b_planner_search_time.png` / `.pdf`
  * `ae/outputs/e2/fig11_ce_fidelity.png` / `.pdf`

### E3: Elastic Hybrid Pool Overhead & KV Migration (Table 3, Fig. 10a & Fig. 12) — ~15 mins, 8 GPUs

Measures Elastic Hybrid Pool activation, RDMA/IPC gradient equivalence, non-blocking vs. synchronous join overhead, and live CUDA KV-cache migration (`D2H + CPU head resharding + H2D`) vs. prefill recomputation across `1K..32K` tokens:

```bash
# Dry-run (CPU phase-1/2 + gradient parity verification)
bash ae/run_e3_elastic_overhead.sh --dry-run

# Full 8-GPU execution + CUDA KV-migration benchmark
bash ae/run_e3_elastic_overhead.sh --model /path/to/Qwen3-4B
```

* **Outputs**:
  * `ae/outputs/e3/ehp_summary.json` & `ae/outputs/e3/kv_migration.json`
  * `ae/outputs/e3/table3_ehp_breakdown.md`
  * `ae/outputs/e3/fig10a_kv_migration.png` / `.pdf` & `ae/outputs/e3/fig12_nonblocking_join.png` / `.pdf`

### E4: End-to-End & 4-Stage Progressive Ablation (Fig. 7 & Fig. 9) — ~35 mins (8 GPUs) / ~2.5 hours (16 GPUs)

Evaluates the 8-GPU 4-stage progressive ablation (`Static-Uniform 4T+4R` -> `+Planner Homo 2T+6R, TP=2` -> `+Planner Hetero 1T+7R, TP=[1,2,4]` -> `Libra Full +Bucket Sched`) in closed-loop RL, and supports full 16-GPU `Qwen3-14B` (`4` Core Train `TP=4` + `12` Rollout `TP=[4, 2, 1]`) Slurm execution:

```bash
# Dry-run 16-GPU placement & ablation configs (0 GPUs)
bash ae/run_e4_ablation_e2e.sh --mode 16gpu --dry-run

# Run 8-GPU 4-stage GRP closed-loop progressive ablation (Single node, ~35 mins)
bash ae/run_e4_ablation_e2e.sh --mode 8gpu-grp --model /path/to/Qwen3-4B

# Run 16-GPU Qwen3-14B end-to-end R2E-Gym (Slurm 4x4 or 2x8 cluster)
bash ae/run_e4_ablation_e2e.sh --mode 16gpu-slurm \
  --model /path/to/Qwen3-14B \
  --tasks /path/to/r2e-tasks.jsonl \
  --run-dir /shared/runs/ae_e4_16gpu

# Re-plot Fig. 7 & Fig. 9 directly from a live run directory
python3 ae/plot_e4_ablation_e2e.py \
  --grp-json ae/outputs/e4/grp_summary.json \
  --run-dir /shared/runs/ae_e4_16gpu \
  --output-dir ae/outputs/e4
```

* **Note on Data Sources**: `plot_e4_ablation_e2e.py` reads live closed-loop metrics from `grp_summary.json` (plus `steps.jsonl` per-step curves) and live held-out evaluations from `<run-dir>/logs/eval/heldout-step-*.json`; when no 16-GPU `--run-dir` eval logs exist (e.g., single-node 8-GPU mode), the 16-GPU reward subplot renders the pre-recorded reference trace `examples/r2e_qwen3_14b_waterlevel/reference-updates.csv`.

---

## Verified Reference Results (8× NVIDIA H20-3e, Live Suite)

- **E1 (`Qwen3-14B`, `TP=[1,1,2,4]` live `vLLM 0.9.2`, 5 policies)**: `Bucket Scheduler (cmlfq_cost)` finishes in **101.36 s** (**946.0 tok/s**, **2.00×** speedup vs. `round_robin` at 203.04 s / 472.3 tok/s), outperforming `least_connections` (187.94 s / 510.2 tok/s, `1.08×`), `length_aware` (175.64 s / 545.9 tok/s, `1.16×`), and `la_mlfq` (140.80 s / 681.0 tok/s, `1.44×`) with **100.0%** long-tail high-TP routing rate.
- **E2 (`Qwen3-14B`, Real GPU Calibration + Planner Scaling)**: Rollout DP memoization achieves **19.45× / 17.45× / 18.85× / 13.26×** speedup across `16 / 32 / 64 / 128` GPUs (`165.367 s -> 12.467 s` at 128 GPUs); Cost Evaluator achieves **2.36% Mean MAPE** across 39 live rollout points (`TP=1, 2, 4`) and **1.68% Mean MAPE** across 8 live FSDP (`DP=4`) training points.
- **E3 (`Qwen3-4B` EHP + Live CUDA KV Migration)**: `ehp_borrow_3gpus` reduces steady step time from **8.3531 s** to **2.4683 s** (**3.384×** steady speedup, **0.5425 s** activation, `ZERO_SYNC` safety verified); CUDA KV migration (`D2H + CPU Reshard + H2D`) outperforms prefill recomputation by **13.20×** at `1K` (`4.64 ms` vs `61.19 ms`) up to **20.44×** at `32K` (`146.64 ms` vs `2996.88 ms`).
- **E4 (8-GPU Live Closed-Loop Progressive Ablation)**: Strictly monotonic progression from `Static-Uniform (4T+4R, TP=1)` (**266.8 tok/s, 1.00×**, 262.07 s) -> `+Planner Homo (2T+6R, TP=2)` (**484.7 tok/s, 1.81×**, 144.39 s) -> `+Planner Hetero (1T+7R, TP=[1,2,4])` (**557.3 tok/s, 2.08×**, 125.78 s) -> `Libra Full (+Bucket Sched)` (**560.3 tok/s, 2.11×**, 124.11 s).

* **Outputs**:
  * `ae/outputs/e4/grp_summary.json` & `ae/outputs/e4/e4_summary.md`
  * `ae/outputs/e4/fig7_e2e_convergence.png` / `.pdf`
  * `ae/outputs/e4/fig9_ablation_waterfall.png` / `.pdf`

---

## 3. Clean Packaging for Zenodo (`Artifacts Available`)

To create a sanitized source archive free of local logs, `.venv`, or untracked workspace files:

```bash
bash ae/package_for_zenodo.sh --tag HEAD --output ae/outputs/libra-nsdi27-ae.tar.gz
```

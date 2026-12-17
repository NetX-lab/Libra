# Monza — NSDI '27 Artifact Evaluation

This repository hosts **Monza**, an adaptive runtime for disaggregated, asynchronous agentic RL post-training, and contains the self-contained Artifact Evaluation (AE) suite for the NSDI '27 paper:

> **Monza: Causality-Guided Scheduling and Resource Coordination for Agentic RL Post-Training**  
> Kaiwen Chen, Xin Tan, Jingzong Li, Zhi Zhou, Cen Li, Jiang Liu, Jie Meng, Jiazhi Jiang, Hong Xu

* **Badges Claimed**:
  1. **Artifacts Available** — Source code permanently archived via GitHub Release + Zenodo DOI (`MIT` License).
  2. **Artifacts Functional** — Containerized environment (`docker/Dockerfile` & `docker/apptainer.def`), comprehensive documentation, a ~3-minute CPU/0-GPU kick-the-tires check (`bash ae/kick_the_tires.sh`), and a **< 1-hour single-node `8× NVIDIA H200 (141GB)` live GPU suite** (`bash ae/run_all.sh`) exercising all core Monza modules end-to-end (`E1`–`E4`).

## Quick Start

```bash
cd /workspace/Monza
source /workspace/venv/bin/activate

# 1. Environment & Kick-the-Tires (~2–3 mins on CPU or GPU)
bash ae/kick_the_tires.sh

# 2. Dry-run all AE pipelines & figure generation without GPUs (~2 mins)
bash ae/run_all.sh --dry-run

# 3. Full live 8× H200 functional verification suite (~35 mins, < 1 hour)
bash ae/run_all.sh \
  --model /workspace/models/Qwen3-14B \
  --small-model /workspace/models/Qwen3-4B \
  --gpus 0,1,2,3,4,5,6,7
```

---

## Artifact Claims, Scope & `< 1 Hour` `8× H200` Time Budget

In the paper (§7), full convergence trajectories were trained on a **48× NVIDIA A800 (80GB)** cluster and a **160× Ascend 910B3 (64GB)** cluster over 16–74 hours per run. For NSDI '27 Artifact Evaluation, we target **`Artifacts Available`** and **`Artifacts Functional`**: all scripts exercise Monza's real execution paths (vLLM heterogeneous serving, causality prefix-tree routing, distributed RL closed-loop training, DP resource planner + GPU Cost Evaluator calibration, Elastic Hybrid Pool non-blocking join, and CUDA KV-cache migration) within **< 1 hour on a single `8× NVIDIA H200 (141GB)` node**:

| Step | Script / Component Exercised | Configuration | Est. `8× H200` Time |
| :--- | :--- | :--- | ---: |
| **Step 0** (`kick_the_tires.sh`) | Env sanity, CPU unit/integration suite (`pytest`), 0-GPU Tier-1 analytic replay | CPU only (`--strict-markers`) | **~2 min** |
| **Step 1 (`E1`)** | Live `vLLM` heterogeneous serving (`TP=[1,1,2,4]`, `Qwen3-14B`), all 5 policies (Table 2, Fig. 8) | 64 multi-turn R2E traces on 8 GPUs | **~12 min** |
| **Step 2 (`E2`)** | Planner DP memoization (`16..128` GPUs) + live `Qwen3-14B` rollout (`vLLM TP=1,2,4`) & training (`DP=4`) CE calibration (Fig. 10b, Fig. 11) | Parallel `TP=1,2,4` (`7 <= 8` GPUs) + `4`-GPU training | **~6 min** |
| **Step 3 (`E3`)** | Live 8-GPU Elastic Hybrid Pool (`1->2->4` GPUs, `ZERO_SYNC`) + CUDA KV migration `1K..32K` (Table 3, Fig. 10a, Fig. 12) | `--steps 2` (`Qwen3-4B`) | **~3 min** |
| **Step 4 (`E4`)** | Live 8-GPU end-to-end closed-loop RL (`Static-Uniform` vs `Monza`) + in-place `vLLM` hot-reload (Fig. 7, Fig. 9) | `--mode 8gpu-grp --steps 2 --sync-interval 2` | **~10 min** |
| **Total (`ae/run_all.sh`)** | **Complete live functional verification (`E1`–`E4` + tests)** | Single `8× H200 (141GB)` node | **~35 min (`< 1 h`)** |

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

**Option A — Docker / Apptainer Container Build (Recommended):**

```bash
# Build the AE Docker image locally
bash docker/build_and_verify.sh --tag monza-nsdi27-ae:latest

# Start an interactive GPU container
docker run --gpus all --ipc=host --net=host -it --rm \
  -v "${HF_HOME:-$HOME/.cache/huggingface}:/root/.cache/huggingface" \
  monza-nsdi27-ae:latest
```

**Option B — Pre-installed Virtual Environment (Provided Runpod `8× H200` Environment):**

```bash
cd /workspace/Monza
source /workspace/venv/bin/activate
# Verify Python plotting & test dependencies:
python -c "import torch, pytest, matplotlib; print('Env OK')"
```

*(On a fresh external machine without `/workspace/venv`, create a Python 3.11 `.venv` and install `torch==2.7.0`, `requirements.txt`, and `pip install --no-build-isolation --no-deps -e .`.)*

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

You can run each experiment individually below, or execute the turnkey end-to-end master runner (~35 minutes total on `8× H200`):

```bash
# Dry-run all AE pipelines (validates all scripts and configs without GPUs)
bash ae/run_all.sh --dry-run

# Run full AE functional suite (< 1 hour on 8x H200)
bash ae/run_all.sh \
  --model /workspace/models/Qwen3-14B \
  --small-model /workspace/models/Qwen3-4B \
  --gpus 0,1,2,3,4,5,6,7
```

*(Pass `--e3-steps 3 --e4-steps 4` if you wish to extend E3/E4 step counts beyond the `< 1h` defaults.)*

### E1: Causality-Guided Bucket Scheduler (Table 2 & Fig. 8) — ~12 mins on `8× H200`

Launches heterogeneous `vLLM` servers (`TP=[1, 1, 2, 4]`) serving **`Qwen3-14B`** on 8 GPUs and replays the 64-trajectory multi-turn R2E trace across all scheduling policies:

```bash
bash ae/run_e1_routing.sh \
  --eval-mode vllm \
  --model /workspace/models/Qwen3-14B \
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
  --model /workspace/models/Qwen3-14B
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
bash ae/run_e3_elastic_overhead.sh --model /workspace/models/Qwen3-4B --steps 2
```

* **Outputs**:
  * `ae/outputs/e3/ehp_summary.json` & `ae/outputs/e3/kv_migration.json`
  * `ae/outputs/e3/table3_ehp_breakdown.md`
  * `ae/outputs/e3/fig10a_kv_migration.png` / `.pdf` & `ae/outputs/e3/fig12_nonblocking_join.png` / `.pdf`

### E4: End-to-End Closed-Loop RL Comparison (Fig. 7 & Fig. 9) — ~10 mins (`8× H200`, 2 steps)

Evaluates the 8-GPU end-to-end closed-loop RL comparison (`Static-Uniform 4T+4R, TP=1` vs `Monza 1T+7R, TP=[1,2,4]` with causality-guided bucket scheduling and in-place `/dev/shm` weight reload), and optionally includes multi-node 16-GPU `Qwen3-14B` Slurm scripts:

```bash
# Dry-run 16-GPU placement & E2E configs (0 GPUs)
bash ae/run_e4_ablation_e2e.sh --mode 16gpu --dry-run

# Run 8-GPU E2E closed-loop comparison (~10 mins on 8x H200)
bash ae/run_e4_ablation_e2e.sh \
  --mode 8gpu-grp \
  --model /workspace/models/Qwen3-4B \
  --steps 2 \
  --sync-interval 2

# Re-plot Fig. 7 & Fig. 9 directly from the 8-GPU outputs
python3 ae/plot_e4_ablation_e2e.py \
  --grp-json ae/outputs/e4/grp_summary.json \
  --output-dir ae/outputs/e4
```

* **Note on Data Sources**: `plot_e4_ablation_e2e.py` plots strictly live 8-GPU closed-loop metrics from `grp_summary.json` (plus `steps.jsonl` per-step curves), and renders the 16-GPU held-out reward curve only when a live 16-GPU `--run-dir` containing `logs/eval/heldout-step-*.json` is provided.
* **Outputs**:
  * `ae/outputs/e4/grp_summary.json` & `ae/outputs/e4/e4_summary.md`
  * `ae/outputs/e4/fig7_e2e_convergence.png` / `.pdf`
  * `ae/outputs/e4/fig9_ablation_waterfall.png` / `.pdf`

---

## Verified Reference Results (`8× NVIDIA H200 SXM 141GB`, Live Suite)

- **E1 (`Qwen3-14B`, `TP=[1,1,2,4]` live `vLLM 0.9.2`, 5 policies)**: `Bucket Scheduler (cmlfq_cost)` finishes in **82.12 s** (**1167.7 tok/s**, **1.94×** speedup vs. `round_robin` at 159.25 s / 602.1 tok/s), outperforming `least_connections` (152.51 s / 628.8 tok/s, `1.04×`), `length_aware` (148.98 s / 643.6 tok/s, `1.07×`), and `la_mlfq` (105.69 s / 907.3 tok/s, `1.51×`) with **100.0%** long-tail high-TP routing rate.
- **E2 (`Qwen3-14B`, Real GPU Calibration + Planner Scaling)**: Rollout DP memoization achieves **16.77× / 26.45× / 40.49× / 33.15×** speedup across `16 / 32 / 64 / 128` GPUs (`44.946 s -> 1.356 s` at 128 GPUs); Cost Evaluator achieves **8.25% Mean MAPE** across 39 live rollout points (`TP=1, 2, 4`) and **2.02% Mean MAPE** across 8 live `DP=4` training points.
- **E3 (`Qwen3-4B` EHP + Live CUDA KV Migration)**: `ehp_borrow_1gpu` reduces steady step time from **3.1762 s** to **1.7329 s** (**1.833×** speedup, **0.2323 s** activation) and `ehp_borrow_3gpus` reaches **1.8151 s** (**1.750×**, `ZERO_SYNC` safety verified); CUDA KV migration (`D2H + CPU Reshard + H2D`) outperforms prefill recomputation by **2.97×** at `1K` (`5.51 ms` vs `16.34 ms`) up to **4.40×** at `32K` (`170.70 ms` vs `751.39 ms`).
- **E4 (8-GPU Live Closed-Loop E2E Comparison)**: `Static-Uniform (4T+4R, TP=1)` (**254.7 tok/s, 1.00×**, 137.56 s) -> `Monza (1T+7R, TP=[1,2,4])` (**499.0 tok/s, 1.97×** speedup, 69.96 s, **-49.1%** wall time, live in-place `vLLM` reload verified).

---

## 3. Clean Packaging for Zenodo (`Artifacts Available`)

To create a sanitized source archive free of local logs, `.venv`, or untracked workspace files:

```bash
bash ae/package_for_zenodo.sh --tag HEAD --output ae/outputs/monza-nsdi27-ae.tar.gz
```

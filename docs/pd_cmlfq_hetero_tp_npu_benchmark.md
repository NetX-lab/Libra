# High-Concurrency Heterogeneous-TP PD-CMLFQ Benchmark on Ascend NPU

**Date**: 2026-12-04  
**Model**: `/data/model/Qwen3-8B` (Graph Mode enabled: `PIECEWISE` mixed prefill-decode + `FULL` decode ACLGraph)  
**Scheduler**: `PDCMLFQScheduler` (`pd_cmlfq`) vs `BaselineRRPDScheduler` (Round-Robin PD)  
**Cluster**: Cluster C node `192.168.0.240` (7 × Ascend 910B3 NPUs)  
**Container Image**: `libra-v4-cann91-unified:20261009`

---

## Executive Summary

Under a strictly controlled, zero-output-variance high-concurrency stress workload (**48 requests, `0.2s` stagger, `12,288`-token long-tail vs `64`-token short requests (`192:1` ratio), identical `149,760` total output tokens**), heterogeneous-TP-aware **`PD-CMLFQ`** (`2P(TP2) + 2D(d0=TP1, d1=TP2)`) achieves:

- **End-to-end wall time reduced by `39.62%`** (`577.90s -> 348.93s`, saving `228.97s`)
- **Aggregate decode output throughput increased by `+65.62%`** (`259.14 -> 429.20 tok/s`)
- **Long-tail (`12,288` tok) mean latency reduced by `40.28%`** (`567.92s -> 339.16s`) and **P99 reduced by `40.21%`** (`569.52s -> 340.54s`)
- **Short (`64` tok) P99 latency reduced by `35.66%`** (`2.15s -> 1.38s`) even while isolating 100% of short requests onto the `TP1` decode instance (`short_d_dist={'d0': 36}`)
- **P-side prefix cache reuse hits**: **`40 / 48`** with dynamic overflow spilling from `p0` (`39`) to `p1` (`9`) under `0.2s` burst arrivals

---

## 1. Experimental Setup

### 1.1 Heterogeneous-TP Topology & Mooncake Constraint

In `vllm-ascend`'s `MooncakeConnector` (`mooncake_connector.py`), cross-instance KV transfer enforces `prefill_tp_size >= decode_tp_size`. To satisfy this constraint while deploying asymmetric TP degrees on the Decode side, we configured a 7-NPU **Heterogeneous-TP `2P + 2D`** topology on `192.168.0.240`:

| Instance ID | Role | NPU Devices | TP Size | Port | KV Port | Weights / NPU | Available KV Cache | KV Capacity (Tokens) | Max 32K Concurrency |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `p0` | Prefill (`kv_producer`) | `0,1` | `2` | `18100` | `25000` | `7.6580 GB` | `43.22 GiB` | `629,376` | `19.21x` |
| `p1` | Prefill (`kv_producer`) | `2,3` | `2` | `18101` | `25020` | `7.6580 GB` | `43.22 GiB` | `629,376` | `19.21x` |
| `d0` | Decode (`kv_consumer`) | `4` | `1` | `18200` | `25100` | `15.2859 GB` | `35.73 GiB` | `260,096` | `7.94x` |
| `d1` | Decode (`kv_consumer`) | `5,6` | `2` | `18201` | `25120` | `7.6580 GB` | `43.22 GiB` | `629,376` | `19.21x` |

**Common vLLM Serving Flags (all 4 instances)**:
- `--served-model-name Qwen3-8B`
- `--max-model-len 32768`
- `--max-num-batched-tokens 8192`
- `--max-num-seqs 32`
- `--gpu-memory-utilization 0.85`
- `--trust-remote-code`
- Graph Mode enabled (no `--enforce-eager`; ACLGraph captured `0.38–0.40 GiB` per rank in `19–25s`)
- `--kv-transfer-config` using `MooncakeConnector` (`vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector`)

### 1.2 Scheduler Configuration & Heterogeneous-TP Decode Routing

- **Baseline (`BASELINE_RR_PD`)**: Blind Round-Robin selection on both Prefill (`p0`/`p1`) and Decode (`d0`/`d1`), oblivious to prefix affinity, predicted remaining decode length, KV capacity pressure, and Decode TP heterogeneity.
- **Upgraded (`UPGRADED_PD_CMLFQ`)**: `PDCMLFQScheduler` (`scheduler_type="pd_cmlfq"`) with:
  - `pd_disaggregation_enabled=True`, `pd_kv_transfer_backend="vllm_kv_transfer"`
  - `pd_decode_growth_budget_tokens=512`
  - `pd_decode_long_tail_threshold_tokens=1024`
  - `max_queue_length=64`
  - **Heterogeneous-TP Decode specialization** in `PDCMLFQScheduler.select_decode_instance()`: when candidates have distinct `tp_degree` values (`len({h.tp_degree for h in candidates}) > 1`), requests predicted as `is_long_tail=True` prioritize higher `tp_degree` (`(-h.tp_degree, long_tail_active, active_requests, active_tokens, h.index)` -> `d1 (TP2)`), while short requests prioritize lower `tp_degree` (`(h.tp_degree, active_requests, active_tokens, h.index)` -> `d0 (TP1)`) to isolate short verification turns from long-tail decode congestion.

### 1.3 High-Concurrency Large-Volume Workload

To eliminate output-length variance as a confounding factor, every request runs with `temperature=0.0`, `stop=None`, and **`ignore_eos=True`**, forcing exact token generation:

- **Total Requests**: `48` requests dispatched with `0.2s` inter-arrival stagger (all `48` requests arrive within `9.4s`), derived from real R2E-Gym tasks (`index.jsonl`):
  - **12 Long-Tail Requests (`idx % 4 == 0`)**: cycling across 4 shared repository prompt prefixes (`r2e_patch_{0..3}` with input lengths `12,000`, `10,000`, `9,000`, `8,000` tokens; Prefix Tree seeded at `14,000.0` remaining tokens), each generating **`12,288` output tokens**.
  - **36 Short Verification Requests**: `r2e_verify_{0..3}` (`256–400` input tokens; Prefix Tree seeded at `160.0` remaining tokens), each generating **`64` output tokens**.
- **Output-to-Short Ratio**: `12,288 : 64` (**`192 : 1`**).
- **Exact Workload Totals (Identical in Both Suites)**:
  - Total Input Tokens: **`127,908`**
  - Total Output Tokens: **`149,760`** (`12 × 12,288 + 36 × 64`)

---

## 2. Experimental Results

### 2.1 Asymmetric-TP Smoke Verification

Prior to running the high-concurrency benchmark on the same 7-NPU deployment, both asymmetric and symmetric Mooncake KV transfer paths were verified end-to-end (`max_new_tokens=32`):

- `TP2 -> TP1` (`p0 -> d0`, `tp=1`): `7.47s`, `out=32` tokens
- `TP2 -> TP2` (`p1 -> d1`, `tp=2`): `7.18s`, `out=32` tokens

### 2.2 High-Concurrency Benchmark Comparison (`48` Reqs, `149,760` Output Tokens)

| Metric | `BASELINE_RR_PD` | `UPGRADED_PD_CMLFQ` | Delta / Improvement |
| --- | --- | --- | --- |
| **Total Input / Output Tokens** | `127,908` / **`149,760`** | `127,908` / **`149,760`** | **Strictly matched (0 variance)** |
| **End-to-End Wall Time (`wall_s`)** | `577.90s` | **`348.93s`** | **`+39.62%` (`-228.97s`)** |
| **Cluster Output Throughput (`out_tok_s`)** | `259.14 tok/s` | **`429.20 tok/s`** | **`+65.62%`** |
| **Overall Mean Latency (`mean_lat`)** | `142.94s` | **`85.69s`** | **`+40.05%`** |
| **Overall P50 Latency (`p50_lat`)** | `1.38s` | **`1.20s`** | **`+13.38%`** |
| **Overall P99 Latency (`p99_lat`)** | `569.52s` | **`340.54s`** | **`+40.21%`** |
| **Long-Tail Mean Latency (`12,288` tok)** | `567.92s` | **`339.16s`** | **`+40.28%` (`-228.76s`)** |
| **Long-Tail P50 Latency (`12,288` tok)** | `568.73s` | **`339.89s`** | **`+40.24%`** |
| **Long-Tail P99 Latency (`12,288` tok)** | `569.52s` | **`340.54s`** | **`+40.21%`** |
| **Short Mean Latency (`64` tok)** | `1.28s` | **`1.20s`** | **`+6.65%`** |
| **Short P99 Latency (`64` tok)** | `2.15s` | **`1.38s`** | **`+35.66%`** |
| **Long-Tail D-Side Distribution (`long_d_dist`)** | `{'d0': 12}` (`TP1`) | **`{'d1': 12}` (`TP2`)** | 100% steered to high-TP decode |
| **Short D-Side Distribution (`short_d_dist`)** | `{'d1': 24, 'd0': 12}` | **`{'d0': 36}` (`TP1`)** | 100% isolated on low-TP decode |
| **P-Side Distribution (`p_dist`)** | `{'p0': 24, 'p1': 24}` | `{'p0': 39, 'p1': 9}` | Cache affinity + burst overflow |
| **P-Side Prefix Reuse Hits (`reuse_hits`)** | `0 / 48` | **`40 / 48`** | `83.3%` prefix reuse hit rate |
| **D-Side Long-Tail Routed (`long_tail_routed`)** | `0 / 48` | **`12 / 48`** | `100%` long-tail detection |

### 2.3 Scaling Effect Across Concurrency & Sequence Length

Comparing the smaller `24`-request (`4096` vs `64`) heterogeneous-TP run against the scaled `48`-request (`12288` vs `64`, `0.2s` stagger) run on the exact same `2P(TP2) + 2D(d0=TP1, d1=TP2)` setup shows super-linear benefit under heavier load:

| Heterogeneous-TP Workload | Wall Time Reduction | Throughput Gain (`out_tok_s`) | Long-Tail Mean Reduction | Short P99 Reduction |
| --- | --- | --- | --- | --- |
| **24 reqs · `4096` vs `64` (`0.5s` stagger, `25,728` out)** | `+24.07%` (`113.23s -> 85.98s`) | `+31.69%` (`227.21 -> 299.22 tok/s`) | `+25.51%` | `+27.51%` |
| **48 reqs · `12288` vs `64` (`0.2s` stagger, `149,760` out)** | **`+39.62%` (`577.90s -> 348.93s`)** | **`+65.62%` (`259.14 -> 429.20 tok/s`)** | **`+40.28%`** | **`+35.66%`** |

### 2.4 Why Gains Amplify Under Higher Concurrency

1. **Avoiding the KV Capacity & HBM Bandwidth Cliff on `d0 (TP1)`**:  
   All 12 concurrent long-tail requests require `~18–24K` total sequence context each (`8K–12K` input + `12,288` output), approaching `~260K` tokens concurrently. Blind Round-Robin (`BASELINE_RR_PD`) landed all 12 long-tail requests on `d0 (TP1)`, saturating its `260,096`-token KV budget and single-NPU HBM bandwidth (`~568s` per long-tail request). `UPGRADED_PD_CMLFQ` steered all 12 long-tail requests to `d1 (TP2)` with `629,376` KV tokens and 2× HBM bandwidth, cutting long-tail mean/P99 latency by **`>40%`** and boosting cluster output throughput by **`+65.62%`**.
2. **Low-TP Isolation Protects Short-Request Tail Latency**:  
   Even though `UPGRADED_PD_CMLFQ` routed all 36 short requests to the slower `d0 (TP1)` engine (`short_d_dist={'d0': 36}` vs Baseline sending 24 short requests to `d1 (TP2)`), removing long-tail interference kept `d0` uncontested and reduced short-request P99 latency from `2.15s` down to **`1.38s` (`+35.66%`)**.
3. **P-Side Prefix Affinity + Dynamic Spillover**:  
   With `0.2s` stagger across 4 shared repository prefixes, `UPGRADED_PD_CMLFQ` achieved `40/48` P-side prefix cache reuse hits while dynamically spilling 9 burst requests to `p1`.

# Scheduling measurements for the Qwen3-14B reference run

Job 2069830 trained on 9,600 trajectories in 100 successful updates on four nodes, each with four A800 80 GB GPUs. Update numbers below start at one. The [per-update table](reference-updates.csv) records which replicas trained each batch.

## Why the four remaining GPUs have a capacity of 192

The lending threshold uses the number of **unfinished trajectories in the current batch**. The capacity setting limits the number of **outstanding trajectories across the surviving generation services**. The reference configuration uses a threshold of 80 and a capacity of 192 when four TP1 services remain.

A separate, generation-only calibration on four A800 GPUs (job 2067589) swept capacities from 32 to 256. The three trials below used the same 832 prompt/sample pairs, in 208 groups of four. The sustained rate counts groups completed between trajectory completions 128 and 512. The whole-trial rate includes filling and draining the request queues.

| Shared capacity | Sustained groups/s | Whole-trial groups/s | Failed trajectories |
| ---: | ---: | ---: | ---: |
| 192 | 0.691 | 0.514 | 0 |
| 224 | 0.606 | 0.531 | 0 |
| 256 | 0.622 | 0.524 | 0 |

The training preset uses 192 because it delivered the highest sustained group rate among the tested settings. The 224 and 256 trials also completed successfully.

## Placement and GPU loans

The global resource planner (GRP) started with one four-GPU Core and seven generation services. It submitted 19 online layout evaluations. The first 11 recorded decisions kept the current layout. Detailed planner history ends after update 60. The service and device traces show that training used the same hosts throughout.

The elastic hybrid pool borrowed eight GPUs during updates 1 and 11, each time forming two TP4 training replicas. Both replicas claimed work from the same Core producer in every update. The first loan ended after update 10 when the next batch still needed 87 trajectories, above the retention threshold of 80. The second ended after the final update. The Core trained 844 groups. The Hybrid that borrowed the TP4 service trained 788, and the Hybrid that borrowed the two TP2 services trained 768.

At each update the two Hybrids delivered accumulated gradients for their own samples. All four Core ranks merged their corresponding shards before the single Adam commit. For 98 retained revisions, the four surviving services installed the new weights. For revisions 10 and 100 all seven services installed them, for a total of 406 service receipts across revisions 1–100.

## Generation routing and observed load

The CMLFQ cost scheduler used length buckets, service load and prefix recomputation. Four TP1 services handled 42,865 of 42,966 successful generation HTTP calls (99.76%). Those counts include training, prefetch and held-out evaluation. Service logs record which endpoint handled each call. They lack a shared per-turn ID for measuring how often a trajectory migrated between endpoints.

The four TP1 services had queued requests in 184 of 3,049 per-service observations (6.03%). The largest single-service queue held 29 requests. In the first 60 updates the pipeline recorded up to 167 running rollouts, above the full-layout setting of 96 and within the borrowed-layout allowance of 192.

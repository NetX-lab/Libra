# Qwen3-14B with two waterlevel Hybrid replicas

Run 100 GRPO updates on four Slurm nodes with four 80 GB GPUs per node. One four-GPU Megatron-Core learner owns Adam. The other twelve GPUs initially serve generation with one TP4, two TP2 and four TP1 vLLM instances. As rollout groups become ready, the learner can borrow the TP4 service and the two TP2 services to form two additional TP4 training replicas. They claim distinct groups and send gradients back to the learner over NCCL. [Example preset](../../configs/r2e_qwen3_14b_16gpu_waterlevel.yaml)

Each update uses 96 trajectories in 24 groups of four. When at most 80 trajectories remain unfinished in the current batch, the waterlevel policy can borrow GPUs. At the end of the update it checks the next batch against the retention threshold of 80. With both replicas borrowed, four TP1 services keep generating with an allowance of 192 outstanding trajectories. This value was measured with four A800-SXM4-80GB GPUs on this multi-turn workload. The other two surviving layouts have allowances of 80 and 64. Each vLLM service keeps its own 96-sequence limit.

## Prepare the model and tasks

The reference run used PyTorch 2.7.0, vLLM 0.9.2, Megatron-Core 0.14.0 and Transformers 4.51.1. Activate Libra's GPU environment on a shared path and stage the Hugging Face Qwen3-14B weights and tokenizer on storage visible to every node. The launcher uses local model files in offline mode. [Environment setup](../../docs/env_creation.md) · [Megatron-Core setup](../../docs/megatron_core_backend.md) · [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B)

Run the following commands from the repository root. Set `SHARED` to your shared work directory. The data preparation command reads the two `dev_100pr_v1-*.parquet` shards from the R2E-Gym Lite dataset and creates a new JSONL file. It requires PyArrow. [R2E-Gym Lite](https://huggingface.co/datasets/R2E-Gym/R2E-Gym-Lite)

```bash
export SHARED=/path/to/shared/work
export MODEL="$SHARED/models/Qwen3-14B"
export TASKS="$SHARED/r2e-lite-dev-100pr-v1.jsonl"
hf download R2E-Gym/R2E-Gym-Lite --repo-type dataset \
  --include 'data/dev_100pr_v1-*.parquet' --local-dir "$SHARED/r2e-lite"
python examples/r2e_qwen3_14b_waterlevel/prepare_tasks.py "$SHARED/r2e-lite/data" "$TASKS"
```

Each JSON line carries a repository name (`repo_name`), commit identifier (`commit_hash`), generation `prompt`, reference issue (`task_text`), `expected_output_json` and `modified_files`. Rows are sorted by repository and commit. The launcher shuffles the 1,000 distinct tasks with seed 42, trains on the first 800 and evaluates on the next 20. The workflow scores generated issue descriptions with the issue validator and allows up to six turns.

## Plan and launch

The bundled profile contains 960 measured trajectories from ten earlier 96-trajectory updates on the same Qwen3-14B R2E workload. Each row preserves the input, generated and training-sequence lengths in tokens, the number of generation turns and the token positions of any tool returns. These quantities let GRP estimate per-call context and decode lengths while retaining the full sequence length for training. The file contains only numeric measurements, in their original order. [Startup length profile](startup-lengths.jsonl)

Use this file for both commands below to reproduce the reference startup plan. To plan for another workload, supply its measured `length-profile.jsonl` with the same flag. Omitting the flag makes the launcher estimate a profile from the task index and local tokenizer.

```bash
export REPO="$(pwd -P)"
export PYTHON="$(command -v python)"
export PROFILE="$REPO/examples/r2e_qwen3_14b_waterlevel/startup-lengths.jsonl"
export RUN="$SHARED/runs/qwen3-14b-waterlevel-100"
export CONFIG="$REPO/configs/r2e_qwen3_14b_16gpu_waterlevel.yaml"
mkdir -p "$(dirname "$RUN")"
unset RL_TRAIN_START_STEP RL_INITIAL_MODEL_VERSION
```

Inside a four-node allocation, preview the placement with a fresh run directory. The launcher queries `scontrol` for the allocated hosts. Plan-only mode writes `planned.yaml` and `placement.json` and exits before starting any services.

```bash
bash scripts/submit_r2e_qwen3_14b_16gpu.slurm --source "$REPO" \
  --model "$MODEL" --tasks "$TASKS" --config "$CONFIG" \
  --run-dir "${RUN}-plan" --history-jsonl "$PROFILE" --plan-only
```

Submit training with the same input paths and a new run directory. Slurm reads the node, GPU, CPU and memory requests from the launcher. Add your site's account and partition options to `sbatch` as needed.

```bash
sbatch --time=08:00:00 scripts/submit_r2e_qwen3_14b_16gpu.slurm --source "$REPO" \
  --model "$MODEL" --tasks "$TASKS" --config "$CONFIG" \
  --run-dir "$RUN" --history-jsonl "$PROFILE"
```

## Check the result

```bash
python examples/r2e_qwen3_14b_waterlevel/check_run.py "$RUN"
```

The checker reads the original placement, the four Core rank traces, the final rollout installation receipts and the six evaluation reports. It checks 24 unique groups per update, gradient sample counts against groups claimed by each Hybrid, one optimizer revision per update on all four ranks, and installation of revision 100 across the final serving layout. It also checks whether both Hybrids contributed in the same update and at least one claimed another group. Evaluation uses the same 20 tasks at revisions 0, 20, 40, 60, 80 and 100.

The checker reports how often both Hybrids contributed and lists the measured held-out means so runs can be compared on the same cohort. Loan timing, the division of groups and rewards depend on the inputs and hardware. Inspect `phases/phase_trace_rank0.jsonl` for the withdrawal and return events, `rollouts/` for service queues, and `logs/eval/` for per-task rewards.

## Reference run

Job 2069830 records the planner decisions, GPU loans, service installations and generation load. A separate four-GPU calibration explains the shared capacity used in the run. [Scheduling measurements and calibration](reference-mechanisms.md)

With four nodes of four A800 80 GB GPUs, the reference run completed 100 updates. Each update consumed 24 distinct groups. Across all 2,400 groups, the Core processed 844, the Hybrid borrowing the TP4 service processed 788, and the Hybrid borrowing the two TP2 services processed 768. Both Hybrids contributed in every update. The pool returned all eight borrowed GPUs after updates 10 and 100. All seven generation services acknowledged revision 100.

The 100-update loop took 8,941.8 seconds. Subtracting the five intervals from synchronous publication completion to the corresponding held-out report gives about 6,843.6 seconds, or 68.44 seconds per update (median 59.06). The revision-zero evaluation preceded the loop. The reported mean reward on the same 20 held-out tasks was 0.3105 at revision zero and 0.4489 at revision 100. These are observations from one natural run. The per-update table includes group ownership, post-update action, publication target count, evaluation-excluded wall time and periodic rewards. [Reference updates](reference-updates.csv)

![Stacked bars showing elapsed time and complete groups processed by each worker for updates 1 through 100](reference-training.png)

Read the two panels vertically for the same update. The blue segment from the first complete group to the full batch includes any training that overlaps group collection. The green segment continues from full batch to the Adam update. Publication time ends at the next update boundary when the two overlap. The lower panel shows how the Core and the two Hybrids divided the 24 groups. Rebuild the figure from the CSV with Matplotlib by running `python examples/r2e_qwen3_14b_waterlevel/plot_reference.py` from the repository root.

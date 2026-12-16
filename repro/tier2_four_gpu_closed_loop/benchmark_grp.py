#!/usr/bin/env python3
"""GRP (Global Resource Planner) 2-Phase Benchmark for 8x H20 / Tier 2.

Verifies Global Resource Planner across two phases:
  Phase 1: Runs `PreflightPlanner` / `TwoLevelNestedOptimizer` over 8 H20-3e GPUs
           with `Qwen/Qwen3-4B` architecture specs and representative DAPO
           length quantiles, and compares analytical costs of:
             - fixed_4train_4rollout_tp1        (4 train reserved, 4x TP=1 rollout)
             - fixed_2train_6rollout_tp2        (2 train reserved, 3x TP=2 rollout)
             - grp_optimal_1train_7rollout_hetero (1 train, TP=[1,2,4] hetero + C-MLFQ)
  Phase 2: Materializes and executes all three 8-GPU closed-loop allocations on
           real `vLLM` + `AsyncRLTrainer` (`--dry-run` validates configs via
           `AsyncRLConfig.from_yaml` and writes `launch_plan.json` + `grp_summary.json`
           without spawning GPU processes).

Usage:
  # Local CPU dry-run (Phase 1 planning + Phase 2 config/plan verification):
  python repro/tier2_four_gpu_closed_loop/benchmark_grp.py --dry-run \\
      --output-dir /tmp/grp_dry_run

  # Real 8x GPU benchmark:
  python repro/tier2_four_gpu_closed_loop/benchmark_grp.py \\
      --model Qwen/Qwen3-4B \\
      --output-dir ./logs/tier2_8gpu_grp
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import AsyncRLConfig
from infra.cost_model.optimizer import (
    RequestInfo,
    RolloutClusterConfig,
    TrainParallelConfig,
)
from infra.cost_model.preflight_planner import PreflightPlanner
from repro.tier2_four_gpu_closed_loop import launch_4gpu

DEFAULT_MODEL = "Qwen/Qwen3-4B"
DEFAULT_CONFIG = (
    REPO_ROOT / "repro" / "tier2_four_gpu_closed_loop" / "config_8gpu_qwen3_4b.yaml"
)


@dataclass(frozen=True)
class GRPAllocationSpec:
    name: str
    reserved_train_gpus: int
    rollout_gpus: int
    rollout_instances: tuple[tuple[str, tuple[int, ...]], ...]
    policy: str
    prefix_affinity: bool
    description: str
    load_metric: str = "requests"
    kv_capacity_tokens_by_tp: tuple[tuple[int, int], ...] = ()


GRP_ALLOCATIONS: tuple[GRPAllocationSpec, ...] = (
    GRPAllocationSpec(
        name="fixed_4train_4rollout_tp1",
        reserved_train_gpus=4,
        rollout_gpus=4,
        rollout_instances=(
            ("tp1_0", (4,)),
            ("tp1_1", (5,)),
            ("tp1_2", (6,)),
            ("tp1_3", (7,)),
        ),
        policy="round_robin",
        prefix_affinity=True,
        description="Static 4 train (GPUs 0-3) / 4x TP=1 rollout (GPUs 4-7), round_robin + prefix_affinity",
    ),
    GRPAllocationSpec(
        name="fixed_2train_6rollout_tp2",
        reserved_train_gpus=2,
        rollout_gpus=6,
        rollout_instances=(
            ("tp2_0", (2, 3)),
            ("tp2_1", (4, 5)),
            ("tp2_2", (6, 7)),
        ),
        policy="least_connections",
        prefix_affinity=True,
        description="Static 2 train (GPUs 0-1) / 3x TP=2 rollout (GPUs 2-7), least_connections + prefix_affinity",
    ),
    GRPAllocationSpec(
        name="grp_optimal_1train_7rollout_hetero",
        reserved_train_gpus=1,
        rollout_gpus=7,
        rollout_instances=(
            ("tp1", (1,)),
            ("tp2", (2, 3)),
            ("tp4", (4, 5, 6, 7)),
        ),
        policy="cmlfq_cost",
        prefix_affinity=False,
        description="GRP optimal 1 train (GPU 0) / TP=[1,2,4] hetero rollout (GPUs 1-7) + cmlfq_cost",
    ),
)

ABLATION_4STAGE_ALLOCATIONS: tuple[GRPAllocationSpec, ...] = (
    GRPAllocationSpec(
        name="static_uniform_4t_4r_tp1",
        reserved_train_gpus=4,
        rollout_gpus=4,
        rollout_instances=(
            ("tp1_0", (4,)),
            ("tp1_1", (5,)),
            ("tp1_2", (6,)),
            ("tp1_3", (7,)),
        ),
        policy="round_robin",
        prefix_affinity=True,
        description="Static-Uniform: 4 FSDP Train (GPUs 0-3) / 4x TP=1 Rollout (GPUs 4-7), round_robin",
    ),
    GRPAllocationSpec(
        name="planner_homo_2t_6r_tp2",
        reserved_train_gpus=2,
        rollout_gpus=6,
        rollout_instances=(
            ("tp2_0", (2, 3)),
            ("tp2_1", (4, 5)),
            ("tp2_2", (6, 7)),
        ),
        policy="round_robin",
        prefix_affinity=True,
        description="+Planner (Homo): 2 FSDP Train (GPUs 0-1) / 3x TP=2 Rollout (GPUs 2-7), round_robin",
    ),
    GRPAllocationSpec(
        name="planner_hetero_1t_7r_kv_lc",
        reserved_train_gpus=1,
        rollout_gpus=7,
        rollout_instances=(
            ("tp1", (1,)),
            ("tp2", (2, 3)),
            ("tp4", (4, 5, 6, 7)),
        ),
        policy="least_connections",
        prefix_affinity=False,
        description="+Planner (Hetero): 1 Train (GPU 0) / TP=[1,2,4] Rollout (GPUs 1-7), capacity-aware kv_tokens LC",
        load_metric="kv_tokens",
        kv_capacity_tokens_by_tp=((1, 6144), (2, 12288), (4, 49152)),
    ),
    GRPAllocationSpec(
        name="libra_full_1t_7r_cmlfq_cost",
        reserved_train_gpus=1,
        rollout_gpus=7,
        rollout_instances=(
            ("tp1", (1,)),
            ("tp2", (2, 3)),
            ("tp4", (4, 5, 6, 7)),
        ),
        policy="cmlfq_cost",
        prefix_affinity=False,
        description="Monza: 1 Train (GPU 0) / TP=[1,2,4] Rollout (GPUs 1-7), cmlfq_cost",
    ),
)

E2E_2WAY_ALLOCATIONS: tuple[GRPAllocationSpec, ...] = (
    ABLATION_4STAGE_ALLOCATIONS[0],
    ABLATION_4STAGE_ALLOCATIONS[3],
)

SUITE_MAP: dict[str, tuple[GRPAllocationSpec, ...]] = {
    "grp3": GRP_ALLOCATIONS,
    "ablation4": ABLATION_4STAGE_ALLOCATIONS,
    "e2e2": E2E_2WAY_ALLOCATIONS,
}


def run_phase1_preflight(config_path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Run PreflightPlanner and evaluate all three 8-GPU GRP allocations."""
    cfg = AsyncRLConfig.from_yaml(str(config_path))
    cfg.global_resource_planner.allowed_train_tp = [1]
    cfg.global_resource_planner.allowed_train_pp = [1]
    cfg.global_resource_planner.micro_batch_sizes = [1]

    # Representative skewed DAPO multi-turn length profile (4 quartiles, 16 rollouts).
    history = [
        {"prompt_length": 512, "response_length": [128, 384, 1536, 4096][i % 4]}
        for i in range(16)
    ]

    preflight = PreflightPlanner(cfg)
    result = preflight.run(history)
    best_plan = result.applied_plan.to_dict() if result.applied_plan else {}

    optimizer = preflight.planner.optimizer
    evaluator = preflight.planner.evaluator
    reqs = [
        RequestInfo(
            prompt_length=h["prompt_length"],
            gen_length=h["response_length"],
            training_length=h["prompt_length"] + h["response_length"],
        )
        for h in history
    ]
    seq_lens = [h["prompt_length"] + h["response_length"] for h in history]

    plan_evals: dict[str, Any] = {}
    baseline_t_global: float | None = None
    for spec in GRP_ALLOCATIONS:
        tp_list = sorted([len(gpus) for _, gpus in spec.rollout_instances], reverse=True)
        train_cfg = TrainParallelConfig(
            tp=1, ep=1, pp=1, dp=spec.reserved_train_gpus, b_micro=1
        )
        rollout_cfg = RolloutClusterConfig(tp_list=tp_list)
        t_train, _ = evaluator.evaluate_training(train_cfg, len(history), seq_lens)
        t_rollout, _ = optimizer.evaluate_fixed_rollout_config(rollout_cfg, reqs)
        t_global = max(t_train, t_rollout)
        if baseline_t_global is None:
            baseline_t_global = t_global
        speedup = baseline_t_global / max(t_global, 1e-9)
        improvement_pct = (baseline_t_global - t_global) / max(baseline_t_global, 1e-9) * 100.0
        plan_evals[spec.name] = {
            "reserved_train_gpus": spec.reserved_train_gpus,
            "rollout_gpus": spec.rollout_gpus,
            "rollout_tp_list": tp_list,
            "predicted_t_train_s": round(t_train, 6),
            "predicted_t_rollout_s": round(t_rollout, 6),
            "predicted_t_global_s": round(t_global, 6),
            "predicted_speedup_vs_4train_4rollout": round(speedup, 3),
            "predicted_time_reduction_pct": round(improvement_pct, 2),
        }

    return {
        "preflight_applied": bool(result.applied),
        "best_plan": best_plan,
        "n_configs_explored": int(
            getattr(result.decision.optimization_result, "n_configs_explored", 0)
        ),
        "optimization_time_ms": round(
            float(
                getattr(result.decision.optimization_result, "optimization_time_ms", 0.0)
            ),
            3,
        ),
        "plan_evaluations": plan_evals,
    }


def _max_num_seqs_for_tp(tp_size: int) -> int:
    if tp_size <= 1:
        return 1
    if tp_size == 2:
        return 2
    return 16


def build_grp_allocation_plan(
    spec: GRPAllocationSpec,
    *,
    output_dir: Path,
    dataset_path: Path,
    model_path: str | None,
    steps: int | None,
    batch_size: int | None,
    n_samples: int,
    sync_interval: int | None,
    seed: int,
    base_port: int,
    gpu_memory_utilization: float | None,
    max_model_len: int | None,
    max_new_tokens: int | None,
    python_bin: str,
    multi_gpu_train: bool = False,
) -> dict[str, Any]:
    """Build a launch_4gpu-compatible run plan for one 8-GPU GRP allocation."""
    # Start from launch_4gpu's verified 8-GPU base plan, then rewire topology & directory.
    plan = deepcopy(
        launch_4gpu.build_run_plan(
            mode="8gpu",
            policy=spec.policy,
            gpus=list(range(8)),
            output_dir=output_dir,
            dataset_path=dataset_path,
            model_path=model_path,
            steps=steps,
            batch_size=batch_size,
            n_samples=n_samples,
            sync_interval=sync_interval,
            seed=seed,
            base_port=base_port,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            max_new_tokens=max_new_tokens,
            python_bin=python_bin,
        )
    )

    run_dir = output_dir / f"{spec.name}_{seed}"
    config_path = run_dir / "config.yaml"
    control_dir = run_dir / "control"
    tree_path = run_dir / "tree.json"
    kv_storage_dir = None

    active_train_gpus = spec.reserved_train_gpus if (multi_gpu_train and spec.reserved_train_gpus > 1) else 1
    train_gpus_list = list(range(active_train_gpus))

    plan["run_dir"] = str(run_dir)
    plan["config_path"] = str(config_path)
    plan["policy"] = spec.policy
    plan["kv_storage_dir"] = None
    plan["grp_allocation"] = {
        "name": spec.name,
        "description": spec.description,
        "reserved_train_gpus": spec.reserved_train_gpus,
        "active_train_gpus": active_train_gpus,
        "rollout_gpus": spec.rollout_gpus,
        "prefix_affinity": spec.prefix_affinity,
    }

    cfg = plan["config"]
    cfg["train_gpus"] = active_train_gpus
    cfg["train_dp_size"] = active_train_gpus
    cfg["rollout_gpus"] = spec.rollout_gpus
    cfg["log_dir"] = str(run_dir)
    cfg["history_output_dir"] = str(run_dir / "history")
    cfg["history_experiment_name"] = f"tier2_8gpu_{spec.name}"
    shm_root = Path("/dev/shm")
    cfg["sync_path"] = (
        str(shm_root / "libra_tier2_8gpu" / f"{spec.name}_{seed}" / "weights")
        if shm_root.exists()
        else str(run_dir / "weights")
    )
    cfg["rollout_weight_sync_control_dir"] = str(control_dir)

    env_over = dict(plan.get("env_overrides") or {})
    env_over["BENCH_RUN_DIR"] = str(run_dir)
    env_over["FSDP_PROGRESS_DIR"] = (
        str(shm_root / "libra_tier2_8gpu" / f"{spec.name}_{seed}" / "progress")
        if shm_root.exists()
        else str(run_dir / "progress")
    )
    existing_pp = [p for p in str(env_over.get("PYTHONPATH", "")).split(os.pathsep) if p]
    for extra in str(os.environ.get("PYTHONPATH", "")).split(os.pathsep):
        if extra and extra not in existing_pp:
            existing_pp.append(extra)
    if existing_pp:
        env_over["PYTHONPATH"] = os.pathsep.join(existing_pp)
    plan["env_overrides"] = env_over

    hetero = cfg["heterogeneous_rollout"]
    hetero["total_gpus"] = spec.rollout_gpus
    hetero["scheduling"] = launch_4gpu._scheduling_block(
        spec.policy,
        run_dir,
        "recompute",
        "8gpu",
        int(hetero.get("max_model_len", 6144)),
    )
    hetero["scheduling"]["prefix_affinity"] = spec.prefix_affinity
    if spec.load_metric != "requests":
        hetero["scheduling"]["load_metric"] = spec.load_metric
    if spec.kv_capacity_tokens_by_tp:
        hetero["scheduling"]["kv_capacity_tokens_by_tp"] = {
            int(tp): int(cap) for tp, cap in spec.kv_capacity_tokens_by_tp
        }
    hetero["scheduling"]["cmlfq_tree_path"] = str(tree_path)

    effective_model = model_path or str(plan.get("model") or cfg.get("model_name") or "Qwen/Qwen3-4B")
    eff_max_model_len = int(hetero.get("max_model_len", 6144))
    eff_gpu_util = float(hetero.get("gpu_memory_utilization", 0.75))

    instances = []
    rollout_specs = []
    for idx, (inst_id, gpus_tuple) in enumerate(spec.rollout_instances):
        gpus_list = list(gpus_tuple)
        tp = len(gpus_list)
        port = base_port + idx
        health_url = f"http://127.0.0.1:{port}/health"
        log_path = run_dir / f"vllm_{inst_id}.log"
        instances.append(
            {
                "instance_id": inst_id,
                "tp": tp,
                "gpus": gpus_list,
                "host": "127.0.0.1",
                "port": port,
            }
        )
        rollout_specs.append(
            {
                "instance_id": inst_id,
                "tp": tp,
                "gpus": gpus_list,
                "cuda_visible_devices": ",".join(str(g) for g in gpus_list),
                "port": port,
                "health_url": health_url,
                "log_path": str(log_path),
                "command": launch_4gpu._vllm_supervisor_command(
                    python_bin,
                    instance_id=inst_id,
                    control_dir=control_dir,
                    health_url=health_url,
                    initial_model=effective_model,
                    port=port,
                    tp_size=tp,
                    vllm_dtype=str(plan.get("vllm_dtype", "bfloat16")),
                    max_model_len=eff_max_model_len,
                    gpu_memory_utilization=eff_gpu_util,
                    max_num_seqs=_max_num_seqs_for_tp(tp),
                    seed=seed,
                    kv_storage_dir=kv_storage_dir,
                    enable_cuda_graphs=True,
                ),
            }
        )

    hetero["instances"] = instances
    plan["rollout_specs"] = rollout_specs
    plan["train_spec"]["gpus"] = train_gpus_list
    plan["train_spec"]["cuda_visible_devices"] = ",".join(str(g) for g in train_gpus_list)
    plan["train_spec"]["log_path"] = str(run_dir / "train.log")
    if active_train_gpus > 1:
        plan["train_spec"]["env_overrides"] = {}
        plan["train_spec"]["command"] = [
            python_bin,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={active_train_gpus}",
            "--master_port",
            str(base_port + 50),
            str(REPO_ROOT / "scripts" / "benchmark_scheduler_train.py"),
            "--config",
            str(config_path),
        ]
    else:
        plan["train_spec"]["command"] = [
            python_bin,
            str(REPO_ROOT / "scripts" / "benchmark_scheduler_train.py"),
            "--config",
            str(config_path),
        ]
    return plan


def _is_completed_run(run_dir: Path, expected_steps: int) -> bool:
    completed_path = run_dir / "completed.json"
    steps_path = run_dir / "steps.jsonl"
    if not completed_path.exists() or not steps_path.exists():
        return False
    rows = [
        line for line in steps_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    return len(rows) >= expected_steps


def _parse_run_metrics(run_dir: Path, spec: GRPAllocationSpec) -> dict[str, Any]:
    steps_path = run_dir / "steps.jsonl"
    rows = [
        json.loads(line)
        for line in steps_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    stats_list = [r.get("stats", r) for r in rows]
    step_times = [float(s.get("step_time", s.get("step_time_s", 0.0))) for s in stats_list]
    rollout_times = [float(s.get("rollout_time", s.get("rollout_time_s", 0.0))) for s in stats_list]
    train_times = [float(s.get("train_time", s.get("train_time_s", 0.0))) for s in stats_list]
    weight_sync_times = [float(s.get("weight_sync_time", 0.0)) for s in stats_list]
    wall_s = sum(step_times)

    completed_path = run_dir / "completed.json"
    total_elapsed_s = wall_s
    if completed_path.exists():
        try:
            comp = json.loads(completed_path.read_text(encoding="utf-8"))
            if "start" in comp and "end" in comp:
                total_elapsed_s = float(comp["end"]) - float(comp["start"])
        except Exception:
            pass

    total_rollouts = sum(
        int(s.get("n_trajectories", 0) or s.get("rollout_count", 0) or s.get("accepted_rollouts", 0))
        for s in stats_list
    )
    total_generated_tokens = sum(int(r.get("generated_tokens", 0)) for r in rows)

    control_dir = run_dir / "control"
    ack_files = sorted(control_dir.glob("*ack*.json")) if control_dir.exists() else []
    ack_count = 0
    for af in ack_files:
        try:
            payload = json.loads(af.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and (
                payload.get("reload_method") == "inplace"
                or payload.get("version") is not None
                or payload.get("status") in {"ok", "reloaded", "acked"}
            ):
                ack_count += 1
        except Exception:
            pass

    inplace_log_acks = 0
    for vllm_log in run_dir.glob("vllm_*.log"):
        text = vllm_log.read_text(encoding="utf-8", errors="ignore")
        if "inplace" in text.lower() or "reload" in text.lower():
            inplace_log_acks += 1

    per_step = []
    for i, r in enumerate(rows):
        s_stats = stats_list[i]
        st = float(step_times[i])
        gt = int(r.get("generated_tokens", 0))
        per_step.append(
            {
                "step": int(r.get("step", i)),
                "step_time_s": round(st, 3),
                "rollout_time_s": round(rollout_times[i], 3),
                "train_time_s": round(train_times[i], 3),
                "weight_sync_time_s": round(weight_sync_times[i], 3),
                "generated_tokens": gt,
                "tokens_per_s": round(gt / max(st, 1e-6), 2),
                "reward_mean": round(float(s_stats.get("reward_mean", 0.0)), 4),
            }
        )

    tok_per_s = round(total_generated_tokens / max(wall_s, 1e-6), 2)
    return {
        "name": spec.name,
        "description": spec.description,
        "run_dir": str(run_dir),
        "reserved_train_gpus": spec.reserved_train_gpus,
        "rollout_gpus": spec.rollout_gpus,
        "rollout_tp_list": [len(g) for _, g in spec.rollout_instances],
        "policy": spec.policy,
        "prefix_affinity": spec.prefix_affinity,
        "steps_completed": len(rows),
        "wall_s": round(wall_s, 3),
        "total_elapsed_s": round(total_elapsed_s, 3),
        "avg_step_s": round(sum(step_times) / max(len(step_times), 1), 3),
        "rollout_sum_s": round(sum(rollout_times), 3),
        "train_sum_s": round(sum(train_times), 3),
        "weight_sync_sum_s": round(sum(weight_sync_times), 3),
        "total_rollouts": total_rollouts,
        "total_generated_tokens": total_generated_tokens,
        "throughput_rollouts_per_min": round(
            total_rollouts / max(wall_s / 60.0, 1e-6), 3
        ),
        "tokens_per_s": tok_per_s,
        "throughput_tok_s": tok_per_s,
        "per_step": per_step,
        "reload_ack_files": len(ack_files),
        "reload_ack_count": ack_count,
        "vllm_logs_with_reload": inplace_log_acks,
    }


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = Path(args.dataset)
    python_bin = args.python_bin or sys.executable

    suite_name = getattr(args, "suite", "grp3")
    suite_specs = SUITE_MAP[suite_name]
    phase1 = run_phase1_preflight(DEFAULT_CONFIG)

    selected_specs = [
        spec
        for spec in suite_specs
        if not args.plans or spec.name in args.plans
    ]
    if not selected_specs:
        raise ValueError(f"No matching plans in {args.plans}")

    materialized_plans: dict[str, Any] = {}
    run_results: dict[str, Any] = {}

    for spec in selected_specs:
        plan = build_grp_allocation_plan(
            spec,
            output_dir=output_dir,
            dataset_path=dataset_path,
            model_path=None if args.dry_run and args.model == DEFAULT_MODEL else args.model,
            steps=args.steps,
            batch_size=args.batch_size,
            n_samples=args.n_samples,
            sync_interval=args.sync_interval,
            seed=args.seed,
            base_port=args.base_port,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
            max_new_tokens=args.max_new_tokens,
            python_bin=python_bin,
            multi_gpu_train=bool(getattr(args, "multi_gpu_train", False)),
        )
        run_dir = Path(plan["run_dir"])
        expected_steps = int(plan["config"].get("total_steps", 4))
        reused = (
            not args.dry_run
            and not args.plan_only
            and not args.force
            and _is_completed_run(run_dir, expected_steps)
        )
        if not reused:
            launch_4gpu.materialize_run_plan(plan)

        # Validate config with AsyncRLConfig.from_yaml (when newly materialized or present).
        cfg_file = Path(plan["config_path"])
        if cfg_file.exists():
            loaded_cfg = AsyncRLConfig.from_yaml(str(cfg_file))
            assert int(loaded_cfg.rollout_gpus) == spec.rollout_gpus
            if not reused:
                assert (
                    bool(loaded_cfg.heterogeneous_rollout.scheduling.prefix_affinity)
                    == spec.prefix_affinity
                )

        materialized_plans[spec.name] = {
            "run_dir": str(run_dir),
            "config_path": plan["config_path"],
            "reserved_train_gpus": spec.reserved_train_gpus,
            "rollout_gpus": spec.rollout_gpus,
            "rollout_tp_list": [s["tp"] for s in plan["rollout_specs"]],
            "rollout_gpu_ids": [s["gpus"] for s in plan["rollout_specs"]],
            "policy": spec.policy,
            "prefix_affinity": spec.prefix_affinity,
            "config_validated": cfg_file.exists(),
        }

        if args.dry_run or args.plan_only:
            continue

        if reused:
            run_results[spec.name] = {
                **_parse_run_metrics(run_dir, spec),
                "reused_completed_run": True,
            }
            continue

        t0 = time.perf_counter()
        launch_4gpu.execute_run_plan(plan, timeout_s=args.timeout_s)
        exec_wall_s = time.perf_counter() - t0
        parsed = _parse_run_metrics(run_dir, spec)
        parsed["exec_wall_s"] = round(exec_wall_s, 3)
        parsed["reused_completed_run"] = False
        run_results[spec.name] = parsed

    if run_results:
        first_name = selected_specs[0].name if selected_specs else ""
        base_res = (
            run_results.get("fixed_4train_4rollout_tp1")
            or run_results.get("static_uniform_4t_4r_tp1")
            or run_results.get(first_name, {})
        )
        base_wall = base_res.get("wall_s")
        for res in run_results.values():
            w = res.get("wall_s") or res.get("exec_wall_s")
            if base_wall and w:
                res["speedup_vs_4train_4rollout"] = round(base_wall / w, 3)
                res["time_reduction_pct_vs_4train_4rollout"] = round(
                    (base_wall - w) / base_wall * 100.0, 2
                )

    summary = {
        "benchmark": "grp_global_resource_planner",
        "dry_run": bool(args.dry_run),
        "plan_only": bool(args.plan_only),
        "phase1_preflight_planning": phase1,
        "phase2_materialized_plans": materialized_plans,
        "phase2_execution_results": run_results,
    }
    summary_path = output_dir / "grp_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="GRP 8-GPU Benchmark")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--dataset", default=str(launch_4gpu.DEFAULT_DATASET))
    parser.add_argument(
        "--output-dir",
        default="/workspace/libra-tier2-eval/runs/h20_8gpu_grp",
    )
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--n-samples", type=int, default=2)
    parser.add_argument("--sync-interval", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base-port", type=int, default=18920)
    parser.add_argument("--gpu-memory-utilization", type=float, default=None)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--timeout-s", type=float, default=2400.0)
    parser.add_argument("--python-bin", default=None)
    parser.add_argument("--suite", choices=("grp3", "ablation4", "e2e2"), default="grp3")
    parser.add_argument("--multi-gpu-train", action="store_true")
    parser.add_argument("--plans", nargs="*", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    summary = run_benchmark(args)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

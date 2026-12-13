#!/usr/bin/env python3
"""Slurm-free Tier 2 single-node end-to-end launcher for 8-GPU / 4-GPU heterogeneous and 1-GPU Colab closed-loop RL.

Supports both the lightweight single-node `qwen3-4b` presets and the long-tail
native `qwen3-32b-longtail` preset (`4 FSDP Train + 7 Rollout [TP=1, TP=2, TP=4]`
on Mode 1 / `4 FSDP Train + 3 Rollout [TP=1, TP=2]` on Mode 2 at standard
`gpu_memory_utilization = 0.80`, `max_model_len = 40960 / 32768`, `max_num_seqs = 48`).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import torch
import yaml


def _build_pythonpath(repo_root: Path, existing: str | None) -> str:
    """Build an order-preserving, deduplicated PYTHONPATH for subprocesses."""
    entries: list[str] = []
    if repo_root.name == "RL_Framework":
        entries.append(str(repo_root.parent))
    entries.append(str(repo_root))
    if existing:
        for item in existing.split(os.pathsep):
            if item:
                entries.append(item)
    deduped = list(dict.fromkeys(entries))
    return os.pathsep.join(deduped)


def _ensure_rl_framework_importable() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    if importlib.util.find_spec("RL_Framework") is None:
        spec = importlib.util.spec_from_file_location(
            "RL_Framework",
            repo_root / "__init__.py",
            submodule_search_locations=[str(repo_root)],
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to locate RL_Framework at {repo_root}")
        module = importlib.util.module_from_spec(spec)
        sys.modules["RL_Framework"] = module
        spec.loader.exec_module(module)
    return repo_root


REPO_ROOT = _ensure_rl_framework_importable()

from RL_Framework.config import AsyncRLConfig  # noqa: E402
from RL_Framework.infra.scheduling.cmlfq_prefix_tree import CausalPrefixTree, Trajectory  # noqa: E402
from RL_Framework.infra.scheduling.cmlfq_tool_state import (  # noqa: E402
    ExecutionStatus,
    PayloadSizeClass,
    ToolReturnState,
)
try:
    from repro.tier2_single_node_e2e.qwen3_32b_longtail import (  # noqa: E402
        seed_qwen3_32b_tree,
        write_qwen3_32b_dataset,
    )
except ImportError:
    from RL_Framework.repro.tier2_single_node_e2e.qwen3_32b_longtail import (  # noqa: E402
        seed_qwen3_32b_tree,
        write_qwen3_32b_dataset,
    )
from RL_Framework.scripts.summarize_scheduler_rl import summarize  # noqa: E402


DEFAULT_DATASET = (
    REPO_ROOT / "repro/tier2_single_node_e2e/sample_data/dapo_math_mini.jsonl"
)
DEFAULT_COST_PROFILE = (
    REPO_ROOT / "repro/tier2_single_node_e2e/sample_data/dapo_cost_profile.json"
)
QWEN3_32B_COST_PROFILE_3TIER = (
    REPO_ROOT
    / "repro/tier2_single_node_e2e/sample_data/dapo_qwen3_32b_cost_profile_3tier.json"
)
QWEN3_32B_COST_PROFILE_2TIER = (
    REPO_ROOT
    / "repro/tier2_single_node_e2e/sample_data/dapo_qwen3_32b_cost_profile_2tier.json"
)

SUPPORTED_PRESETS = ("qwen3-4b", "qwen3-32b-longtail")
EIGHT_GPU_POLICIES = (
    "round_robin",
    "least_connections",
    "la_mlfq",
    "cmlfq",
    "cmlfq_cost",
)
FOUR_GPU_POLICIES = (
    "round_robin",
    "least_connections",
    "la_mlfq",
    "cmlfq",
    "cmlfq_cost",
)
COLAB_POLICIES = ("round_robin", "least_connections")

COLAB_TIER_PRESETS: dict[str, dict[str, Any]] = {
    "t4": {
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "model_arch_yaml": "qwen2.5-3b.yaml",
        "vllm_dtype": "half",
        "fsdp_dtype": "float32",
        "gpu_memory_utilization": 0.30,
        "max_model_len": 1024,
        "max_new_tokens": 256,
        "batch_size": 4,
        "max_num_seqs": 8,
        "sync_interval": 2,
    },
    "l4": {
        "model": "Qwen/Qwen2.5-1.5B-Instruct",
        "model_arch_yaml": "qwen2.5-3b.yaml",
        "vllm_dtype": "bfloat16",
        "fsdp_dtype": "bfloat16",
        "gpu_memory_utilization": 0.35,
        "max_model_len": 1536,
        "max_new_tokens": 384,
        "batch_size": 4,
        "max_num_seqs": 8,
        "sync_interval": 2,
    },
    "a100-40g": {
        "model": "Qwen/Qwen3-1.7B",
        "model_arch_yaml": "qwen2.5-3b.yaml",
        "vllm_dtype": "bfloat16",
        "fsdp_dtype": "bfloat16",
        "gpu_memory_utilization": 0.38,
        "max_model_len": 2048,
        "max_new_tokens": 512,
        "batch_size": 8,
        "max_num_seqs": 16,
        "sync_interval": 2,
    },
    "a100-80g": {
        "model": "Qwen/Qwen3-4B",
        "model_arch_yaml": "qwen3-4b.yaml",
        "vllm_dtype": "bfloat16",
        "fsdp_dtype": "bfloat16",
        "gpu_memory_utilization": 0.38,
        "max_model_len": 2048,
        "max_new_tokens": 512,
        "batch_size": 8,
        "max_num_seqs": 16,
        "sync_interval": 2,
    },
}


def detect_colab_tier() -> str:
    """Detect GPU tier from CUDA compute capability and VRAM (defaults to t4 on CPU/T4)."""
    if not torch.cuda.is_available():
        return "t4"
    props = torch.cuda.get_device_properties(0)
    total_mem_gib = props.total_memory / (1024**3)
    if props.major < 8:
        return "t4"
    if total_mem_gib >= 70.0:
        return "a100-80g"
    if total_mem_gib >= 36.0:
        return "a100-40g"
    if total_mem_gib >= 20.0:
        return "l4"
    return "t4"


def _parse_csv_ints(raw: str) -> list[int]:
    return [int(item.strip()) for item in raw.split(",") if item.strip()]


def parse_gpu_list(
    raw: str | None,
    *,
    mode: str,
    preset: str = "qwen3-4b",
    launch_role: str = "all",
    has_explicit_train_gpus: bool = False,
) -> list[int]:
    """Parse GPU indices from --gpus or CUDA_VISIBLE_DEVICES."""
    if preset == "qwen3-32b-longtail" and mode in ("8gpu", "4gpu"):
        if launch_role == "train-only":
            default_str = "0,1,2,3"
            min_gpus = 4
        elif launch_role == "rollout-only" or has_explicit_train_gpus:
            default_str = "0,1,2,3,4,5,6" if mode == "8gpu" else "0,1,2"
            min_gpus = 7 if mode == "8gpu" else 3
        else:
            default_str = "0,1,2,3,4,5,6,7" if mode == "8gpu" else "0,1,2,3,4,5,6"
            min_gpus = 7
    else:
        default_str = {
            "8gpu": "0,1,2,3,4,5,6,7",
            "4gpu": "0,1,2,3",
            "colab-1gpu": "0",
        }[mode]
        min_gpus = {"8gpu": 8, "4gpu": 4, "colab-1gpu": 1}[mode]

    source = (
        raw
        if raw is not None
        else (os.environ.get("CUDA_VISIBLE_DEVICES") or default_str)
    )
    gpus = _parse_csv_ints(source)
    if len(gpus) < min_gpus:
        raise ValueError(
            f"Mode {mode!r} (preset={preset!r}, role={launch_role!r}) requires at least "
            f"{min_gpus} GPU(s), got {gpus}"
        )
    return gpus


def resolve_policies(
    policy: str,
    mode: str,
    *,
    preset: str = "qwen3-4b",
) -> list[str]:
    """Resolve CLI --policy string into an ordered list of policies to run."""
    if mode == "8gpu":
        if policy == "auto":
            return ["cmlfq_cost"]
        if policy == "all":
            return [
                "round_robin",
                "least_connections",
                "la_mlfq",
                "cmlfq",
                "cmlfq_cost",
            ]
        if policy not in EIGHT_GPU_POLICIES:
            raise ValueError(
                f"Unsupported policy {policy!r} for 8gpu; choose from {EIGHT_GPU_POLICIES} or 'all'"
            )
        return [policy]

    if mode == "4gpu":
        if policy == "auto":
            return ["cmlfq_cost"]
        if policy == "all":
            if preset == "qwen3-32b-longtail":
                return [
                    "round_robin",
                    "least_connections",
                    "la_mlfq",
                    "cmlfq",
                    "cmlfq_cost",
                ]
            return ["round_robin", "least_connections", "cmlfq_cost"]
        if policy not in FOUR_GPU_POLICIES:
            raise ValueError(
                f"Unsupported policy {policy!r} for 4gpu; choose from {FOUR_GPU_POLICIES} or 'all'"
            )
        return [policy]

    if policy == "auto":
        return ["least_connections"]
    if policy == "all":
        return ["round_robin", "least_connections"]
    if policy not in COLAB_POLICIES:
        raise ValueError(
            f"Unsupported policy {policy!r} for colab-1gpu; choose from {COLAB_POLICIES} or 'all'"
        )
    return [policy]


def _scheduling_block(
    policy: str,
    run_dir: Path,
    kv_backend: str,
    mode: str,
    max_model_len: int,
    *,
    preset: str = "qwen3-4b",
) -> dict[str, Any]:
    if mode == "colab-1gpu":
        return {
            "scheduler_type": "load_balance",
            "load_balance_strategy": (
                "round_robin" if policy == "round_robin" else "least_connections"
            ),
            "max_queue_length": 8,
            "enable_fallback": True,
        }

    is_32b_longtail = preset == "qwen3-32b-longtail"
    max_q = (36 if mode == "8gpu" else 30) if is_32b_longtail else 16

    if policy == "la_mlfq":
        high_tp = [4] if mode == "8gpu" else [2]
        mig_th = (
            (4200 if mode == "8gpu" else 4000)
            if is_32b_longtail
            else (1200 if mode == "8gpu" else 512)
        )
        return {
            "scheduler_type": "la_mlfq",
            "load_balance_strategy": "least_connections",
            "max_queue_length": max_q,
            "enable_fallback": True,
            "prefix_affinity": False,
            "request_timeout": 3600.0 if is_32b_longtail else 600.0,
            "la_mlfq_migration_threshold": mig_th,
            "la_mlfq_history_ttl": 0,
            "length_thresholds": {
                "short": mig_th,
                "long": max_model_len,
            },
            "la_mlfq_buckets": {
                "short": {"tp_degrees": [1], "max_tokens": mig_th},
                "long": {"tp_degrees": high_tp, "max_tokens": max_model_len},
            },
        }

    is_causal = policy in ("cmlfq", "cmlfq_cost")
    if mode == "8gpu":
        if is_32b_longtail:
            buckets = {
                "short": {"tp_degrees": [1], "max_tokens": 1200},
                "medium": {"tp_degrees": [2], "max_tokens": 5800},
                "long": {"tp_degrees": [4], "max_tokens": max(40960, max_model_len)},
            }
            cost_profile = QWEN3_32B_COST_PROFILE_3TIER
        else:
            buckets = {
                "short": {"tp_degrees": [1], "max_tokens": 400},
                "medium": {"tp_degrees": [2], "max_tokens": 1200},
                "long": {"tp_degrees": [4], "max_tokens": max(6144, max_model_len)},
            }
            cost_profile = DEFAULT_COST_PROFILE
        transfer_pairs = (
            [[1, 2], [2, 1], [1, 4], [4, 1], [2, 4], [4, 2]]
            if (is_causal and kv_backend == "cpu_offload")
            else []
        )
    else:
        if is_32b_longtail:
            buckets = {
                "short": {"tp_degrees": [1], "max_tokens": 5200},
                "long": {"tp_degrees": [2], "max_tokens": max(32768, max_model_len)},
            }
            cost_profile = QWEN3_32B_COST_PROFILE_2TIER
        else:
            buckets = {
                "short": {"tp_degrees": [1], "max_tokens": 512},
                "long": {"tp_degrees": [2], "max_tokens": max(2048, max_model_len)},
            }
            cost_profile = DEFAULT_COST_PROFILE
        transfer_pairs = (
            [[1, 2], [2, 1]] if (is_causal and kv_backend == "cpu_offload") else []
        )

    block: dict[str, Any] = {
        "scheduler_type": policy if is_causal else "load_balance",
        "load_balance_strategy": (
            "round_robin" if policy == "round_robin" else "least_connections"
        ),
        "max_queue_length": max_q,
        "enable_fallback": True,
        "cmlfq_kv_backend": kv_backend if is_causal else "recompute",
        "cmlfq_tree_path": str(run_dir / "tree.json"),
        "cmlfq_rebuild_interval": 50 if is_32b_longtail else 8,
        "cmlfq_kv_transfer_tp_pairs": transfer_pairs,
        "cmlfq_buckets": buckets,
    }
    if is_32b_longtail:
        block["prefix_affinity"] = False
        block["request_timeout"] = 3600.0
        block["cmlfq_min_samples"] = 2
    if policy == "cmlfq_cost" and cost_profile.is_file():
        block["cmlfq_cost_profile_path"] = str(cost_profile.resolve())
    return block


def _vllm_supervisor_command(
    python_bin: str,
    *,
    instance_id: str,
    control_dir: Path,
    health_url: str,
    initial_model: str,
    port: int,
    tp_size: int,
    vllm_dtype: str,
    max_model_len: int,
    gpu_memory_utilization: float,
    max_num_seqs: int,
    seed: int,
    kv_storage_dir: Path | None,
    enable_cuda_graphs: bool = False,
    bind_host: str = "127.0.0.1",
    ready_timeout: int | None = None,
) -> list[str]:
    vllm_cmd = [
        python_bin,
        str(REPO_ROOT / "scripts/vllm_hot_reload_api_server.py"),
        "--model",
        "__MODEL_PATH__",
        "--host",
        bind_host,
        "--port",
        str(port),
        "--tensor-parallel-size",
        str(tp_size),
        "--dtype",
        vllm_dtype,
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--max-num-seqs",
        str(max_num_seqs),
    ]
    if enable_cuda_graphs and kv_storage_dir is None:
        vllm_cmd.extend(["--disable-log-requests", "--enable-prefix-caching"])
    else:
        vllm_cmd.extend(
            ["--enforce-eager", "--disable-log-requests", "--no-enable-prefix-caching"]
        )
    vllm_cmd.extend(
        [
            "--seed",
            str(seed),
            "--worker-extension-cls",
            "RL_Framework.vllm_hot_reload.InplaceReloadWorkerExtension",
        ]
    )
    if kv_storage_dir is not None:
        vllm_cmd.extend(
            [
                "--kv-transfer-config",
                json.dumps(
                    {
                        "kv_connector": "LibraCPUOffloadConnector",
                        "kv_role": "kv_both",
                        "kv_connector_module_path": "RL_Framework.infra.scheduling.vllm_cpu_offload",
                        "kv_connector_extra_config": {
                            "storage_path": str(kv_storage_dir)
                        },
                    }
                ),
            ]
        )
    sup_cmd = [
        python_bin,
        str(REPO_ROOT / "scripts/restartable_vllm_server.py"),
        "--instance-id",
        instance_id,
        "--control-dir",
        str(control_dir),
        "--health-url",
        health_url,
        "--initial-model",
        initial_model,
    ]
    if ready_timeout is not None:
        sup_cmd.extend(["--ready-timeout", str(ready_timeout)])
    sup_cmd.extend(["--reload-method", "inplace", "--", *vllm_cmd])
    return sup_cmd


def _split_train_and_rollout_gpus(
    *,
    mode: str,
    preset: str,
    gpus: list[int],
    train_gpus_override: list[int] | None,
    rollout_gpus_needed: int,
    launch_role: str,
    rollout_host: str,
) -> tuple[list[int], list[int]]:
    """Resolve physical GPU lists for FSDP trainer and heterogeneous rollout servers."""
    if train_gpus_override is not None:
        train_list = list(train_gpus_override)
        if launch_role == "train-only":
            rollout_pool = list(range(rollout_gpus_needed))
        else:
            if len(gpus) < rollout_gpus_needed:
                raise ValueError(
                    f"Need at least {rollout_gpus_needed} rollout GPUs in --gpus, got {gpus}"
                )
            rollout_pool = gpus[:rollout_gpus_needed]
        return train_list, rollout_pool

    if preset != "qwen3-32b-longtail":
        return [gpus[0]], gpus[1 : 1 + rollout_gpus_needed]

    # Native Qwen3-32B defaults to 4-GPU full-parameter FSDP training.
    if launch_role == "rollout-only":
        return [0, 1, 2, 3], gpus[:rollout_gpus_needed]
    if launch_role == "train-only" or rollout_host not in ("127.0.0.1", "localhost"):
        return gpus[:4], list(range(rollout_gpus_needed))
    if len(gpus) >= 4 + rollout_gpus_needed:
        return gpus[:4], gpus[4 : 4 + rollout_gpus_needed]
    # 2-node 8-GPU dry-run / template default (4 train GPUs on train node + 7 rollout GPUs on rollout node)
    return gpus[:4], list(range(rollout_gpus_needed))


def build_run_plan(
    *,
    mode: str,
    policy: str,
    gpus: list[int],
    output_dir: Path,
    dataset_path: Path,
    model_path: str | None = None,
    colab_tier: str = "auto",
    preset: str = "qwen3-4b",
    train_gpus: list[int] | None = None,
    rollout_host: str = "127.0.0.1",
    rollout_bind_host: str = "127.0.0.1",
    launch_role: str = "all",
    master_port: int = 29500,
    steps: int | None = None,
    batch_size: int | None = None,
    n_samples: int = 2,
    sync_interval: int | None = None,
    seed: int = 42,
    base_port: int = 18920,
    kv_backend: str = "recompute",
    gpu_memory_utilization: float | None = None,
    max_model_len: int | None = None,
    max_new_tokens: int | None = None,
    max_turns: int | None = None,
    python_bin: str = sys.executable,
) -> dict[str, Any]:
    """Build a complete Slurm-free launch plan for one trial run."""
    if preset not in SUPPORTED_PRESETS:
        raise ValueError(
            f"Unsupported preset {preset!r}; choose from {SUPPORTED_PRESETS}"
        )
    is_32b_longtail = preset == "qwen3-32b-longtail" and mode in ("8gpu", "4gpu")
    run_dir = (output_dir / f"{policy}_{seed}").resolve()
    control_dir = run_dir / "control"
    resolved_tier: str | None = None
    default_turns = 4 if is_32b_longtail else (3 if mode == "8gpu" else 2)
    resolved_turns = max_turns if max_turns is not None else default_turns
    enable_cuda_graphs = mode in ("8gpu", "4gpu") and kv_backend == "recompute"

    generated_dataset_spec: dict[str, Any] | None = None

    if mode == "colab-1gpu":
        resolved_tier = detect_colab_tier() if colab_tier == "auto" else colab_tier
        c_preset = COLAB_TIER_PRESETS[resolved_tier]
        resolved_model = model_path or c_preset["model"]
        arch_yaml = c_preset["model_arch_yaml"]
        hw_yaml = "a800_80g.yaml"
        vllm_dtype = c_preset["vllm_dtype"]
        fsdp_dtype = c_preset["fsdp_dtype"]
        gpu_util = (
            gpu_memory_utilization
            if gpu_memory_utilization is not None
            else c_preset["gpu_memory_utilization"]
        )
        resolved_max_len = max_model_len or c_preset["max_model_len"]
        resolved_max_new = max_new_tokens or c_preset["max_new_tokens"]
        resolved_batch = batch_size or c_preset["batch_size"]
        resolved_micro_batch = 1
        resolved_steps = steps or 4
        resolved_sync = sync_interval or c_preset["sync_interval"]
        max_num_seqs = c_preset["max_num_seqs"]
        max_concurrent = resolved_batch * n_samples
        queue_size = 32
        max_offpolicy = 4
        train_gpu_list = [gpus[0]]
        rollout_layout = [("tp1", 1, [gpus[0]], base_port)]
        rollout_gpus = 1
        kv_storage_dir = None
        effective_dataset = dataset_path.resolve()
    elif mode == "8gpu":
        h20_cfg = REPO_ROOT / "configs/hardware_config/h20_3e_141g.yaml"
        hw_yaml = "h20_3e_141g.yaml" if h20_cfg.is_file() else "a800_80g.yaml"
        vllm_dtype = "bfloat16"
        fsdp_dtype = "bfloat16"
        rollout_gpus = 7
        train_gpu_list, r_pool = _split_train_and_rollout_gpus(
            mode=mode,
            preset=preset,
            gpus=gpus,
            train_gpus_override=train_gpus,
            rollout_gpus_needed=rollout_gpus,
            launch_role=launch_role,
            rollout_host=rollout_host,
        )
        rollout_layout = [
            ("tp1", 1, [r_pool[0]], base_port),
            ("tp2", 2, [r_pool[1], r_pool[2]], base_port + 1),
            ("tp4", 4, [r_pool[3], r_pool[4], r_pool[5], r_pool[6]], base_port + 2),
        ]
        if is_32b_longtail:
            resolved_model = model_path or "Qwen/Qwen3-32B"
            arch_yaml = "qwen3-32b.yaml"
            gpu_util = (
                gpu_memory_utilization if gpu_memory_utilization is not None else 0.80
            )
            resolved_max_len = max_model_len or 40960
            resolved_max_new = max_new_tokens or 9200
            resolved_batch = batch_size or 16
            resolved_micro_batch = 1
            resolved_steps = steps or 6
            resolved_sync = sync_interval or 2
            max_num_seqs = 48
            max_concurrent = 48
            queue_size = 96
            max_offpolicy = 8
            if dataset_path.resolve() == DEFAULT_DATASET.resolve():
                effective_dataset = run_dir / "dapo_qwen3_32b_3tier.jsonl"
                generated_dataset_spec = {
                    "path": str(effective_dataset),
                    "tier_mode": "3tier",
                    "num_prompts": max(
                        16, (resolved_steps * resolved_batch) // max(1, n_samples)
                    ),
                }
            else:
                effective_dataset = dataset_path.resolve()
        else:
            resolved_model = model_path or "Qwen/Qwen3-4B"
            arch_yaml = "qwen3-4b.yaml"
            gpu_util = (
                gpu_memory_utilization if gpu_memory_utilization is not None else 0.75
            )
            resolved_max_len = max_model_len or 6144
            resolved_max_new = max_new_tokens or 1792
            resolved_batch = batch_size or 16
            resolved_micro_batch = 1
            resolved_steps = steps or 4
            resolved_sync = sync_interval or 4
            max_num_seqs = 16
            max_concurrent = max(32, resolved_batch * 2)
            queue_size = 32
            max_offpolicy = 4
            effective_dataset = dataset_path.resolve()
        kv_base = Path("/dev/shm") if Path("/dev/shm").is_dir() else run_dir
        kv_storage_dir = (
            kv_base / f"libra-tier2-{os.getpid()}-{policy}-s{seed}"
            if (kv_backend == "cpu_offload" and policy in ("cmlfq", "cmlfq_cost"))
            else None
        )
    else:
        h20_cfg = REPO_ROOT / "configs/hardware_config/h20_3e_141g.yaml"
        vllm_dtype = "bfloat16"
        fsdp_dtype = "bfloat16"
        rollout_gpus = 3
        train_gpu_list, r_pool = _split_train_and_rollout_gpus(
            mode=mode,
            preset=preset,
            gpus=gpus,
            train_gpus_override=train_gpus,
            rollout_gpus_needed=rollout_gpus,
            launch_role=launch_role,
            rollout_host=rollout_host,
        )
        rollout_layout = [
            ("tp1", 1, [r_pool[0]], base_port),
            ("tp2", 2, [r_pool[1], r_pool[2]], base_port + 1),
        ]
        if is_32b_longtail:
            resolved_model = model_path or "Qwen/Qwen3-32B"
            arch_yaml = "qwen3-32b.yaml"
            hw_yaml = "h20_3e_141g.yaml" if h20_cfg.is_file() else "a800_80g.yaml"
            gpu_util = (
                gpu_memory_utilization if gpu_memory_utilization is not None else 0.80
            )
            resolved_max_len = max_model_len or 32768
            resolved_max_new = max_new_tokens or 8200
            resolved_batch = batch_size or 16
            resolved_micro_batch = 1
            resolved_steps = steps or 5
            resolved_sync = sync_interval or 2
            max_num_seqs = 48
            max_concurrent = 40
            queue_size = 80
            max_offpolicy = 8
            if dataset_path.resolve() == DEFAULT_DATASET.resolve():
                effective_dataset = run_dir / "dapo_qwen3_32b_2tier.jsonl"
                generated_dataset_spec = {
                    "path": str(effective_dataset),
                    "tier_mode": "2tier",
                    "num_prompts": max(
                        16, (resolved_steps * resolved_batch) // max(1, n_samples)
                    ),
                }
            else:
                effective_dataset = dataset_path.resolve()
        else:
            resolved_model = model_path or "Qwen/Qwen3-4B"
            arch_yaml = "qwen3-4b.yaml"
            hw_yaml = "a800_80g.yaml"
            gpu_util = (
                gpu_memory_utilization if gpu_memory_utilization is not None else 0.65
            )
            resolved_max_len = max_model_len or 2048
            resolved_max_new = max_new_tokens or 512
            resolved_batch = batch_size or 8
            resolved_micro_batch = 1
            resolved_steps = steps or 8
            resolved_sync = sync_interval or 4
            max_num_seqs = 16
            max_concurrent = max(16, resolved_batch * n_samples)
            queue_size = 32
            max_offpolicy = 4
            effective_dataset = dataset_path.resolve()
        kv_base = Path("/dev/shm") if Path("/dev/shm").is_dir() else run_dir
        kv_storage_dir = (
            kv_base / f"libra-tier2-{os.getpid()}-{policy}-s{seed}"
            if (kv_backend == "cpu_offload" and policy in ("cmlfq", "cmlfq_cost"))
            else None
        )

    n_train_gpus = len(train_gpu_list)
    instances = [
        {
            "instance_id": inst_id,
            "tp": tp,
            "gpus": inst_gpus,
            "host": rollout_host,
            "port": port,
        }
        for inst_id, tp, inst_gpus, port in rollout_layout
    ]

    hetero_block: dict[str, Any] = {
        "enabled": True,
        "total_gpus": rollout_gpus,
        "vllm_host": rollout_host,
        "vllm_base_port": base_port,
        "max_model_len": resolved_max_len,
        "gpu_memory_utilization": gpu_util,
        "instances": instances,
        "scheduling": _scheduling_block(
            policy,
            run_dir,
            kv_backend,
            mode,
            resolved_max_len,
            preset=preset,
        ),
    }
    if is_32b_longtail:
        hetero_block["startup_timeout"] = 1200

    config_dict: dict[str, Any] = {
        "hardware_config": str(
            (REPO_ROOT / "configs/hardware_config" / hw_yaml).resolve()
        ),
        "model_arch_config": str(
            (REPO_ROOT / "configs/model_arch_config" / arch_yaml).resolve()
        ),
        "model_path": resolved_model,
        "tokenizer_path": resolved_model,
        "train_backend": "fsdp",
        "train_gpus": n_train_gpus,
        "rollout_gpus": rollout_gpus,
        "tp_size": 1,
        "train_tp_size": 1,
        "train_pp_size": 1,
        "train_dp_size": n_train_gpus,
        "batch_size": resolved_batch,
        "micro_batch_size": resolved_micro_batch,
        "recompute_micro_batch_size": resolved_micro_batch,
        "total_steps": resolved_steps,
        "n_samples": n_samples,
        "max_concurrent_rollouts": max_concurrent,
        "max_head_offpolicyness": max_offpolicy,
        "queue_size": queue_size,
        "max_new_tokens": resolved_max_new,
        "max_seq_length": resolved_max_len,
        "temperature": 0.8,
        "top_p": 0.95,
        "learning_rate": 1.0e-6,
        "ppo_epochs": 1,
        "seed": seed,
        "recompute_logprobs": (
            False if (mode == "8gpu" or is_32b_longtail) else True
        ),
        "sync_interval": resolved_sync,
        "rollout_sync_drain_lead_steps": 1,
        "weight_sync_mode": "disk",
        "sync_path": str(run_dir / "weights"),
        "rollout_weight_sync_mode": "restart",
        "rollout_weight_reload_method": "inplace",
        "rollout_weight_reload_strategy": "parallel",
        "rollout_weight_sync_control_dir": str(control_dir),
        "require_rollout_weight_sync": True,
        "eval_interval": 0,
        "save_interval": 0,
        "log_dir": str(run_dir),
        "enable_history_collection": True,
        "history_output_dir": str(run_dir / "history"),
        "history_save_raw_lengths": True,
        "history_flush_interval": 1,
        "history_experiment_name": (
            f"tier2_{preset}_{mode}_{policy}"
            if is_32b_longtail
            else f"tier2_{mode}_{policy}"
        ),
        "heterogeneous_rollout": hetero_block,
    }
    if is_32b_longtail:
        config_dict["rollout_weight_sync_timeout_s"] = 1800

    no_proxy_hosts = ["localhost", "127.0.0.1"]
    if rollout_host not in no_proxy_hosts:
        no_proxy_hosts.append(rollout_host)
    no_proxy_val = ",".join(no_proxy_hosts)

    grad_ckpt = "1" if (is_32b_longtail or mode != "8gpu") else "0"
    env_overrides: dict[str, str] = {
        "PYTHONPATH": _build_pythonpath(REPO_ROOT, os.environ.get("PYTHONPATH")),
        "VLLM_USE_V1": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "OMP_NUM_THREADS": "4",
        "TOKENIZERS_PARALLELISM": "false",
        "WANDB_MODE": "disabled",
        "FSDP_GRADIENT_CHECKPOINTING": grad_ckpt,
        "FSDP_DTYPE": fsdp_dtype,
        "FSDP_PROGRESS_DIR": str(run_dir / "progress"),
        "BENCH_RUN_DIR": str(run_dir),
        "DAPO_MATH_PATH": str(effective_dataset),
        "DAPO_MAX_TURNS": str(resolved_turns),
        "DAPO_MAX_PROMPT_TOKENS": "384" if resolved_max_len <= 1024 else "512",
        "NO_PROXY": no_proxy_val,
        "no_proxy": no_proxy_val,
    }
    if is_32b_longtail:
        env_overrides["FSDP_ACTIVATION_CHECKPOINTING"] = "1"
        env_overrides["LIBRA_SINGLE_ROLLOUT_SOURCE"] = "1"
    if kv_storage_dir is not None:
        env_overrides["LIBRA_KV_STORAGE_PATH"] = str(kv_storage_dir)
        env_overrides["VLLM_ATTENTION_BACKEND"] = os.environ.get(
            "VLLM_ATTENTION_BACKEND", "FLASH_ATTN"
        )

    effective_bind_host = (
        "0.0.0.0"
        if (rollout_bind_host == "127.0.0.1" and rollout_host not in ("127.0.0.1", "localhost"))
        else rollout_bind_host
    )
    ready_timeout = 1200 if is_32b_longtail else None

    config_path = run_dir / "config.yaml"
    rollout_specs = []
    for inst_id, tp, inst_gpus, port in rollout_layout:
        local_health_url = f"http://127.0.0.1:{port}/health"
        remote_health_url = f"http://{rollout_host}:{port}/health"
        inst_max_num_seqs = (
            max_num_seqs
            if is_32b_longtail
            else (
                {1: 1, 2: 2, 4: 16}.get(tp, max_num_seqs)
                if mode == "8gpu"
                else max_num_seqs
            )
        )
        rollout_specs.append(
            {
                "instance_id": inst_id,
                "tp": tp,
                "gpus": inst_gpus,
                "cuda_visible_devices": ",".join(str(g) for g in inst_gpus),
                "port": port,
                "health_url": local_health_url,
                "remote_health_url": remote_health_url,
                "log_path": str(run_dir / f"vllm_{inst_id}.log"),
                "command": _vllm_supervisor_command(
                    python_bin,
                    instance_id=inst_id,
                    control_dir=control_dir,
                    health_url=local_health_url,
                    initial_model=resolved_model,
                    port=port,
                    tp_size=tp,
                    vllm_dtype=vllm_dtype,
                    max_model_len=resolved_max_len,
                    gpu_memory_utilization=gpu_util,
                    max_num_seqs=inst_max_num_seqs,
                    seed=seed,
                    kv_storage_dir=kv_storage_dir,
                    enable_cuda_graphs=enable_cuda_graphs,
                    bind_host=effective_bind_host,
                    ready_timeout=ready_timeout,
                ),
            }
        )

    if n_train_gpus > 1:
        train_command = [
            python_bin,
            "-m",
            "torch.distributed.run",
            "--nnodes=1",
            f"--nproc_per_node={n_train_gpus}",
            f"--master_port={master_port}",
            str(REPO_ROOT / "scripts/benchmark_scheduler_train.py"),
            "--config",
            str(config_path),
        ]
        train_env_overrides: dict[str, str] = {}
    else:
        train_command = [
            python_bin,
            str(REPO_ROOT / "scripts/benchmark_scheduler_train.py"),
            "--config",
            str(config_path),
        ]
        train_env_overrides = {
            "RANK": "0",
            "LOCAL_RANK": "0",
            "WORLD_SIZE": "1",
        }

    train_spec = {
        "gpus": train_gpu_list,
        "cuda_visible_devices": ",".join(str(g) for g in train_gpu_list),
        "log_path": str(run_dir / "train.log"),
        "env_overrides": train_env_overrides,
        "command": train_command,
    }

    return {
        "mode": mode,
        "preset": preset,
        "launch_role": launch_role,
        "policy": policy,
        "seed": seed,
        "colab_tier": resolved_tier,
        "model": resolved_model,
        "vllm_dtype": vllm_dtype,
        "fsdp_dtype": fsdp_dtype,
        "run_dir": str(run_dir),
        "config_path": str(config_path),
        "config": config_dict,
        "env_overrides": env_overrides,
        "rollout_specs": rollout_specs,
        "train_spec": train_spec,
        "kv_storage_dir": str(kv_storage_dir) if kv_storage_dir is not None else None,
        "generated_dataset_spec": generated_dataset_spec,
    }


def _seed_warmup_tree_file(
    tree_path: Path,
    mode: str,
    policy: str,
    *,
    preset: str = "qwen3-4b",
) -> None:
    """Seed causal warmup trajectories into ``tree_path`` for ``cmlfq`` / ``cmlfq_cost``."""
    if preset == "qwen3-32b-longtail" and mode in ("8gpu", "4gpu"):
        seed_qwen3_32b_tree(
            tree_path,
            tier_mode="3tier" if mode == "8gpu" else "2tier",
            policy=policy,
        )
        return

    unit = "model_generated_tokens" if policy == "cmlfq_cost" else "context_tokens"
    tree = CausalPrefixTree()

    small_fail = ToolReturnState(
        "dapo_math_validator", PayloadSizeClass.SizeSmall, ExecutionStatus.ToolFailure
    )
    small_succ = ToolReturnState(
        "dapo_math_validator", PayloadSizeClass.SizeSmall, ExecutionStatus.ToolSuccess
    )
    small_timeout = ToolReturnState(
        "dapo_math_validator", PayloadSizeClass.SizeSmall, ExecutionStatus.ToolTimeout
    )
    med_fail = ToolReturnState(
        "dapo_math_validator", PayloadSizeClass.SizeMedium, ExecutionStatus.ToolFailure
    )
    med_succ = ToolReturnState(
        "dapo_math_validator", PayloadSizeClass.SizeMedium, ExecutionStatus.ToolSuccess
    )
    large_fail = ToolReturnState(
        "dapo_math_validator", PayloadSizeClass.SizeLarge, ExecutionStatus.ToolFailure
    )
    large_succ = ToolReturnState(
        "dapo_math_validator", PayloadSizeClass.SizeLarge, ExecutionStatus.ToolSuccess
    )

    if mode == "8gpu":
        # Preserves bimodal Turn-1 signal on small:failure (mean in medium <= 1200,
        # p90 in long > 1200) across Steps 0..3 so cmlfq waits until Turn 2 while
        # cmlfq_cost eagerly promotes via residual_distribution + dapo_cost_profile.json.
        specs = [
            (3, [large_fail, large_fail], [3584.0, 1792.0], 3616.0),
            (1, [large_fail, large_succ], [3584.0, 1792.0], 3616.0),
            (3, [med_fail], [1120.0], 1152.0),
            (1, [med_succ], [1120.0], 1152.0),
            (6, [small_timeout, small_timeout], [320.0, 160.0], 352.0),
            (18, [small_fail], [96.0], 128.0),
            (2, [small_fail, small_fail], [3584.0, 1792.0], 3616.0),
            (1, [small_fail, small_succ], [3584.0, 1792.0], 3616.0),
        ]
    else:
        specs = [
            (2, [large_fail, large_fail], [1536.0, 768.0], 1664.0),
            (1, [large_fail, large_succ], [1536.0, 768.0], 1664.0),
            (4, [small_fail], [96.0], 224.0),
            (1, [small_fail, small_fail], [1536.0, 768.0], 1664.0),
        ]

    idx = 0
    for count, states, rem, total_len in specs:
        for _ in range(count):
            tree.insert(
                Trajectory(
                    prompt_id=f"__warmup_{idx}",
                    return_states=list(states),
                    total_remaining_lengths=list(rem),
                    total_length=total_len,
                    remaining_unit=unit,
                )
            )
            idx += 1

    suffix = tree_path.suffix or ".json"
    stem = tree_path.name[: -len(tree_path.suffix)] if tree_path.suffix else tree_path.name
    for stale in tree_path.parent.glob(f"{stem}.rank_*{suffix}"):
        stale.unlink(missing_ok=True)
    tree.save(str(tree_path))


def materialize_run_plan(plan: dict[str, Any]) -> None:
    """Write config.yaml + launch_plan.json and validate with AsyncRLConfig.from_yaml."""
    run_dir = Path(plan["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    Path(plan["config"]["rollout_weight_sync_control_dir"]).mkdir(
        parents=True, exist_ok=True
    )
    if plan["kv_storage_dir"]:
        Path(plan["kv_storage_dir"]).mkdir(parents=True, exist_ok=True)

    gen_ds = plan.get("generated_dataset_spec")
    if isinstance(gen_ds, dict) and gen_ds.get("path"):
        write_qwen3_32b_dataset(
            Path(gen_ds["path"]),
            num_prompts=int(gen_ds["num_prompts"]),
            tier_mode=str(gen_ds["tier_mode"]),
        )

    preset = str(plan.get("preset", "qwen3-4b"))
    sched_cfg = plan["config"]["heterogeneous_rollout"]["scheduling"]
    if plan["policy"] in ("cmlfq", "cmlfq_cost") and plan["mode"] in ("8gpu", "4gpu"):
        tree_path_str = sched_cfg.get("cmlfq_tree_path")
        if tree_path_str:
            _seed_warmup_tree_file(
                Path(tree_path_str),
                plan["mode"],
                plan["policy"],
                preset=preset,
            )

    config_path = Path(plan["config_path"])
    config_path.write_text(
        yaml.safe_dump(plan["config"], sort_keys=False), encoding="utf-8"
    )
    AsyncRLConfig.from_yaml(str(config_path))

    plan_file = run_dir / "launch_plan.json"
    plan_file.write_text(
        json.dumps(
            {
                "mode": plan["mode"],
                "preset": preset,
                "launch_role": plan.get("launch_role", "all"),
                "policy": plan["policy"],
                "seed": plan["seed"],
                "colab_tier": plan["colab_tier"],
                "model": plan["model"],
                "vllm_dtype": plan["vllm_dtype"],
                "fsdp_dtype": plan["fsdp_dtype"],
                "config_path": plan["config_path"],
                "env_overrides": plan["env_overrides"],
                "rollout_specs": plan["rollout_specs"],
                "train_spec": plan["train_spec"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _stop_process(proc: subprocess.Popen[Any]) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=30)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=10)
        except ProcessLookupError:
            pass


def _wait_for_health(
    processes: list[subprocess.Popen[Any]],
    health_urls: list[str],
    timeout_s: float = 600.0,
) -> None:
    deadline = time.monotonic() + timeout_s
    for url in health_urls:
        while True:
            for proc in processes:
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"Rollout server exited early with code {proc.returncode}; check vLLM logs."
                    )
            try:
                with urllib.request.urlopen(url, timeout=2) as resp:
                    if resp.status == 200:
                        break
            except (OSError, urllib.error.URLError):
                pass
            if time.monotonic() > deadline:
                raise TimeoutError(f"Rollout server health check timed out: {url}")
            time.sleep(2)


def execute_run_plan(
    plan: dict[str, Any],
    timeout_s: float | None = None,
) -> None:
    """Launch supervised vLLM rollout servers and/or FSDP trainer according to launch_role."""
    is_32b = plan.get("preset") == "qwen3-32b-longtail"
    resolved_timeout = (
        timeout_s if timeout_s is not None else (10800.0 if is_32b else 2400.0)
    )
    health_timeout = 1200.0 if is_32b else 600.0
    role = str(plan.get("launch_role", "all"))
    run_dir = Path(plan["run_dir"])
    ready_marker = run_dir / "ROLLOUT_READY"
    stop_marker = run_dir / "STOP_ROLLOUT"

    materialize_run_plan(plan)
    if role in ("all", "rollout-only"):
        ready_marker.unlink(missing_ok=True)
        stop_marker.unlink(missing_ok=True)

    env = dict(os.environ, **plan["env_overrides"])
    processes: list[subprocess.Popen[Any]] = []
    log_handles = []
    cache_dirs: list[Path] = []

    try:
        if role in ("all", "rollout-only"):
            health_urls = []
            for spec in plan["rollout_specs"]:
                inst_cache = run_dir / f"cache_{spec['instance_id']}"
                for sub in ("vllm", "inductor", "triton"):
                    (inst_cache / sub).mkdir(parents=True, exist_ok=True)
                cache_dirs.append(inst_cache)
                inst_env = dict(
                    env,
                    CUDA_VISIBLE_DEVICES=spec["cuda_visible_devices"],
                    VLLM_CACHE_ROOT=str(inst_cache / "vllm"),
                    TORCHINDUCTOR_CACHE_DIR=str(inst_cache / "inductor"),
                    TRITON_CACHE_DIR=str(inst_cache / "triton"),
                )
                log_file = Path(spec["log_path"]).open("w", encoding="utf-8")
                log_handles.append(log_file)
                proc = subprocess.Popen(
                    spec["command"],
                    env=inst_env,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                processes.append(proc)
                health_urls.append(spec["health_url"])

            print(f"[Tier 2] Waiting for rollout health checks: {health_urls}")
            _wait_for_health(processes, health_urls, timeout_s=health_timeout)
            ready_marker.write_text("ok\n", encoding="utf-8")

            if role == "rollout-only":
                print(
                    f"[Tier 2] Rollout servers ready for policy={plan['policy']}. "
                    f"Supervising until {stop_marker} appears or Ctrl-C..."
                )
                while not stop_marker.exists():
                    for proc in processes:
                        if proc.poll() is not None:
                            raise RuntimeError(
                                f"Rollout server exited unexpectedly with code {proc.returncode}"
                            )
                    time.sleep(3)
                return
        else:
            remote_urls = [
                spec.get("remote_health_url", spec["health_url"])
                for spec in plan["rollout_specs"]
            ]
            print(f"[Tier 2] Waiting for remote rollout endpoints: {remote_urls}")
            _wait_for_health([], remote_urls, timeout_s=health_timeout)

        print("[Tier 2] All rollout servers ready. Starting FSDP trainer...")
        train_spec = plan["train_spec"]
        train_log = Path(train_spec["log_path"]).open("w", encoding="utf-8")
        log_handles.append(train_log)
        train_env = dict(
            env,
            **train_spec.get("env_overrides", {}),
            CUDA_VISIBLE_DEVICES=train_spec["cuda_visible_devices"],
        )
        for key in (
            "MASTER_ADDR",
            "MASTER_PORT",
            "GROUP_RANK",
            "ROLE_RANK",
            "LOCAL_WORLD_SIZE",
        ):
            train_env.pop(key, None)
        if not train_spec.get("env_overrides"):
            for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
                train_env.pop(key, None)
        train_proc = subprocess.Popen(
            train_spec["command"],
            env=train_env,
            stdout=train_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        processes.append(train_proc)

        deadline = time.monotonic() + resolved_timeout
        while train_proc.poll() is None:
            if time.monotonic() > deadline:
                raise TimeoutError(f"Training exceeded {resolved_timeout}s timeout")
            time.sleep(5)

        if train_proc.returncode != 0:
            raise RuntimeError(
                f"Trainer exited with code {train_proc.returncode}; inspect {train_spec['log_path']}"
            )
    finally:
        if role == "train-only":
            try:
                stop_marker.write_text("done\n", encoding="utf-8")
            except OSError:
                pass
        for proc in processes:
            _stop_process(proc)
        for handle in log_handles:
            handle.close()
        for cdir in cache_dirs:
            shutil.rmtree(cdir, ignore_errors=True)
        if plan["kv_storage_dir"]:
            shutil.rmtree(plan["kv_storage_dir"], ignore_errors=True)


def _print_dry_run_summary(plans: list[dict[str, Any]]) -> None:
    print("# Libra Tier 2 — Dry-Run Launch Plan (Slurm-Free)")
    for plan in plans:
        preset = plan.get("preset", "qwen3-4b")
        print(
            f"\n## Policy: `{plan['policy']}` | Mode: `{plan['mode']}`"
            + (f" | Preset: `{preset}`" if preset != "qwen3-4b" else "")
            + (f" (`{plan['colab_tier']}`)" if plan["colab_tier"] else "")
        )
        print(f"- Model: `{plan['model']}` (`vllm={plan['vllm_dtype']}`, `fsdp={plan['fsdp_dtype']}`)")
        print(f"- Config: `{plan['config_path']}` (validated via `AsyncRLConfig.from_yaml`)")
        for spec in plan["rollout_specs"]:
            print(
                f"- Rollout `{spec['instance_id']}` (GPU={spec['cuda_visible_devices']}, TP={spec['tp']}): "
                f"`{' '.join(spec['command'])}`"
            )
        train_spec = plan["train_spec"]
        print(
            f"- Trainer (GPU={train_spec['cuda_visible_devices']}): "
            f"`{' '.join(train_spec['command'])}`"
        )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Tier 2 Slurm-free launcher for 8-GPU / 4-GPU closed loop and 1-GPU Google Colab"
    )
    parser.add_argument(
        "--mode",
        choices=("8gpu", "4gpu", "colab-1gpu"),
        default="4gpu",
        help=(
            "8gpu (Mode 1): 3-tier [TP=1,2,4] heterogeneous rollout; "
            "4gpu (Mode 2): 2-tier [TP=1,2] heterogeneous rollout; "
            "colab-1gpu (Mode 3): co-located GPU"
        ),
    )
    parser.add_argument(
        "--preset",
        choices=SUPPORTED_PRESETS,
        default="qwen3-4b",
        help=(
            "qwen3-4b (default): single-node 1-GPU FSDP + heterogeneous rollout quickstart; "
            "qwen3-32b-longtail: 4-GPU full-parameter FSDP + Qwen3-32B long-tail (util=0.80, max_model_len=40960/32768, max_num_seqs=48)"
        ),
    )
    parser.add_argument(
        "--policy",
        default="auto",
        help="Scheduling policy (8gpu/4gpu: round_robin/least_connections/la_mlfq/cmlfq/cmlfq_cost/all; colab-1gpu: least_connections/round_robin/all)",
    )
    parser.add_argument(
        "--colab-tier",
        choices=("auto", *COLAB_TIER_PRESETS.keys()),
        default="auto",
        help="GPU preset tier when --mode colab-1gpu (default: auto-detect VRAM/SM)",
    )
    parser.add_argument("--model", default=None, help="Override HuggingFace/local model path")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help="DAPO-Math JSONL or Parquet dataset path (auto-generates 32B long-tail JSONL when --preset qwen3-32b-longtail)",
    )
    parser.add_argument(
        "--gpus",
        default=None,
        help="Comma-separated GPU IDs (or rollout GPU IDs when --train-gpus is explicitly provided)",
    )
    parser.add_argument(
        "--train-gpus",
        default=None,
        help="Optional comma-separated GPU IDs dedicated to FSDP training (e.g., 0,1,2,3 for Qwen3-32B)",
    )
    parser.add_argument(
        "--rollout-host",
        default="127.0.0.1",
        help="Hostname/IP of the heterogeneous vLLM rollout node (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--rollout-bind-host",
        default="127.0.0.1",
        help="Bind address for vLLM servers (default: 127.0.0.1, or 0.0.0.0 for multi-node rollout-only)",
    )
    parser.add_argument(
        "--launch-role",
        choices=("all", "rollout-only", "train-only"),
        default="all",
        help="all: launch rollout + trainer locally; rollout-only / train-only: split 2-node execution",
    )
    parser.add_argument(
        "--master-port",
        type=int,
        default=29500,
        help="torchrun master port when len(train_gpus) > 1 (default: 29500)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "logs/tier2_closed_loop",
        help="Directory for run configs, checkpoints, history, and summary.json",
    )
    parser.add_argument("--steps", type=int, default=None, help="Training steps")
    parser.add_argument("--batch-size", type=int, default=None, help="Trajectories per RL step")
    parser.add_argument("--n-samples", type=int, default=2, help="Rollouts per prompt")
    parser.add_argument("--sync-interval", type=int, default=None, help="Weight reload interval")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--base-port", type=int, default=18920, help="Starting vLLM port")
    parser.add_argument(
        "--kv-backend",
        choices=("recompute", "cpu_offload"),
        default="recompute",
        help="KV movement backend for cmlfq/cmlfq_cost (default: recompute)",
    )
    parser.add_argument("--gpu-memory-utilization", type=float, default=None)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--max-turns", type=int, default=None, help="Max rollout turns per episode")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Materialize and validate configs/commands without launching GPUs",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.preset != "qwen3-32b-longtail" and not args.dataset.exists():
        raise FileNotFoundError(f"Dataset not found: {args.dataset}")
    if (
        args.preset == "qwen3-32b-longtail"
        and args.dataset.resolve() != DEFAULT_DATASET.resolve()
        and not args.dataset.exists()
    ):
        raise FileNotFoundError(f"Dataset not found: {args.dataset}")

    explicit_train_gpus = (
        _parse_csv_ints(args.train_gpus) if args.train_gpus is not None else None
    )
    gpus = parse_gpu_list(
        args.gpus,
        mode=args.mode,
        preset=args.preset,
        launch_role=args.launch_role,
        has_explicit_train_gpus=explicit_train_gpus is not None,
    )
    policies = resolve_policies(args.policy, args.mode, preset=args.preset)

    plans = [
        build_run_plan(
            mode=args.mode,
            policy=pol,
            gpus=gpus,
            output_dir=args.output_dir,
            dataset_path=args.dataset,
            model_path=args.model,
            colab_tier=args.colab_tier,
            preset=args.preset,
            train_gpus=explicit_train_gpus,
            rollout_host=args.rollout_host,
            rollout_bind_host=args.rollout_bind_host,
            launch_role=args.launch_role,
            master_port=args.master_port,
            steps=args.steps,
            batch_size=args.batch_size,
            n_samples=args.n_samples,
            sync_interval=args.sync_interval,
            seed=args.seed,
            base_port=args.base_port,
            kv_backend=args.kv_backend,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
            max_new_tokens=args.max_new_tokens,
            max_turns=args.max_turns,
        )
        for pol in policies
    ]

    if args.dry_run:
        for plan in plans:
            materialize_run_plan(plan)
        _print_dry_run_summary(plans)
        return 0

    for plan in plans:
        print(
            f"\n[Tier 2] Starting run: policy={plan['policy']} mode={plan['mode']} "
            f"preset={plan['preset']} role={plan['launch_role']} dir={plan['run_dir']}"
        )
        execute_run_plan(plan)

    if args.launch_role == "rollout-only":
        return 0

    try:
        summary = summarize(args.output_dir.resolve())
        (args.output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        print("\n=== Tier 2 Summary ===")
        print(json.dumps(summary, indent=2))
    except ValueError as exc:
        print(f"[Tier 2] Note: summary skipped ({exc})")

    history_glob = next(args.output_dir.glob("*/history/*.jsonl"), None)
    if history_glob is not None:
        tp_arg = "1,2,4" if args.mode == "8gpu" else "1,2"
        print(
            "\nReplay collected rollout trace on CPU (Tier 1):\n"
            f"  python repro/tier1_zero_gpu_replay/run_replay.py --trace {history_glob} --tp-layout {tp_arg}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

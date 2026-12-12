"""Support code for Async rl trainer."""

from __future__ import annotations

import asyncio
from collections import defaultdict
import json
import glob
import itertools
import os
import shutil
import socket
import threading
import time
import uuid
from contextlib import contextmanager
from copy import deepcopy
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from pathlib import Path
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from RL_Framework.config import AsyncRLConfig, HeterogeneousInstanceConfig, validate_grpo_objective
from RL_Framework.engine.rollout_engine import MockRolloutEngine, MultiInstanceRolloutEngine
from RL_Framework.engine.heterogeneous_engine import HeterogeneousRolloutEngine
from RL_Framework.engine.train_engine import TrainEngine
from RL_Framework.engine.train_factory import create_train_engine
from RL_Framework.infra.cost_model.global_resource_planner import CoreRuntimeCapabilities, GlobalResourcePlanner
from RL_Framework.infra.cost_model.startup_profile import load_length_profile_records
from RL_Framework.infra.elastic.weight_refresh import gradient_only_workers
from RL_Framework.infra.elastic.runtime_executor import RuntimeElasticExecutor
from RL_Framework.infra.elastic.batch_partition import (
    complete_group_sample_counts, partition_complete_grpo_groups,
)
from RL_Framework.infra.elastic.runtime_boundary import RuntimeBoundaryProtocol, read_record
from RL_Framework.infra.elastic.gradient_ipc import ElasticGradientServer, GradientUpdate
from RL_Framework.infra.elastic.native_rdma import NativeRDMAConfig, NativeRDMAGradientServer
from RL_Framework.infra.execution.async_runner import AsyncTaskRunner
from RL_Framework.infra.execution.batch_dispatcher import BatchTaskDispatcher, TaskInput
from RL_Framework.infra.observability.history_collector import HistoryDataCollector, ResourceConfig
from RL_Framework.infra.observability.phase_tracer import PhaseTracer
from RL_Framework.infra.sync.staleness import StalenessManager
from RL_Framework.infra.sync.weight_sync import WeightSyncFactory
from RL_Framework.workflow.behavior import SamplingEvidenceError


@dataclass
class RolloutTaskInput:
    """Rollout task input implementation."""

    task_id: int
    data: dict[str, Any]
    version: int


class AsyncRLTrainer:
    """Async r l trainer implementation."""

    def __init__(self, config: AsyncRLConfig):
        self.config = config
        self.rank = int(os.getenv("RANK", "0"))
        self.local_rank = int(os.getenv("LOCAL_RANK", "0"))
        self.world_size = int(os.getenv("WORLD_SIZE", "1"))
        self.is_main_process = self.rank == 0


        self.train_engine: TrainEngine | None = None
        self.rollout_engine: MultiInstanceRolloutEngine | HeterogeneousRolloutEngine | None = None
        self._use_heterogeneous = False
        self.weight_sync = None
        self.async_runner: AsyncTaskRunner | None = None
        self.staleness_manager: StalenessManager | None = None
        self.dispatcher: BatchTaskDispatcher | None = None
        self._bounded_rollout_production = False
        self._stream_publication_pool: ThreadPoolExecutor | None = None
        self._stream_publication_stop = threading.Event()
        self._stream_publication = None
        self._stream_publication_active = False
        self._pending_grpo_groups: dict[str, list[dict[str, Any]]] = {}


        self.dataloader: DataLoader | None = None


        self.global_step = 0
        self.stats = {}
        self.start_step = int(os.environ.get("RL_TRAIN_START_STEP", "0") or 0)
        self.initial_model_version = int(
            os.environ.get("RL_INITIAL_MODEL_VERSION", str(self.start_step))
            or self.start_step
        )


        self.workflow = None


        self._task_counter = 0

        # WandB
        self.wandb_run = None


        self.history_collector: HistoryDataCollector | None = None
        self._resource_config_snapshot: ResourceConfig | None = None
        self.global_resource_planner: GlobalResourcePlanner | None = None
        self.runtime_elastic_executor: RuntimeElasticExecutor | None = None
        self._grp_executor: ThreadPoolExecutor | None = None
        self._grp_future: Future | None = None
        self._grp_future_step: int | None = None
        self._waterlevel_layout = None
        self._waterlevel_reclaim_devices = set()
        self._runtime_reconfiguration_coord_id: str = ""
        self._runtime_follow_stop = threading.Event()
        self._runtime_follow_thread: threading.Thread | None = None
        self._runtime_follow_lock = threading.RLock()
        self._runtime_boundary_protocol: RuntimeBoundaryProtocol | None = None
        self._runtime_pre_boundary: int | None = None
        self._runtime_post_boundary: int | None = None
        self._runtime_boundary_published = False
        self._runtime_announced_coord_id = ""
        self._runtime_handled_request_ids: set[str] = set()
        self._runtime_done_published = False
        self._trace_train_phases = os.environ.get("RL_TRAIN_PHASE_TRACE", "0") == "1"
        trace_enabled = self._trace_train_phases or bool(config.phase_trace_enabled)
        trace_dir = (
            os.environ.get("RL_TRAIN_PHASE_TRACE_DIR", "")
            or config.phase_trace_dir
            or os.path.join(config.log_dir, "phase_trace")
        )
        self._phase_tracer = (
            PhaseTracer(
                Path(trace_dir) / f"phase_trace_rank{self.rank}.jsonl",
                rank=self.rank,
                world_size=self.world_size,
            )
            if trace_enabled
            else None
        )
        self._elastic_gradient_server: Any | None = None
        self._ring_consensus_services: list[Any] = []
        self._ring_transport: Any | None = None
        self._elastic_membership_epochs: dict[str, int] = {}
        self._elastic_membership_run_id = ""
        self._pending_hybrid_training_batches: dict[str, list[dict[str, Any]]] = {}
        self.control = None
        self._consumed_grpo_group_ids: set[str] = set()
        self._advantage_stats: dict[str, float] = {}
        self._rollout_unavailable_ids: set[str] = set()
        self._restored_rollouts_pending_publication: set[str] = set()
        self._publication_target_ids: tuple[str, ...] | None = None
        self._rollout_source_rank: int | None = None
        self._rollout_source_world_size: int | None = None
        self._paused_for_rollout_loan = False

    def _run_grp_memory_preflight(self) -> None:
        """Validate one complete recompute against the planned memory budget.

        The analytic GRP estimate is conservative, but only the real engine
        accounts for implementation-specific temporary tensors. All ranks run
        the probe because MCore recompute uses tensor-parallel collectives.
        """
        planner_cfg = self.config.global_resource_planner
        if not planner_cfg.enabled:
            return
        if not planner_cfg.memory_budget_check_enabled:
            return
        if not planner_cfg.memory_budget_dry_run_enabled:
            return
        if not self.config.recompute_logprobs:
            return
        if self.train_engine is None:
            return
        if self.config.train_backend != "megatron_core":
            if self.is_main_process:
                print(
                    "[GRP memory preflight] skipped for non-Megatron-Core "
                    f"backend={self.config.train_backend}",
                    flush=True,
                )
            return

        local_batch_size = self.train_engine.get_local_batch_size(
            self.config.batch_size
        )
        probe_count = max(1, int(local_batch_size))
        max_length = max(1, int(self.config.max_seq_length))
        trajectories = [
            {
                "input_ids": torch.zeros((1, max_length), dtype=torch.long),
                "logprobs": torch.zeros((1, max_length), dtype=torch.float32),
                "loss_mask": torch.ones((1, max_length), dtype=torch.float32),
                "rewards": torch.zeros(1, dtype=torch.float32),
            }
            for _ in range(probe_count)
        ]
        if getattr(self.config, "grpo_objective", "legacy") == "decoupled":
            # Synthetic rows belong only to the memory preflight. Real training
            # trajectories must carry their original sampler evidence.
            for trajectory in trajectories:
                trajectory["loss_mask"][:, 0] = 0
                trajectory["behavior_logprobs"] = torch.zeros_like(trajectory["logprobs"])

        if self.is_main_process:
            print(
                "[GRP memory preflight] running complete recompute_logprobs "
                f"local_batch={probe_count} micro_batch={self.config.micro_batch_size} "
                f"max_seq_length={max_length}",
                flush=True,
            )
        try:
            if dist.is_initialized():
                dist.barrier()
            self.train_engine.recompute_logprobs(trajectories)
            if torch.cuda.is_available():
                torch.cuda.synchronize(int(self.local_rank))
            if dist.is_initialized():
                dist.barrier()
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                raise RuntimeError(
                    "GRP memory preflight rejected this training plan: "
                    "recompute_logprobs exceeded the device memory budget at "
                    f"max_seq_length={max_length}, local_batch={probe_count}, "
                    f"micro_batch={self.config.micro_batch_size}."
                ) from exc
            raise
        finally:
            del trajectories
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if self.is_main_process:
            print("[GRP memory preflight] passed", flush=True)

    def _configure_training_objective(self, workflow):
        validate_grpo_objective(self.config)
        if getattr(self.config, "grpo_objective", "legacy") != "decoupled":
            return
        from RL_Framework.workflow.r2e_gym import R2EGymWorkflow

        if not isinstance(workflow, R2EGymWorkflow):
            raise ValueError("decoupled GRPO currently requires R2EGymWorkflow")
        workflow.configure_objective("decoupled", seed=self.config.seed)

    def _configure_rollout_production(self):
        """Use reservations when optimizer updates and verified publications align."""
        cfg = self.config
        # Objective validation already establishes the exact-sampling workflow,
        # single optimizer update, and physical NCCL publication path.
        self._bounded_rollout_production = (
            cfg.grpo_objective == "decoupled"
            and cfg.sync_interval == 1
            and cfg.require_rollout_weight_sync
            and getattr(self.train_engine, "optimizer_revision", None)
                == self.train_engine.get_version() == self.start_step
        )

    def setup(self, workflow):
        """Setup."""
        self._configure_training_objective(workflow)
        self.workflow = workflow

        planner_cfg = self.config.global_resource_planner
        if (
            planner_cfg.enabled
            and planner_cfg.initial_allocation_strategy.lower() == "grp"
            and not planner_cfg.initial_allocation_applied
        ):
            raise RuntimeError(
                "GRP startup allocation is mandatory: run the global resource "
                "preflight planner and launch with its planned config; refusing "
                "to start from a fixed train/rollout GPU split"
            )

        if self.is_main_process:
            print("=" * 60)
            print("Initializing the asynchronous RL trainer (pipeline mode)")
            print("=" * 60)


        tokenizer = AutoTokenizer.from_pretrained(self.config.tokenizer_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token


        if self.is_main_process:
            print("Initializing the training engine...")
        self.train_engine = create_train_engine(self.config)
        self.train_engine.initialize(max_seq_length=self.config.max_seq_length)
        self._run_grp_memory_preflight()
        self._initialize_rollout_source_layout()
        if self.start_step > 0 or self.initial_model_version > 0:
            self.train_engine.set_version(self.initial_model_version)
            if self.is_main_process:
                print(
                    "RESUME_STATE "
                    f"start_step={self.start_step} "
                    f"initial_model_version={self.initial_model_version} "
                    f"model_path={self.config.model_path}",
                    flush=True,
                )
        self._configure_rollout_production()
        if gradient_only_workers(self.config) and not self._bounded_rollout_production:
            raise ValueError("Waterlevel training requires bounded rollout production")
        self._initialize_elastic_communication_domains()
        self._init_nonblocking_elastic_core()


        if self.is_main_process and self._is_rollout_source():
            print("Connecting to vLLM inference services...")


        if self._is_rollout_source():
            hetero_cfg = self.config.heterogeneous_rollout
            if hetero_cfg.enabled and hetero_cfg.instances:
                self._use_heterogeneous = True
                self._setup_heterogeneous_engine(hetero_cfg)
            else:
                self._use_heterogeneous = False
                self._setup_homogeneous_engine()

        if self.is_main_process and self._is_rollout_source():
            self.rollout_engine.wait_for_ready(timeout=300)
            n_inst = self.rollout_engine.num_instances
            print(f"vLLM inference services are ready ({n_inst} instances)")
            print(f"  Instance URLs: {self.rollout_engine.instance_urls}")
            if self._use_heterogeneous:
                print(f"  Heterogeneous mode: TP layout={self.rollout_engine.tp_list}")
        if dist.is_initialized():
            dist.barrier()


        self.weight_sync = WeightSyncFactory.create_sync(
            mode=self.config.weight_sync_mode,
            sync_path=self.config.sync_path,
            train_world_size=self.config.train_gpus,
            rollout_world_size=self.config.rollout_gpus,
        )


        if self._is_rollout_source():
            self.staleness_manager = StalenessManager(
                version_provider=self.train_engine,
                max_concurrent_rollouts=self.config.max_concurrent_rollouts,
                consumer_batch_size=self._source_batch_sample_count(),
                max_staleness=self.config.max_head_offpolicyness,
            )


            self.async_runner = AsyncTaskRunner(
                max_queue_size=self.config.queue_size,
                enable_tracing=self.config.enable_rollout_tracing,
            )
            self.async_runner.initialize()


            self.dispatcher = BatchTaskDispatcher(
                async_runner=self.async_runner,
                staleness_manager=self.staleness_manager,
                task_factory=self._create_rollout_task,
                enable_tracing=self.config.enable_rollout_tracing,
            )
            self.dispatcher.initialize()

        if self.is_main_process:
            parallel_state = self.train_engine.get_parallel_state()
            print(f"The asynchronous pipeline is initialized:")
            print(
                f"  train_backend={parallel_state.get('backend')} "
                f"(tp={parallel_state.get('train_tp')}, "
                f"pp={parallel_state.get('train_pp')}, "
                f"dp={parallel_state.get('train_dp')})"
            )
            print(f"  max_concurrent_rollouts={self.config.max_concurrent_rollouts}")
            print(f"  max_head_offpolicyness={self.config.max_head_offpolicyness}")
            print(f"  queue_size={self.config.queue_size}")
            print(f"  recompute_logprobs={self.config.recompute_logprobs}")
            print("=" * 60)


        self._init_wandb()


        self._init_history_collector()


        self._init_global_resource_planner()

    # ----------------------------------------------------------------

    # ----------------------------------------------------------------

    def _setup_heterogeneous_engine(self, hetero_cfg):
        """Setup heterogeneous engine."""
        self.rollout_engine = HeterogeneousRolloutEngine.from_config(self.config)
        if self.is_main_process:
            scheduler_type = hetero_cfg.scheduling.scheduler_type
            print(f"Using the heterogeneous rollout engine:")
            print(f"  Scheduler type: {scheduler_type}")
            print(f"  Number of instances: {self.rollout_engine.num_instances}")
            print(f"  TP layout: {self.rollout_engine.tp_list}")
            for cfg in self.rollout_engine.instance_configs:
                print(f"    {cfg['instance_id']}: TP={cfg['tp_degree']}, "
                      f"GPU={cfg['gpu_ids']}, port={cfg['port']}")

    def _setup_homogeneous_engine(self):
        """Setup homogeneous engine."""
        rollout_backend = str(self.config.rollout_backend).lower()
        if rollout_backend == "mock":
            self.rollout_engine = MockRolloutEngine(model_path=self.config.model_path)
            if self.is_main_process:
                print("Using mock rollout engine for training-loop smoke testing")
            return

        vllm_endpoints_str = self.config.vllm_endpoints or ""
        if not vllm_endpoints_str:
            vllm_endpoints_str = os.environ.get("VLLM_ENDPOINTS", "")

        if vllm_endpoints_str:
            endpoints = [ep.strip() for ep in vllm_endpoints_str.split(",") if ep.strip()]
            self.rollout_engine = MultiInstanceRolloutEngine(
                model_path=self.config.model_path,
                endpoints=endpoints,
            )
            if self.is_main_process:
                print(f"Using multi-host vLLM endpoints: {endpoints}")
        else:
            num_instances = self.config.vllm_num_instances
            if num_instances <= 0:
                num_instances = max(
                    1, self.config.rollout_gpus // max(1, self.config.vllm_tp_size)
                )
            self.rollout_engine = MultiInstanceRolloutEngine(
                host=self.config.vllm_host,
                base_port=self.config.vllm_port,
                num_instances=num_instances,
                model_path=self.config.model_path,
            )

    # ----------------------------------------------------------------
    # Task Factory
    # ----------------------------------------------------------------

    def _create_rollout_task(self, task_input: TaskInput):
        """Create rollout task."""
        workflow = self.workflow
        bounded = getattr(self, "_bounded_rollout_production", False)
        exact_sampling = getattr(self.config, "grpo_objective", "legacy") == "decoupled"

        async def _execute():
            try:
                rollout_engine = self.rollout_engine
                if rollout_engine is None:
                    raise RuntimeError("rollout engine is not initialized")

                timeout_s = float(os.environ.get("ROLLOUT_TASK_TIMEOUT_S", "900"))
                trajectory = await asyncio.wait_for(
                    workflow.run_episode(
                        rollout_engine,
                        task_input.data,
                        version=task_input.version,
                        rollout_index=task_input.rollout_index,
                    ),
                    timeout=timeout_s,
                )
                if "task_id" in trajectory and (
                        type(trajectory["task_id"]) is not type(task_input.task_id)
                        or trajectory["task_id"] != task_input.task_id):
                    raise SamplingEvidenceError("Rollout trajectory task ID differs from its actual dispatched task")
                trajectory["task_id"] = task_input.task_id
                trajectory["grpo_group_id"] = (
                    task_input.group_id or f"task:{task_input.task_id}"
                )
                trajectory["grpo_rollout_index"] = task_input.rollout_index

                if not bounded:
                    if exact_sampling:
                        current_revision = self.train_engine.optimizer_revision
                        sample_revision = trajectory.get("sample_revision")
                        if type(sample_revision) is not int or not 0 <= sample_revision <= current_revision:
                            raise SamplingEvidenceError("Invalid actual sampling revision")
                    else:
                        current_revision = self.train_engine.get_version()
                        versions = trajectory.get("versions")
                        sample_revision = versions.min().item() if versions is not None else task_input.version
                    age = current_revision - sample_revision
                    if age > self.config.max_head_offpolicyness:
                        return None
                return trajectory

            except asyncio.TimeoutError:
                if self.is_main_process:
                    print(
                        f"ERROR: Rollout task_id={task_input.task_id} "
                        "failed: task_timeout",
                        flush=True,
                    )
                return {
                    "status": "failed",
                    "failure_reason": "task_timeout",
                    "task_id": task_input.task_id,
                    "grpo_group_id": task_input.group_id or f"task:{task_input.task_id}",
                }
            except Exception as e:
                if not (bounded or exact_sampling or isinstance(e, SamplingEvidenceError)):
                    if self.is_main_process:
                        print(f"ERROR: Rollout task_id={task_input.task_id} failed: {e}")
                    return None
                dispatcher = getattr(self, "dispatcher", None)
                if dispatcher is not None:
                    dispatcher.report_fatal_error(e)
                raise

        return _execute

    def _create_data_generator(self, dataset, workflow):
        """Create data generator."""
        from torch.utils.data import DistributedSampler

        source_world_size = (
            self._rollout_source_world_size
            if self._rollout_source_world_size is not None
            else self.train_engine.get_data_parallel_world_size()
        )
        source_rank = (
            self._rollout_source_rank
            if self._rollout_source_rank is not None
            else self.train_engine.get_data_parallel_rank()
        )
        sampler = DistributedSampler(
            dataset,
            num_replicas=int(source_world_size),
            rank=int(source_rank or 0),
            shuffle=True,
            seed=int(getattr(self.config, "seed", 0)),
        )

        dataloader = DataLoader(
            dataset,
            batch_size=1,
            sampler=sampler,
            collate_fn=lambda batch: batch,
        )

        n_samples = int(self.config.n_samples)
        if n_samples < 1:
            raise ValueError(f"n_samples must be positive; got {n_samples}")

        for epoch in itertools.count():
            sampler.set_epoch(epoch)
            for sample_index, batch in enumerate(dataloader):
                for item in batch:
                    dp_rank = (
                        self._rollout_source_rank
                        if self._rollout_source_rank is not None
                        else self.train_engine.get_data_parallel_rank()
                    )
                    group_id = f"dp{dp_rank}:epoch{epoch}:sample{sample_index}"
                    for rollout_index in range(n_samples):
                        task_id = self._task_counter
                        self._task_counter += 1
                        if not isinstance(item, dict):
                            raise TypeError(
                                "GRPO items must be dictionaries so that a stable group ID can be attached"
                            )
                        yield TaskInput(
                            task_id=task_id,
                            data=item,
                            version=self.train_engine.get_version(),
                            group_id=group_id,
                            rollout_index=rollout_index,
                        )

    def _start_stream_sources(self, step, data_gen):
        from RL_Framework.infra.elastic.in_step_training import _verify_lanes
        from RL_Framework.infra.execution.stream_sources import StreamSources

        self._source_training_batch = []
        source_count = getattr(self, "_rollout_source_world_size", None) or 1
        self._stream_sources = None
        if source_count > 1:
            store = dist.PrefixStore(f"libra/stream-sources/{step}/", dist.distributed_c10d._get_default_store())
            quotas = complete_group_sample_counts(self.config.batch_size, self.config.n_samples, source_count)
            self._stream_sources = StreamSources(store, quotas)

        def start():
            if self.dispatcher is None:
                return
            quota = self._source_batch_sample_count() if source_count > 1 else self.config.batch_size
            if not quota:
                return
            self.dispatcher.start_production(data_gen, self.config.n_samples)
            if source_count > 1 and self._rollout_source_rank != 0:
                self._stream_sources.forward(self._rollout_source_rank, self.dispatcher,
                                             int(self.train_engine.optimizer_revision), quota,
                                             self._source_training_batch)

        _verify_lanes(self, start, f"Streamed update {step} could not start")

    def _collect_stream_groups(self, revision, *, wait_s=0.):
        if self._stream_sources is not None:
            return self._stream_sources.collect(self.dispatcher, revision, self._source_training_batch, wait_s)
        rows = self.dispatcher.collect_ready_groups(revision, wait_s=wait_s)
        self._source_training_batch.extend(rows)
        return rows

    def _collect_complete_grpo_batch(self, data_gen, batch_size: int):
        """Wait for complete groups reserved for this optimizer revision."""
        if not getattr(self, "_bounded_rollout_production", False):
            return self._collect_legacy_grpo_batch(data_gen, batch_size)
        if batch_size == 0:
            return []
        self.dispatcher.start_production(data_gen, int(self.config.n_samples))
        revision = int(self.train_engine.optimizer_revision)
        batch = self.dispatcher.collect_batch(batch_size, revision)
        self._source_training_batch = batch
        return batch

    def _collect_legacy_grpo_batch(self, data_gen, batch_size: int):
        """Consume ready groups and pull work using the configured legacy cadence."""
        from RL_Framework.infra.elastic.batch_partition import unique_group_members

        n_samples = int(self.config.n_samples)
        if batch_size < 0 or n_samples < 1 or batch_size % n_samples:
            raise ValueError("requested batch must contain complete GRPO groups")
        planner_cfg = self.config.global_resource_planner
        collection_timeout = float(planner_cfg.runtime_batch_collection_timeout_s)
        timeout = collection_timeout if collection_timeout > 0 else None
        max_retries = int(planner_cfg.runtime_batch_collection_max_retries)
        pending = self._pending_grpo_groups
        consumed = self._consumed_grpo_group_ids
        selected = []
        retries = 0
        while len(selected) < batch_size:
            for group_id, members in list(pending.items()):
                if str(group_id) in consumed:
                    del pending[group_id]
                    continue
                members = unique_group_members(members, n_samples)
                if len(members) < n_samples:
                    pending[group_id] = members
                    continue
                selected.extend(members[:n_samples])
                consumed.add(str(group_id))
                del pending[group_id]
                if len(selected) == batch_size:
                    return selected

            if not self.is_main_process:
                with self._runtime_follow_lock:
                    self._follow_applied_runtime_reconfiguration_if_available(
                        self._runtime_reconfiguration_coord_dir(),
                    )
            try:
                peek = getattr(self.dispatcher, "peek_ready_data", None)
                ready = len(peek()) if callable(peek) else 0
                is_paused = getattr(self.dispatcher, "is_paused", None)
                if ready or (callable(is_paused) and is_paused()):
                    results = self.dispatcher.wait_results(
                        count=min(ready or 1, batch_size - len(selected)), timeout=timeout,
                    )
                    raw_batch = [result.data for result in results]
                else:
                    pending_members = sum(len(members) for members in pending.values())
                    needed = max(1, batch_size - len(selected) - pending_members)
                    raw_batch = self.dispatcher.active_submit_and_wait(
                        input_generator=data_gen, batch_size=needed, timeout=timeout,
                    )
            except TimeoutError as error:
                retries += 1
                if self.is_main_process:
                    print(f"[BatchCollection] timeout retry={retries}/{max_retries} error={error}")
                if retries > max_retries:
                    return selected
                continue

            successes = [row for row in raw_batch if isinstance(row, dict) and row.get("status") != "failed"]
            if self.staleness_manager is not None:
                self.staleness_manager.on_batch_consumed(len(successes))
            for row in successes:
                group_id = str(row["grpo_group_id"])
                if group_id not in consumed:
                    pending.setdefault(group_id, []).append(row)
            # Bound abandoned incomplete groups while preserving complete inventory.
            max_pending_groups = max(64, batch_size * 8)
            if len(pending) > max_pending_groups:
                for group_id, members in list(pending.items()):
                    if len(pending) <= max_pending_groups:
                        break
                    if len(unique_group_members(members, n_samples)) < n_samples:
                        del pending[group_id]
        return selected

    def _compute_advantages(self, trajectories):
        """Compute advantages."""
        if not trajectories:
            return trajectories

        grouped: dict[str, list[tuple[dict[str, Any], torch.Tensor]]] = defaultdict(list)
        for index, traj in enumerate(trajectories):
            rewards = traj["rewards"].reshape(-1).float()
            if rewards.numel() != 1:
                raise ValueError(
                    "The current GRPO implementation requires exactly one outcome reward per trajectory"
                )
            group_id = str(traj.get("grpo_group_id", f"singleton:{index}"))
            grouped[group_id].append((traj, rewards[0]))

        zero_variance_groups = 0
        singleton_groups = 0
        for members in grouped.values():
            scores = torch.stack([score for _, score in members])
            if len(members) == 1:
                # Match verl's singleton fallback: no group baseline is available.
                normalized = scores
                singleton_groups += 1
            else:
                mean = scores.mean()
                std = scores.std()
                if not torch.isfinite(std) or std <= 1e-6:
                    normalized = torch.zeros_like(scores)
                    zero_variance_groups += 1
                else:
                    normalized = (scores - mean) / (std + 1e-6)
            for (traj, _), advantage in zip(members, normalized):
                traj["advantages"] = advantage.reshape(1)

        self._advantage_stats = {
            "grpo_num_groups": len(grouped),
            "grpo_mean_group_size": len(trajectories) / max(len(grouped), 1),
            "grpo_singleton_groups": singleton_groups,
            "grpo_zero_variance_groups": zero_variance_groups,
        }

        return trajectories

    def _wait_for_all_ranks_after_rollout(
        self,
        step: int,
        trajectories: list[dict[str, Any]],
    ) -> None:
        """Wait outside NCCL until all ranks finish long rollout collection."""
        if not dist.is_initialized() or self.world_size <= 1:
            return

        sync_root = Path(
            os.environ.get(
                "ROLLOUT_RANK_READY_DIR",
                os.path.join(self.config.log_dir, "rank_ready"),
            )
        )
        job_id = os.environ.get("SLURM_JOB_ID", "local")
        step_dir = sync_root / f"job_{job_id}" / f"step_{step}"
        step_dir.mkdir(parents=True, exist_ok=True)

        ready_path = step_dir / f"rank_{self.rank}.json"
        self._write_json_atomic(
            ready_path,
            {
                "rank": int(self.rank),
                "local_rank": int(self.local_rank),
                "world_size": int(self.world_size),
                "batch_size": len(trajectories),
                "sequence_lengths": [
                    int(traj["input_ids"].shape[-1]) for traj in trajectories
                ],
                "output_lengths": [
                    int(traj.get("output_len", 0)) for traj in trajectories
                ],
                "turn_counts": [
                    int(traj.get("n_turns", 0)) for traj in trajectories
                ],
                "ready_at": time.time(),
            },
        )

        timeout = float(os.environ.get("ROLLOUT_RANK_READY_TIMEOUT", "86400"))
        poll_interval = float(os.environ.get("ROLLOUT_RANK_READY_POLL_INTERVAL", "0.05"))
        deadline = time.monotonic() + timeout if timeout > 0 else float("inf")
        expected = [step_dir / f"rank_{rank}.json" for rank in range(self.world_size)]
        while True:
            missing = [path.name for path in expected if not path.exists()]
            if not missing:
                break
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"Timed out waiting for rollout completion at step {step}; "
                    f"missing={missing[:8]}"
                )
            time.sleep(poll_interval)

        if self.config.global_resource_planner.runtime_use_nccl_barrier_after_rollout:
            dist.barrier()

    def _wait_for_all_ranks_before_weight_sync(self, step: int) -> None:
        """Wait outside NCCL until all ranks are ready to checkpoint weights."""
        if not dist.is_initialized() or self.world_size <= 1:
            return

        sync_root = Path(
            os.environ.get(
                "WEIGHT_SYNC_RANK_READY_DIR",
                os.path.join(self.config.log_dir, "weight_sync_rank_ready"),
            )
        )
        job_id = os.environ.get("SLURM_JOB_ID", "local")
        step_dir = sync_root / f"job_{job_id}" / f"step_{step}"
        step_dir.mkdir(parents=True, exist_ok=True)

        ready_path = step_dir / f"rank_{self.rank}.json"
        self._write_json_atomic(
            ready_path,
            {
                "rank": int(self.rank),
                "local_rank": int(self.local_rank),
                "world_size": int(self.world_size),
                "is_batch_source": bool(self._is_rollout_source()),
                "ready_at": time.time(),
            },
        )

        timeout = float(
            os.environ.get(
                "WEIGHT_SYNC_RANK_READY_TIMEOUT",
                os.environ.get("ROLLOUT_RANK_READY_TIMEOUT", "86400"),
            )
        )
        poll_interval = float(
            os.environ.get("WEIGHT_SYNC_RANK_READY_POLL_INTERVAL", "0.05")
        )
        deadline = time.monotonic() + timeout if timeout > 0 else float("inf")
        expected = [step_dir / f"rank_{rank}.json" for rank in range(self.world_size)]
        while True:
            missing = [path.name for path in expected if not path.exists()]
            if not missing:
                break
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"Timed out waiting for weight-sync readiness at step {step}; "
                    f"missing={missing[:8]}"
                )
            time.sleep(poll_interval)

        if self.config.global_resource_planner.runtime_use_nccl_barrier_before_weight_sync:
            dist.barrier()

    def _trace_train_phase(self, step: int, phase: str, **details: Any) -> None:
        phase = str(phase)
        if self._phase_tracer is not None:
            if phase.endswith("_start"):
                self._phase_tracer.start(step, phase[:-6], details)
            elif phase.endswith("_done"):
                self._phase_tracer.end(step, phase[:-5], details)
            else:
                self._phase_tracer.end(step, phase, details)
        if not self._trace_train_phases:
            return
        payload = " ".join(f"{key}={value}" for key, value in sorted(details.items()))
        if payload:
            payload = " " + payload
        print(
            f"[TrainPhase] rank={self.rank} step={step} phase={phase}{payload}",
            flush=True,
        )

    def train(self, workflow, dataset=None):
        """Train."""
        self.setup(workflow)

        if dataset is None:
            raise ValueError("dataset cannot be None")
        if self.start_step < 0 or self.start_step >= self.config.total_steps:
            raise ValueError(
                "RL_TRAIN_START_STEP must be in [0, total_steps): "
                f"start_step={self.start_step}, total_steps={self.config.total_steps}"
            )


        data_gen = self._create_data_generator(dataset, workflow)

        local_batch_size = self._source_batch_sample_count()

        if self.is_main_process:
            print("\nStarting asynchronous pipeline training")
            print(f"Total steps: {self.config.total_steps}")
            print(f"Start step: {self.start_step}")
            print(f"global_batch_size: {self.config.batch_size}")
            print(f"local_batch_size_per_dp_replica: {local_batch_size}")
            print("=" * 60)

        start_time = time.time()

        for step in range(self.start_step, self.config.total_steps):
            self.global_step = step
            step_start = time.time()
            self._trace_train_phase(step, "step_start")
            if not self._bounded_rollout_production:
                self._configure_sync_aware_rollout_prefetch(step=step, batch_size=local_batch_size)

            if self.is_main_process:
                # Reconcile late hybrid joins and check for a natural Pipeline Slack Window
                # (training awaiting fresh rollout batches) to enact any deferred Tier-2
                # Core Pool rebuild before opening the next step to peers (§4.4, §7.4).
                if self.runtime_elastic_executor is not None:
                    self.runtime_elastic_executor.hybrid_runtime_state()
                self._run_tier2_slack_rebuild_at_pre_boundary(step)
            else:
                self._trace_train_phase(step, "follow_reconfig_start")
                self._runtime_reconfiguration_boundary(step, "pre")
                self._trace_train_phase(step, "follow_reconfig_done")
            from RL_Framework.infra.elastic.rollout_lifecycle import ensure_batch_supply
            ensure_batch_supply(self)
            active_hybrid_ids = self._prepare_elastic_training_step(step)
            # Reconfiguration can change the number of DP data sources.
            local_batch_size = self._source_batch_sample_count()

            if self._use_heterogeneous and hasattr(self.rollout_engine, "notify_epoch_start"):
                self.rollout_engine.notify_epoch_start(epoch=step)


            self._trace_train_phase(step, "collect_batch_start")
            streamed = gradient_only_workers(self.config)
            if streamed:
                train_start = time.time()
                stats, recompute_time, global_batch, rollout_time, advantage_time = (
                    self._run_streamed_core_update(step, data_gen, active_hybrid_ids)
                )
                batch = global_batch
            else:
                batch, participants = self._collect_fixed_global_batch(
                    data_gen, local_batch_size, active_hybrid_ids,
                )
                self._trace_train_phase(step, "collect_batch_done", batch_size=len(batch))
                if getattr(self.config, "grpo_objective", "legacy") == "decoupled":
                    # Padding, advantages and anchors belong to this training view.
                    batch = [dict(row) for row in batch]

                align_trajectories = getattr(
                    self.train_engine,
                    "align_distributed_trajectories",
                    None,
                )
                if callable(align_trajectories):
                    self._trace_train_phase(step, "align_start")
                    batch = align_trajectories(batch)
                    self._trace_train_phase(step, "align_done")

                rollout_time = time.time() - step_start


                adv_start = time.time()
                self._trace_train_phase(step, "advantage_start")
                batch = self._compute_advantages(batch)
                global_batch = batch
                batch = self._assign_fixed_global_batch(step, global_batch, participants)
                advantage_time = time.time() - adv_start
                self._trace_train_phase(step, "advantage_done")


                recompute_time = 0.0
                if self.config.recompute_logprobs:
                    recompute_start = time.time()
                    self._trace_train_phase(step, "recompute_logprobs_start")
                    self.train_engine.recompute_logprobs(batch)
                    recompute_time = time.time() - recompute_start
                    self._trace_train_phase(
                        step,
                        "recompute_logprobs_done",
                        seconds=f"{recompute_time:.3f}",
                    )


                train_start = time.time()
                self._trace_train_phase(step, "grpo_update_start")
                stats = self.train_engine.grpo_update(batch, ppo_epochs=self.config.ppo_epochs)
            if not streamed:
                stats.update(self._batch_reward_stats(step, global_batch))
            train_time = time.time() - train_start
            if streamed:
                train_time -= (recompute_time + stats["group_supply_wait_s"] + stats["prior_publication_wait_s"]
                               + stats["prior_publication_export_s"])
            self._trace_train_phase(
                step,
                "grpo_update_done",
                seconds=f"{train_time:.3f}",
            )


            unfinished = 0
            if streamed and self._stream_sources is not None:
                self._stream_sources.close()
            if self._bounded_rollout_production and self.dispatcher is not None:
                if local_batch_size:
                    self.dispatcher.retire_batch(
                        self._source_training_batch, int(self.train_engine.optimizer_revision),
                    )
                    if streamed and step + 1 < self.config.total_steps:
                        unfinished = self.staleness_manager.current_batch_unfinished()
                    self._source_training_batch = []
                if step + 1 == self.config.total_steps:
                    self.dispatcher.destroy()
                    self.dispatcher = self.async_runner = None
                    if self.runtime_elastic_executor is not None:
                        self.runtime_elastic_executor.dispatcher = None
            if streamed:
                if step + 1 < self.config.total_steps and self._rollout_source_world_size > 1:
                    counts = [None] * self.world_size
                    dist.all_gather_object(counts, unfinished, group=self.control)
                    unfinished = sum(counts)
                if self.is_main_process:
                    stats["experiment_loan"]["next_batch_unfinished_trajectories"] = (
                        unfinished if step + 1 < self.config.total_steps else None
                    )
            should_sync = self.config.sync_interval > 0 and (step + 1) % self.config.sync_interval == 0
            publish_after_post = should_sync and self._bounded_rollout_production
            weight_sync_time, rollout_sync_drain = 0.0, None
            if should_sync and not publish_after_post:
                weight_sync_time, rollout_sync_drain = self._periodic_weight_sync(step)
            step_total_time = time.time() - step_start


            stats["n_trajectories"] = self.config.batch_size if streamed else len(global_batch)
            stats["local_n_trajectories"] = self.train_engine._elastic_batch_partition[0] if streamed else len(batch)
            stats["rollout_time"] = rollout_time
            stats["train_time"] = train_time
            stats["weight_sync_time"] = weight_sync_time
            if rollout_sync_drain is not None:
                stats["rollout_sync_drain"] = rollout_sync_drain
            stats["advantage_time"] = advantage_time
            stats["recompute_logprob_time"] = recompute_time
            stats["step_time"] = step_total_time
            stats["version"] = self.train_engine.get_version()
            stats.update(self._advantage_stats)
            self.stats = stats


            if getattr(self, "_batch_loan", None) is not None:
                from RL_Framework.infra.elastic.in_step_lending import finish_in_step_loan
                finish_in_step_loan(self, step, stats)

            profiled_sequences = None
            history_resource_config = None
            if self.is_main_process:
                if self.runtime_elastic_executor is not None:
                    self.runtime_elastic_executor.slack_detector.observe_step_timings(
                        rollout_wait_s=float(rollout_time),
                        train_step_s=float(train_time + recompute_time),
                    )
                if publish_after_post:
                    if self.history_collector is not None:
                        # The update used the topology before the POST boundary.
                        history_resource_config = self._resource_config_snapshot
                        profiled_sequences = self._history_sequence_records(global_batch)
                        self.history_collector.record_length_profile(step, profiled_sequences)
                else:
                    self._record_history_step(step, global_batch, stats,
                                              rollout_time, train_time,
                                              weight_sync_time, advantage_time,
                                              recompute_time, step_total_time)
                self._trace_train_phase(step, "resource_planner_start")
                self._run_global_resource_planner_at_boundary(step, global_batch, stats)
                self._trace_train_phase(step, "resource_planner_done")
            else:
                self._trace_train_phase(step, "follow_reconfig_after_step_start")
                self._runtime_reconfiguration_boundary(step, "post")
                self._trace_train_phase(step, "follow_reconfig_after_step_done")


            overlap = False
            if publish_after_post and getattr(self, "_layout_published_revision", None) == step + 1:
                if self.dispatcher is not None and self.staleness_manager.group_reservations_enabled:
                    self.dispatcher.on_publication(step + 1)
            elif publish_after_post:
                overlap = streamed and step + 1 < self.config.total_steps and not self._evaluation_due(step)
                if overlap:
                    self._start_stream_publication(step)
                else:
                    weight_sync_time, _ = self._periodic_weight_sync(step)
            stats["weight_sync_time"] = weight_sync_time
            stats["step_time"] = time.time() - step_start
            stats["version"] = self.train_engine.get_version()
            if overlap:
                self._stream_publication_log = (step, global_batch, stats, profiled_sequences, history_resource_config, step_start)
            else:
                self._record_step_result(step, global_batch, stats, profiled_sequences, history_resource_config)
            self._run_periodic_evaluation(workflow, dataset, step)


            if (
                self.is_main_process
                and (
                    step % 10 == 0
                    or self.config.total_steps <= 10
                    or step == self.config.total_steps - 1
                )
            ):
                elapsed = time.time() - start_time
                sm_stats = (
                    self.staleness_manager.get_stats()
                    if self.staleness_manager is not None
                    else None
                )
                print(f"\nStep {step}/{self.config.total_steps}")
                print(f"  Time: {elapsed:.1f}s (rollout={rollout_time:.1f}s, train={train_time:.1f}s)")
                print(f"  Loss: {stats.get('loss', 0):.4f}")
                print(f"  PG Loss: {stats.get('pg_loss', 0):.4f}")
                print(f"  KL: {stats.get('kl', 0):.4f}")
                print(f"  Reward: {stats.get('reward_mean', 0):.4f}")
                print(f"  Trajectories: {len(global_batch)}")
                print(f"  Version: {self.train_engine.get_version()}")
                print(
                    "  Pipeline: "
                    f"running={getattr(sm_stats, 'running', 0)}, "
                    f"accepted={getattr(sm_stats, 'accepted', 0)}"
                )


            if self._use_heterogeneous and hasattr(self.rollout_engine, "notify_epoch_end"):
                self.rollout_engine.notify_epoch_end(epoch=step)


            if self.config.save_interval > 0 and step % self.config.save_interval == 0 and step > 0:
                self._save_checkpoint()


        total_time = time.time() - start_time
        self._cleanup(wait_for_hybrid_tasks=True)
        if self.is_main_process:
            print("\n" + "=" * 60)
            print(f"Training complete. Total time: {total_time:.1f}s")
            print("=" * 60)

    def _record_step_result(self, step, batch, stats, profiled_sequences, resource_config):
        if profiled_sequences is not None:
            self._record_history_step(
                step, batch, stats, stats["rollout_time"], stats["train_time"], stats["weight_sync_time"],
                stats["advantage_time"], stats["recompute_logprob_time"], stats["step_time"],
                profiled_sequences=profiled_sequences, resource_config=resource_config,
            )
        self._log_to_wandb(stats, step)

    def _batch_reward_stats(self, step, global_batch):
        reward_start = time.time()
        self._trace_train_phase(step, "reward_compute_start")
        reward_values = torch.cat(
            [traj["rewards"].reshape(-1).float() for traj in global_batch]
        )
        stats = {
            "reward_mean": float(reward_values.mean()),
            "reward_std": float(reward_values.std(unbiased=False)),
            "reward_min": float(reward_values.min()),
            "reward_max": float(reward_values.max()),
        }
        self._trace_train_phase(
            step,
            "reward_compute_done",
            seconds=f"{time.time() - reward_start:.6f}",
            reward_count=int(reward_values.numel()),
        )
        return stats

    def _run_streamed_core_update(self, step, data_gen, active_hybrid_ids):
        from RL_Framework.infra.elastic.in_step_training import WaterlevelLoan, _broadcast
        from RL_Framework.infra.elastic.streamed_groups import held_core_groups

        engine = self.train_engine
        count = self.config.batch_size
        group_size = self.config.n_samples
        revision = int(engine.optimizer_revision)
        main = self.is_main_process
        batch = []
        advantage_time = 0.
        advantages = defaultdict(int)
        first_group_at = None
        started = time.monotonic()
        loan = WaterlevelLoan(self, step)
        loan.prepare()
        self._start_stream_sources(step, data_gen)
        if main:
            pool = getattr(self.runtime_elastic_executor, "elastic_pool", None)
            if pool is not None:
                active_hybrid_ids = set(active_hybrid_ids) | {
                    identity for identity, record in pool.membership_snapshot().items()
                    if record["role"] in {"hybrid_joining", "hybrid_training"}
                }
        loan.arm()
        engine.set_elastic_training_step(step, ())

        def fill(remaining):
            nonlocal advantage_time, first_group_at
            rows = self._collect_stream_groups(revision)
            if not rows:
                return
            if first_group_at is None:
                first_group_at = time.monotonic()
                self._trace_train_phase(step, "first_legal_group", group_id=rows[0]["grpo_group_id"])
            aligned = engine.align_distributed_trajectories([dict(row) for row in rows], shared_shapes=True)
            for offset in range(0, len(rows), group_size):
                group = aligned[offset:offset + group_size]
                adv_started = time.monotonic()
                self._compute_advantages(group)
                advantage_time += time.monotonic() - adv_started
                for key in ("grpo_singleton_groups", "grpo_zero_variance_groups"):
                    advantages[key] += self._advantage_stats[key]
                remaining[group[0]["grpo_group_id"]] = group
                batch.extend(group)
            if len(batch) == count:
                self._trace_train_phase(step, "collect_batch_done", batch_size=count)

        claims = {}
        owned = held_core_groups(self, step, batch, active_hybrid_ids, fill, loan, claims)
        try:
            stats, recompute_s = engine.grpo_update_grouped(owned, global_sample_count=count)
        except Exception as exc:
            # If backward failed while holding a group, re-enter the claims
            # protocol so every Core observes the failed assignment.
            owned.throw(exc)
            raise
        finally:
            owned.close()
            if main:
                self.dispatcher.set_loan_observer(None)
        summary = None
        if main:
            summary = (self._batch_reward_stats(step, batch), advantages, first_group_at - started, advantage_time)
        rewards, advantages, rollout_time, advantage_time = _broadcast(self, summary)
        stats.update(rewards)
        stats["experiment_loan"] = loan.receipt
        if main:
            stats["held_group_claims"] = claims
            self._trace_train_phase(step, "held_group_claims", **claims)
        self._trace_train_phase(step, "adam_committed", optimizer_revision=int(engine.optimizer_revision))
        self._advantage_stats = {
            **advantages, "grpo_num_groups": count // group_size, "grpo_mean_group_size": group_size,
        }
        stats.update(loan.stream_times)
        return stats, recompute_s, batch, rollout_time, advantage_time

    def _start_stream_publication(self, step):
        from RL_Framework.infra.elastic.rollout_lifecycle import _broadcast
        from RL_Framework.infra.sync.nccl_publication import NcclPublication

        self._trace_train_phase(step, "weight_sync_start")
        self._stream_publication_started_at = time.monotonic()
        error = ""
        if self.is_main_process:
            try:
                self._stream_publication = NcclPublication(self, step + 1, staged=True)
                if self._stream_publication.request is None:
                    raise RuntimeError("streamed publication requires an active rollout target")
                if self._stream_publication_pool is None:
                    self._stream_publication_pool = ThreadPoolExecutor(
                        max_workers=1, thread_name_prefix="rollout-publication")
                self._stream_publication_future = self._stream_publication_pool.submit(self._wait_stream_drain)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        _broadcast(self, {"error": f"Could not prepare rollout publication: {error}" if error else ""})
        self._stream_publication_active = True

    def _wait_stream_drain(self, attempt=0, error=None):
        from RL_Framework.infra.sync.nccl_publication import NcclPublication

        publication = self._stream_publication
        while True:
            if error is None:
                try:
                    publication.wait_for(publication.drained, self._stream_publication_stop)
                except (CancelledError, RuntimeError, TimeoutError) as exc:
                    if self._stream_publication_stop.is_set():
                        raise
                    error = str(exc)
                else:
                    self._trace_train_phase(publication.version - 1, "weight_sync_drained",
                                            snapshot_id=publication.snapshot, target_ids=list(publication.offsets))
                    return attempt
            publication.cancel_drain()
            if attempt:
                raise RuntimeError(f"Rollout publication drain failed again: {error}")
            self._trace_train_phase(publication.version - 1, "weight_sync_drain_retry", error=error)
            publication.wait_for(publication.cancelled, self._stream_publication_stop)
            publication = self._stream_publication = NcclPublication(self, publication.version, staged=True)
            attempt, error = 1, None

    def _poll_stream_publication(self):
        if not getattr(self, "_stream_publication_active", False) or not self._stream_publication_future.done():
            return None
        result = self._stream_publication_future.result()
        publication = self._stream_publication
        if publication.sent_at is None:
            # A stalled or failed collector can still cancel this drain until
            # every Core lane reaches the export boundary.
            return ("send", publication.request)
        return result

    def _wait_stream_installation(self):
        publication = self._stream_publication
        receipt = publication.wait_for(publication.poll_installation, self._stream_publication_stop)
        with self.dispatcher._reconfigure_lock:
            times = self._open_stream_admission(receipt)
            self.dispatcher.check_loan_observer()
        return ("installed", receipt, times)

    def _open_stream_admission(self, receipt):
        from RL_Framework.infra.elastic.in_step_lending import complete_in_step_publication
        from RL_Framework.infra.elastic.rollout_lifecycle import reopen_after_publication

        revision = receipt["version"]
        reopen_after_publication(self)
        complete_in_step_publication(self)
        self.dispatcher.on_publication(revision)
        elapsed = time.monotonic() - self._stream_publication_started_at
        opened_at = time.time()
        self.last_publication = receipt
        self._trace_train_phase(revision - 1, "weight_sync_admission_open", revision=revision,
                                snapshot_id=receipt["snapshot_id"], target_ids=receipt["target_ids"])
        return elapsed, opened_at

    def _apply_stream_publication(self, event):
        from RL_Framework.infra.elastic.in_step_lending import complete_in_step_publication
        from RL_Framework.infra.elastic.rollout_lifecycle import reopen_after_publication
        from RL_Framework.infra.sync.nccl_publication import send_publication

        action, payload = event[:2]
        publication = getattr(self, "_stream_publication", None)
        if action == "send":
            step = payload["version"] - 1
            self._trace_train_phase(step, "weight_sync_export_start")
            from RL_Framework.infra.elastic.rollout_lifecycle import _broadcast

            decision = {}
            if self.is_main_process:
                try:
                    decision = {"request": publication.begin_send()}
                except (CancelledError, RuntimeError, TimeoutError) as exc:
                    attempt = self._stream_publication_future.result()
                    self._stream_publication_future = self._stream_publication_pool.submit(
                        self._wait_stream_drain, attempt, str(exc))
                    decision = {"retry": True}
                except Exception as exc:
                    decision = {"error": f"Could not release rollout receivers: {exc}"}
            decision = _broadcast(self, decision)
            if decision.get("retry"):
                return
            send_publication(self, decision["request"], publication)
            if self.is_main_process:
                self._stream_publication_future = self._stream_publication_pool.submit(self._wait_stream_installation)
            self._trace_train_phase(step, "weight_sync_export_done")
            return
        revision = payload["version"]
        self.train_engine.set_version(revision)
        if not self.is_main_process:
            self.last_publication = payload
            reopen_after_publication(self)
            complete_in_step_publication(self)
            if self.dispatcher is not None:
                self.dispatcher.on_publication(revision)
        self._stream_publication_active = False
        self._stream_publication = None
        if publication is not None:
            publication.keepalive.clear()
        elapsed, opened_at = event[2]
        self._trace_train_phase(revision - 1, "weight_sync_done")
        step, batch, stats, sequences, resources, step_start = self._stream_publication_log
        self._stream_publication_log = None
        stats.update(weight_sync_time=elapsed, version=revision, step_time=opened_at - step_start)
        self._record_step_result(step, batch, stats, sequences, resources)

    def _periodic_weight_sync(self, step):
        """Synchronize via the drain and publication path selected at setup."""
        from RL_Framework.infra.elastic.rollout_lifecycle import reopen_after_publication

        self._trace_train_phase(step, "weight_sync_start")
        bounded = getattr(self, "_bounded_rollout_production", False)
        rollout_sync_drain = None
        paused_here = False
        if not bounded and self.dispatcher is not None:
            started = time.time()
            paused_here = not self.dispatcher.is_paused()
            if paused_here:
                self.dispatcher.pause()
            cancelled = self.dispatcher.cancel_queued()
            active = self.dispatcher.get_runtime_metrics()["staleness_running"]
            self.dispatcher.wait_until_idle(
                timeout=float(self.config.rollout_weight_sync_timeout_s),
            )
            rollout_sync_drain = {
                "cancelled_dispatcher_queue": cancelled["dispatcher_queue"],
                "cancelled_runner_queue": cancelled["runner_queue"],
                "active_to_drain": active,
                "drain_seconds": time.time() - started,
            }
            if self.is_main_process:
                print(
                    f"[RolloutDrain] step={step} active={active} "
                    f"cancelled_dispatcher={cancelled['dispatcher_queue']} "
                    f"cancelled_runner={cancelled['runner_queue']} "
                    f"seconds={rollout_sync_drain['drain_seconds']:.3f}",
                    flush=True,
                )
        self._wait_for_all_ranks_before_weight_sync(step)
        sync_start = time.time()
        skip_rollout_sync = (
            str(self.config.rollout_weight_sync_mode).lower() == "none"
            and not self.config.require_rollout_weight_sync
        )
        if skip_rollout_sync:
            self._record_weight_sync_phase("sync_skipped")
            installed = False
        else:
            receipt = self._sync_weights(target_version=step + 1, reopen_restored=False)
            installed = self.config.weight_sync_mode != "nccl" or receipt is not None
        elapsed = time.time() - sync_start
        # A failed install exits above, before either routing or reservations open.
        if installed or not bounded:
            self.train_engine.set_version(step + 1)
        if installed:
            reopen_after_publication(self)
            if getattr(getattr(self.config, "global_resource_planner", None), "tp4_waterlevel_enabled", False):
                from RL_Framework.infra.elastic.in_step_lending import complete_in_step_publication
                complete_in_step_publication(self)
            if bounded and self.dispatcher is not None and self.staleness_manager.group_reservations_enabled:
                self.dispatcher.on_publication(step + 1)
        if not bounded and not self._rollout_unavailable_ids:
            self._rebind_rollout_engine_from_config(reason="after_weight_sync")
        if paused_here:
            self._resume_rollout_pipeline()
        self._trace_train_phase(step, "weight_sync_done")
        return elapsed, rollout_sync_drain

    def _sync_aware_rollout_limit(self, *, step: int, batch_size: int) -> int | None:
        interval = int(self.config.sync_interval or 0)
        lead_steps = int(self.config.rollout_sync_drain_lead_steps or 0)
        if interval <= 0 or lead_steps <= 0:
            return None
        steps_until_sync = interval - step % interval
        if steps_until_sync > lead_steps:
            return None
        return min(int(self.config.max_concurrent_rollouts),
                   max(1, batch_size) * steps_until_sync)

    def _configure_sync_aware_rollout_prefetch(self, *, step: int, batch_size: int) -> None:
        if self.staleness_manager is not None:
            limit = self._sync_aware_rollout_limit(step=step, batch_size=batch_size)
            self.staleness_manager.set_runtime_max_concurrent_rollouts(limit)

    def _evaluation_due(self, step):
        interval = int(self.config.eval_interval or 0)
        return interval > 0 and step > 0 and step % interval == 0

    def _run_periodic_evaluation(self, workflow, dataset, step: int):
        """Run rank-0 evaluation while other ranks wait outside NCCL collectives."""
        if not self._evaluation_due(step):
            return
        if not hasattr(workflow, "evaluate") or self.rollout_engine is None:
            return

        if self.dispatcher is not None:
            self.dispatcher.pause()

        eval_dir = os.path.join(self.config.log_dir, "eval")
        done_path = os.path.join(eval_dir, f"eval_step_{step}.done")
        error_path = os.path.join(eval_dir, f"eval_step_{step}.error")
        if self.is_main_process:
            os.makedirs(eval_dir, exist_ok=True)
            for path in (done_path, error_path):
                if os.path.exists(path):
                    os.remove(path)

        # Use a file sentinel instead of a long NCCL barrier. Full R2E eval can
        # exceed the default NCCL watchdog timeout while non-zero ranks wait.
        try:
            if self.is_main_process:
                max_samples = int(os.environ.get("EVAL_MAX_SAMPLES", os.environ.get("R2E_EVAL_MAX_SAMPLES", "0")))
                concurrency = int(os.environ.get("EVAL_CONCURRENCY", os.environ.get("R2E_EVAL_CONCURRENCY", "16")))
                threshold = float(os.environ.get("EVAL_ACCURACY_THRESHOLD", os.environ.get("R2E_EVAL_ACCURACY_THRESHOLD", "0.5")))
                eval_max_new = int(
                    os.environ.get(
                        "EVAL_MAX_NEW_TOKENS",
                        os.environ.get(
                            "R2E_EVAL_MAX_NEW_TOKENS",
                            str(self.config.max_new_tokens),
                        ),
                    )
                )
                print(
                    f"\n[Eval] step={step} samples="
                    f"{'all' if max_samples <= 0 else max_samples} "
                    f"threshold={threshold} max_new_tokens={eval_max_new}"
                )
                try:
                    eval_stats = asyncio.run(
                        workflow.evaluate(
                            self.rollout_engine,
                            dataset,
                            max_samples=max_samples,
                            concurrency=concurrency,
                            accuracy_threshold=threshold,
                            max_new_tokens=eval_max_new,
                        )
                    )
                    eval_stats["step"] = step
                    eval_records = eval_stats.pop("eval_records", [])
                    self.stats.update(eval_stats)
                    print(
                        "[Eval] "
                        f"accuracy={eval_stats['eval_accuracy']:.4f} "
                        f"threshold={eval_stats.get('eval_accuracy_threshold', threshold):.2f} "
                        f"mode={eval_stats.get('eval_mode', 'unknown')} "
                        f"reward_mean={eval_stats['eval_reward_mean']:.4f} "
                        f"reward_min={eval_stats['eval_reward_min']:.4f} "
                        f"reward_max={eval_stats['eval_reward_max']:.4f} "
                        f"failures={eval_stats['eval_failures']} "
                        f"samples={eval_stats['eval_samples']}"
                    )
                    metrics_file = os.environ.get("EVAL_METRICS_FILE", "r2e_eval_metrics.jsonl")
                    with open(os.path.join(eval_dir, metrics_file), "a", encoding="utf-8") as f:
                        import json

                        f.write(json.dumps(eval_stats, ensure_ascii=False) + "\n")
                    if eval_records:
                        samples_file = os.environ.get(
                            "EVAL_SAMPLES_FILE",
                            f"r2e_eval_samples_step_{step}.jsonl",
                        )
                        with open(os.path.join(eval_dir, samples_file), "w", encoding="utf-8") as f:
                            for record in eval_records:
                                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    if self.wandb_run is not None:
                        self.wandb_run.log(eval_stats, step=step)
                    Path(done_path).write_text("ok\n", encoding="utf-8")
                except Exception as exc:
                    Path(error_path).write_text(str(exc), encoding="utf-8")
                    raise
            else:
                wait_timeout = int(os.environ.get("EVAL_WAIT_TIMEOUT", os.environ.get("R2E_EVAL_WAIT_TIMEOUT", "86400")))
                start = time.time()
                while not os.path.exists(done_path) and not os.path.exists(error_path):
                    if time.time() - start > wait_timeout:
                        raise TimeoutError(f"Timed out waiting for eval step {step}")
                    time.sleep(10.0)
                if os.path.exists(error_path):
                    raise RuntimeError(Path(error_path).read_text(encoding="utf-8"))
        finally:
            if self.dispatcher is not None:
                self.dispatcher.resume()

    def _restore_lent_rollouts_for_publication(self):
        from RL_Framework.infra.elastic.rollout_lifecycle import restore_for_publication
        return restore_for_publication(self)

    def _reopen_restored_rollouts(self):
        from RL_Framework.infra.elastic.rollout_lifecycle import reopen_after_publication
        reopen_after_publication(self)

    def _sync_weights(self, target_version: int, *, reopen_restored: bool = True, instance_ids=None):
        """Sync weights."""
        if instance_ids is None:
            selected = getattr(self, "_publication_target_ids", None)
            if selected is not None:
                instance_ids = sorted(selected)
        if self.config.weight_sync_mode == "nccl":
            receipt = (self._sync_weights_nccl(target_version) if instance_ids is None else
                       self._sync_weights_nccl(target_version, instance_ids=instance_ids))
            if reopen_restored and instance_ids is None and receipt is not None:
                self._reopen_restored_rollouts()
            return receipt
        if self.config.weight_sync_mode == "disk":
            if self.is_main_process:
                print(f"Synchronizing weights (step={self.global_step})")

            mode = str(self.config.rollout_weight_sync_mode)
            if instance_ids is not None and mode != "restart":
                raise ValueError("Checkpoint subset publication requires restart weight sync")
            with self._rollout_export_only_context(mode):
                self.train_engine.save_weights(self.config.sync_path, self.global_step)
            self._record_weight_sync_phase("checkpoint_ready")
            if mode == "restart":
                self._sync_rollout_restart_with_sentinel(target_version, instance_ids=instance_ids)
                if reopen_restored and instance_ids is None:
                    self._reopen_restored_rollouts()
            else:
                if self.is_main_process:
                    self._cleanup_old_weights()
                    checkpoint_path = os.path.abspath(
                        os.path.join(self.config.sync_path, f"v{self.global_step}")
                    )
                    self._reload_rollout_from_checkpoint(
                        checkpoint_path=checkpoint_path,
                        target_version=target_version,
                    )
                if dist.is_initialized():
                    dist.barrier()


    def _nccl_rollout_topology(self) -> tuple[int, dict[str, int]]:
        """Derive ordered ranks from committed services and actual loan ownership."""
        from RL_Framework.infra.sync.publication_session import publication_inventory

        targets = publication_inventory(self)["targets"]
        selected = getattr(self, "_publication_target_ids", None)
        offsets, next_rank = {}, 0
        for target in targets:
            if selected is not None and target["instance_id"] not in selected:
                continue
            offsets[target["instance_id"]] = next_rank
            next_rank += target["tp_size"]
        return 1 + next_rank, offsets

    def _sync_weights_nccl(self, target_version: int, *, read_state=None, instance_ids=None):
        """Export collectively, then wait for this request's installation ACKs."""
        if str(getattr(self.train_engine, "train_backend", "")) != "megatron_core":
            raise ValueError("Direct NCCL rollout sync requires train_backend=megatron_core")
        directory_value = str(getattr(self.config, "rollout_weight_sync_control_dir", "") or "")
        if not directory_value:
            raise ValueError("NCCL weight synchronization requires rollout_weight_sync_control_dir")
        from RL_Framework.infra.sync.nccl_publication import NcclPublication, send_publication

        def command(value):
            experiment_command = getattr(self, "command", None)
            if callable(experiment_command):
                return experiment_command(value)
            packet = [value]
            if dist.is_initialized():
                dist.broadcast_object_list(packet, src=0, group=getattr(self, "control", None))
            if packet[0].get("error"):
                raise RuntimeError(packet[0]["error"])
            return packet[0]

        publication, prepared = None, None
        if self.is_main_process:
            try:
                publication = NcclPublication(self, target_version, instance_ids=instance_ids, read_state=read_state)
                prepared = dict(request=publication.begin_send() if publication.request else None)
            except Exception as exc:
                prepared = dict(error=f"Rollout publication preparation failed: {type(exc).__name__}: {exc}")
        request = command(prepared)["request"]
        if request is None:
            return None

        try:
            send_publication(self, request, publication)
            outcome = None
            if self.is_main_process:
                try:
                    while (receipt := publication.poll_installation()) is None:
                        time.sleep(publication.poll_s)
                    outcome = dict(receipt=receipt)
                except Exception as exc:
                    outcome = dict(error=f"Rollout publication failed: {type(exc).__name__}: {exc}")
            receipt = command(outcome)["receipt"]
        finally:
            if publication is not None:
                publication.keepalive.clear()
        if instance_ids is None:
            self.last_publication = receipt
        if dist.is_initialized():
            dist.barrier(group=getattr(self, "control", None))
        recorder = getattr(self, "_record_weight_sync_phase", None)
        if callable(recorder):
            recorder("sync_complete")
        return receipt

    @contextmanager
    def _rollout_export_only_context(self, mode: str):
        enabled = (
            mode == "restart"
            and str(getattr(self.train_engine, "train_backend", "")) == "megatron_core"
            and bool(self.config.rollout_weight_sync_export_only)
        )
        if not enabled:
            yield
            return

        old_value = os.environ.get("MEGATRON_ROLLOUT_EXPORT_ONLY")
        os.environ["MEGATRON_ROLLOUT_EXPORT_ONLY"] = "1"
        try:
            yield
        finally:
            if old_value is None:
                os.environ.pop("MEGATRON_ROLLOUT_EXPORT_ONLY", None)
            else:
                os.environ["MEGATRON_ROLLOUT_EXPORT_ONLY"] = old_value

    def _sync_rollout_restart_with_sentinel(self, target_version: int, *, instance_ids=None) -> None:
        """Reload rollout servers without parking non-zero ranks in NCCL."""
        control_dir_value = str(self.config.rollout_weight_sync_control_dir or "")
        if not control_dir_value:
            raise ValueError("restart weight synchronization requires rollout_weight_sync_control_dir")
        control_dir = Path(control_dir_value).resolve()
        if self.is_main_process:
            control_dir.mkdir(parents=True, exist_ok=True)

        packet = [uuid.uuid4().hex if self.is_main_process else None]
        if dist.is_initialized():
            dist.broadcast_object_list(packet, src=0, group=getattr(self, "control", None))
        snapshot_id = packet[0]
        done_path = control_dir / f"reload_done_{target_version}_{snapshot_id}.json"
        error_path = control_dir / f"reload_error_{target_version}_{snapshot_id}.json"
        if self.is_main_process:
            checkpoint_path = os.path.abspath(
                os.path.join(self.config.sync_path, f"v{self.global_step}")
            )
            try:
                self._record_weight_sync_phase("before_rollout_reload")
                self._cleanup_old_weights()
                self._reload_rollout_from_checkpoint(
                    checkpoint_path=checkpoint_path,
                    target_version=target_version,
                    instance_ids=instance_ids,
                    snapshot_id=snapshot_id,
                )
                self._record_weight_sync_phase("after_rollout_reload")
                self._write_json_atomic(
                    done_path,
                    {
                        "version": int(target_version),
                        "global_step": int(self.global_step),
                        "checkpoint_path": checkpoint_path,
                        "completed_at": time.time(),
                    },
                )
                if instance_ids is None:
                    self._record_rollout_weight_version(
                        target_version=target_version,
                        checkpoint_path=checkpoint_path,
                        instance_ids=self._current_rollout_instance_ids(),
                    )
            except Exception as exc:
                self._write_json_atomic(
                    error_path,
                    {
                        "version": int(target_version),
                        "global_step": int(self.global_step),
                        "error": str(exc),
                        "failed_at": time.time(),
                    },
                )
                raise
        else:
            self._record_weight_sync_phase("waiting_for_rollout_reload")
            timeout = float(self.config.rollout_weight_sync_timeout_s)
            deadline = time.monotonic() + timeout + 300.0
            while not done_path.exists() and not error_path.exists():
                if time.monotonic() > deadline:
                    raise TimeoutError(
                        f"Timed out waiting for rank 0 to finish reloading rolloutversion={target_version}timed out"
                    )
                time.sleep(2.0)
            if error_path.exists():
                raise RuntimeError(error_path.read_text(encoding="utf-8"))
            self._record_weight_sync_phase("rollout_reload_observed")

        # Keep a short collective after the file handshake so ranks resume the
        # training loop together without spending the reload window in NCCL.
        if dist.is_initialized():
            dist.barrier()
        self._record_weight_sync_phase("sync_complete")

    def _record_weight_sync_phase(self, phase: str) -> None:
        recorder = getattr(self.train_engine, "_record_weight_sync_phase", None)
        if not callable(recorder):
            return
        weight_file = os.path.abspath(
            os.path.join(
                self.config.sync_path,
                f"v{self.global_step}",
                "pytorch_model.bin",
            )
        )
        recorder(self.global_step, phase, weight_file)

    @staticmethod
    def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
        tmp_path = path.with_name(f"{path.name}.tmp")
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp_path.replace(path)

    def _reload_rollout_from_checkpoint(
        self,
        checkpoint_path: str,
        target_version: int,
        *,
        instance_ids=None,
        snapshot_id=None,
    ) -> None:
        mode = str(self.config.rollout_weight_sync_mode)
        required = bool(self.config.require_rollout_weight_sync)
        if mode == "none":
            if required:
                raise RuntimeError(
                    "Training weights were saved, but rollout_weight_sync_mode=none; "
                    "continuing would leave vLLM on the initial model"
                )
            return
        if mode != "restart":
            raise ValueError(f"Unsupported rollout_weight_sync_mode: {mode}")

        control_dir_value = str(self.config.rollout_weight_sync_control_dir or "")
        if not control_dir_value:
            raise ValueError("restart weight synchronization requires rollout_weight_sync_control_dir")
        control_dir = Path(control_dir_value).resolve()
        control_dir.mkdir(parents=True, exist_ok=True)

        if instance_ids is None:
            instance_ids = self._current_rollout_instance_ids()
        else:
            from RL_Framework.infra.sync.publication_session import publication_targets
            instance_ids = [target['instance_id'] for target in
                            publication_targets(self.config, instance_ids=instance_ids)]
        if not instance_ids:
            return
        reload_method = str(self.config.rollout_weight_reload_method).lower()
        if reload_method not in {"restart", "inplace"}:
            raise ValueError(
                "rollout_weight_reload_method must be 'restart' or 'inplace', "
                f"got {reload_method!r}"
            )
        reload_strategy = str(self.config.rollout_weight_reload_strategy).lower()
        if reload_strategy not in {"parallel", "serial"}:
            raise ValueError(
                "rollout_weight_reload_strategy must be 'parallel' or 'serial', "
                f"got {reload_strategy!r}"
            )

        for instance_id in instance_ids:
            (control_dir / f"ack_{instance_id}_{target_version}.json").unlink(
                missing_ok=True
            )
            (control_dir / f"error_{instance_id}_{target_version}.json").unlink(
                missing_ok=True
            )
        request = {
            "version": int(target_version),
            "checkpoint_path": checkpoint_path,
            "reload_method": reload_method,
            "reload_strategy": reload_strategy,
            "instance_ids": sorted(instance_ids),
            "created_at": time.time(),
        }
        if snapshot_id is not None:
            request["snapshot_id"] = snapshot_id
        request_tmp = control_dir / "reload_request.json.tmp"
        request_path = control_dir / "reload_request.json"
        request_tmp.write_text(json.dumps(request), encoding="utf-8")
        request_tmp.replace(request_path)

        timeout = float(self.config.rollout_weight_sync_timeout_s)
        deadline = time.monotonic() + timeout
        pending = set(instance_ids)
        acknowledgements = {}

        def read_current(path):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                return None
            if snapshot_id is None or record.get("snapshot_id") == snapshot_id:
                return record
            return None

        while pending and time.monotonic() < deadline:
            failures = {}
            for instance_id in tuple(pending):
                failure = read_current(control_dir / f"error_{instance_id}_{target_version}.json")
                if failure is not None:
                    failures[instance_id] = failure
                ack = read_current(control_dir / f"ack_{instance_id}_{target_version}.json")
                if ack is not None:
                    acknowledgements[instance_id] = ack
                    pending.remove(instance_id)
            if failures:
                raise RuntimeError(
                    f"vLLM failed to loadversion={target_version}failed: {failures}"
                )
            if pending:
                time.sleep(2.0)
        if pending:
            raise TimeoutError(
                f"Timed out waiting for vLLM to loadversion={target_version}timed out，unconfirmed instances: "
                f"{sorted(pending)}"
            )
        for instance_id, ack in acknowledgements.items():
            if (
                str(ack.get("instance_id")) != instance_id
                or int(ack.get("version", -1)) != int(target_version)
                or str(ack.get("checkpoint_path")) != checkpoint_path
                or str(ack.get("reload_method")) != reload_method
                or str(ack.get("reload_strategy")) != reload_strategy
            ):
                raise RuntimeError(
                    f"Mismatched rollout reload ACK for {instance_id}: {ack}"
                )

        reload_seconds = [
            float(ack["total_seconds"])
            for ack in acknowledgements.values()
            if "total_seconds" in ack
        ]
        timing = (
            f", slowest_reload={max(reload_seconds):.2f}s"
            if reload_seconds
            else ""
        )
        print(
            f"Rollout weight refresh complete: version={target_version}, "
            f"instances={len(instance_ids)}, method={reload_method}, "
            f"strategy={reload_strategy}{timing}"
        )

    def _current_rollout_instance_ids(self) -> list[str]:
        _, offsets = self._nccl_rollout_topology()
        return list(offsets)

    def _record_rollout_weight_version(
        self,
        *,
        target_version: int,
        checkpoint_path: str,
        instance_ids: list[str],
    ) -> None:
        control_dir_value = str(self.config.rollout_weight_sync_control_dir or "")
        if not control_dir_value:
            return
        self._write_json_atomic(
            Path(control_dir_value).resolve() / "rollout_weight_version.json",
            {
                "version": int(target_version),
                "global_step": int(self.global_step),
                "checkpoint_path": checkpoint_path,
                "instances": sorted(instance_ids),
                "updated_at": time.time(),
                "mode": str(self.config.rollout_weight_sync_mode),
            },
        )

    def _save_checkpoint(self):
        """Save checkpoint."""
        if not self.is_main_process:
            return

        checkpoint_path = os.path.join(self.config.log_dir, "checkpoints")
        os.makedirs(checkpoint_path, exist_ok=True)

        checkpoint = {
            "global_step": self.global_step,
            "stats": self._checkpoint_safe_value(self.stats),
            "config": self.config.to_dict(),
            "version": self.train_engine.get_version(),
        }

        torch.save(checkpoint, os.path.join(checkpoint_path, f"step_{self.global_step}.pt"))
        print(f"Checkpoint saved: step_{self.global_step}.pt")

    @classmethod
    def _checkpoint_safe_value(
        cls,
        value: Any,
        *,
        _seen: set[int] | None = None,
        _depth: int = 0,
        max_depth: int = 32,
    ) -> Any:
        """Build a bounded, cycle-safe snapshot for lightweight checkpoints."""
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, torch.Tensor):
            detached = value.detach().cpu()
            return detached.item() if detached.numel() == 1 else detached.tolist()
        if _depth >= max_depth:
            return "<max-depth-exceeded>"

        if _seen is None:
            _seen = set()
        value_id = id(value)
        if value_id in _seen:
            return "<recursive-reference>"

        if isinstance(value, dict):
            _seen.add(value_id)
            try:
                return {
                    str(key): cls._checkpoint_safe_value(
                        item,
                        _seen=_seen,
                        _depth=_depth + 1,
                        max_depth=max_depth,
                    )
                    for key, item in value.items()
                }
            finally:
                _seen.remove(value_id)
        if isinstance(value, (list, tuple, set)):
            _seen.add(value_id)
            try:
                return [
                    cls._checkpoint_safe_value(
                        item,
                        _seen=_seen,
                        _depth=_depth + 1,
                        max_depth=max_depth,
                    )
                    for item in value
                ]
            finally:
                _seen.remove(value_id)
        return repr(value)

    def _cleanup_old_weights(self):
        """Cleanup old weights."""
        if self.config.keep_latest_checkpoints <= 0:
            return

        weight_dirs = glob.glob(os.path.join(self.config.sync_path, "v*"))

        if len(weight_dirs) <= self.config.keep_latest_checkpoints:
            return


        version_dir_map = {}
        for wd in weight_dirs:
            basename = os.path.basename(wd)
            version_str = basename.replace("v", "")
            try:
                version_num = int(version_str)
                version_dir_map[version_num] = wd
            except ValueError:
                continue

        sorted_versions = sorted(version_dir_map.keys())
        to_delete = sorted_versions[:-self.config.keep_latest_checkpoints]

        for v in to_delete:
            try:
                weight_dir = Path(version_dir_map[v]).resolve()
                model_path_value = str(self.config.model_path or "")
                if model_path_value and Path(model_path_value).resolve() == weight_dir:
                    if self.is_main_process:
                        print(f"Preserving resume source weights: {weight_dir}")
                    continue
                shutil.rmtree(weight_dir)
                if self.is_main_process:
                    print(f"Deleted old weights: {weight_dir}")
            except Exception as e:
                print(f"WARNING: Failed to delete weights {version_dir_map[v]}: {e}")

    def _stop_stream_publication(self):
        pool = getattr(self, "_stream_publication_pool", None)
        if pool is not None:
            self._stream_publication_stop.set()
            pool.shutdown(wait=True, cancel_futures=True)
            self._stream_publication_pool = None
        publication = getattr(self, "_stream_publication", None)
        if publication is not None and publication.request and publication.sent_at is None:
            publication.cancel_drain()

    def _cleanup(self, *, wait_for_hybrid_tasks=False):
        sources = getattr(self, "_stream_sources", None)
        if sources is not None:
            sources.close()
        self._stop_stream_publication()
        if self.dispatcher is not None:
            self.dispatcher.destroy()
        elif self.async_runner is not None:
            self.async_runner.destroy()
        self.dispatcher = self.async_runner = None
        if self.runtime_elastic_executor is not None:
            self.runtime_elastic_executor.dispatcher = None
        self._runtime_follow_stop.set()
        if self._runtime_follow_thread is not None:
            self._runtime_follow_thread.join(timeout=2.0)
            self._runtime_follow_thread = None
        if self._grp_executor is not None:
            self._grp_executor.shutdown(wait=False, cancel_futures=True)
            if self._grp_future is not None:
                self._clear_runtime_reconfiguration_pending()
            self._grp_executor = None
            self._grp_future = None
            self._grp_future_step = None

        protocol = self._runtime_boundary_protocol
        if self.is_main_process:
            failure = None
            if wait_for_hybrid_tasks and self.runtime_elastic_executor is not None:
                try:
                    self.runtime_elastic_executor.wait_for_hybrid_training_tasks()
                except Exception as exc:
                    failure = exc
            try:
                if self.runtime_elastic_executor is not None:
                    self.runtime_elastic_executor.close()
                    self.runtime_elastic_executor = None
                elif self._elastic_gradient_server is not None:
                    self._elastic_gradient_server.close()
                self._elastic_gradient_server = None
            except Exception as exc:
                if failure is None:
                    failure = exc
                else:
                    print(f"Runtime executor cleanup after Hybrid task failure: {exc}", flush=True)
            try:
                if protocol is not None and not self._runtime_done_published:
                    if failure is None:
                        protocol.publish_runtime_done(status="success")
                    else:
                        protocol.publish_runtime_done(status="failed", error=str(failure))
                    self._runtime_done_published = True
            finally:
                if failure is not None:
                    raise failure
        else:
            if protocol is not None:
                protocol.wait_runtime_done(
                    timeout=float(self.config.global_resource_planner.runtime_drain_timeout_s)
                )
            if self.runtime_elastic_executor is not None:
                self.runtime_elastic_executor.close()
                self.runtime_elastic_executor = None
            elif self._elastic_gradient_server is not None:
                self._elastic_gradient_server.close()
            self._elastic_gradient_server = None

        if getattr(self, "_ring_transport", None) is not None:
            try:
                self._ring_transport.close()
            except Exception:
                pass
            self._ring_transport = None
        for svc in getattr(self, "_ring_consensus_services", ()):
            try:
                svc.close()
            except Exception:
                pass
        if hasattr(self, "_ring_consensus_services"):
            self._ring_consensus_services.clear()

        close_elastic = getattr(
            self.train_engine,
            "close_elastic_communication_domain",
            None,
        )
        if callable(close_elastic):
            close_elastic()


        if self.history_collector is not None:
            self.history_collector.finalize()

        # Tear down the independent rollout-weight TCPStore/NCCL objects while
        # torch and CUDA are still fully initialized.  Leaving this cache to
        # interpreter shutdown makes its destruction race torchrun's store
        # teardown and can abort an otherwise completed training process.
        from RL_Framework.infra.sync.nccl_weight_sync import (
            clear_communicator_cache,
        )

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        clear_communicator_cache()

        if self.wandb_run is not None:
            self.wandb_run.finish()

    def _init_wandb(self):
        """Init wandb."""
        if not self.is_main_process or not self.config.wandb_project:
            return

        try:
            import wandb

            run_name = self.config.wandb_run_name if self.config.wandb_run_name else None

            self.wandb_run = wandb.init(
                project=self.config.wandb_project,
                name=run_name,
                config={
                    "model_path": self.config.model_path,
                    "learning_rate": self.config.learning_rate,
                    "ppo_epochs": self.config.ppo_epochs,
                    "grpo_objective": getattr(self.config, "grpo_objective", "legacy"),
                    "batch_size": self.config.batch_size,
                    "kl_coef": self.config.kl_coef,
                    "clip_epsilon": self.config.clip_epsilon,
                    "max_new_tokens": self.config.max_new_tokens,
                    "n_samples": self.config.n_samples,
                    "temperature": self.config.temperature,
                    "total_steps": self.config.total_steps,
                    "max_concurrent_rollouts": self.config.max_concurrent_rollouts,
                    "max_head_offpolicyness": self.config.max_head_offpolicyness,
                    "recompute_logprobs": self.config.recompute_logprobs,
                },
            )

            print(f"Weights & Biases initialized: {self.wandb_run.name}")
        except ImportError:
            print("WARNING: wandb is not installed; skipping Weights & Biases logging")
        except Exception as e:
            print(f"WARNING: Weights & Biases initialization failed: {e}")

    def _log_to_wandb(self, stats: dict, step: int):
        """Log to wandb."""
        if self.wandb_run is None:
            return

        try:
            log_dict = {
                "step": step,
                "loss": stats.get("loss", 0),
                "pg_loss": stats.get("pg_loss", 0),
                "kl": stats.get("kl", 0),
                "reward_mean": stats.get("reward_mean", 0),
                "n_trajectories": stats.get("n_trajectories", 0),
                "version": stats.get("version", 0),
                "rollout_time": stats.get("rollout_time", 0),
                "train_time": stats.get("train_time", 0),
                "step_time": stats.get("step_time", 0),
                "reward_std": stats.get("reward_std", 0),
                "reward_min": stats.get("reward_min", 0),
                "reward_max": stats.get("reward_max", 0),
                "grpo_num_groups": stats.get("grpo_num_groups", 0),
                "grpo_mean_group_size": stats.get("grpo_mean_group_size", 0),
                "grpo_singleton_groups": stats.get("grpo_singleton_groups", 0),
                "grpo_zero_variance_groups": stats.get("grpo_zero_variance_groups", 0),
            }

            self.wandb_run.log(log_dict, step=step)
        except Exception as e:
            print(f"WARNING: Weights & Biases logging failed: {e}")



    def _init_global_resource_planner(self):
        """Init global resource planner."""
        planner_cfg = self.config.global_resource_planner
        if planner_cfg.enabled and planner_cfg.runtime_coordinate_reconfiguration_ranks:
            self._runtime_boundary_protocol = RuntimeBoundaryProtocol(
                self._runtime_reconfiguration_coord_dir(), self.rank, self.world_size,
                timeout=float(planner_cfg.runtime_peer_request_wait_s),
            )
            self._runtime_boundary_protocol.join()
        if not self.is_main_process:
            self._start_runtime_reconfiguration_follower()
            return
        if not planner_cfg.enabled:
            return
        if not self.train_engine or not self._is_rollout_source():
            return

        self.global_resource_planner = GlobalResourcePlanner.from_config(self.config)
        self.global_resource_planner.runtime_capabilities = CoreRuntimeCapabilities.from_engine(
            self.train_engine,
            planner_cfg=planner_cfg,
        )
        self.runtime_elastic_executor = RuntimeElasticExecutor(
            config=self.config,
            planner=self.global_resource_planner,
            train_engine=self.train_engine,
            rollout_engine=self.rollout_engine,
            dispatcher=self.dispatcher,
            membership_run_id=self._elastic_membership_run_id or None,
        )
        self.runtime_elastic_executor.trainer = self
        if self._runtime_boundary_protocol is not None:
            self.runtime_elastic_executor.runtime_run_id = self._runtime_boundary_protocol.run_id
        if self._elastic_gradient_server is not None:
            self.runtime_elastic_executor.gradient_server = self._elastic_gradient_server
        if planner_cfg.runtime_async_planning:
            self._grp_executor = ThreadPoolExecutor(
                max_workers=max(1, int(planner_cfg.runtime_max_pending_plans or 1)),
                thread_name_prefix="global-resource-planner",
            )
        print(
            "[GlobalResourcePlanner] enabled "
            f"interval={planner_cfg.plan_interval} "
            f"min_history={planner_cfg.min_history_size} "
            f"gain_threshold={planner_cfg.min_gain_ratio:.2%} "
            f"async={planner_cfg.runtime_async_planning}"
        )

    def _initialize_elastic_communication_domains(self) -> None:
        """Create the isolated elastic CCL domain on every training rank."""
        planner_cfg = self.config.global_resource_planner
        if not planner_cfg.enabled:
            return
        if not (
            planner_cfg.elastic_hybrid_planning_enabled
            or planner_cfg.hybrid_worker_launch_enabled
            or planner_cfg.elastic_hybrid_require_isolated_ccl
        ):
            return
        if not planner_cfg.decouple_communication_domains:
            return
        initializer = getattr(
            self.train_engine,
            "initialize_elastic_communication_domain",
            None,
        )
        if not callable(initializer):
            raise RuntimeError(
                "production EHP requires a train engine with isolated CCL support"
            )
        initializer()
        if self.is_main_process:
            state = self.train_engine.get_parallel_state()
            if not state.get("elastic_gradient_ccl_isolated", False):
                raise RuntimeError("train engine did not report an isolated elastic CCL domain")
            print(
                "[ElasticCCL] trainer setup verified isolated elastic domain "
                f"ranks={state.get('elastic_gradient_group_ranks', [])}", flush=True
            )

    def _init_nonblocking_elastic_core(self) -> None:
        """Start one gradient endpoint per training rank for EHP lanes."""
        planner_cfg = self.config.global_resource_planner
        if not planner_cfg.enabled:
            return
        if not (planner_cfg.elastic_hybrid_planning_enabled or planner_cfg.hybrid_worker_launch_enabled):
            return
        configure = getattr(self.train_engine, "configure_elastic_training", None)
        if not callable(configure):
            raise RuntimeError("EHP requires train-engine elastic gradient hooks")
        core_ids = list(getattr(self.train_engine, "get_elastic_core_replica_ids", lambda: ["dp0"])())
        replica_width = (
            max(1, int(self.config.train_tp_size or 1))
            * max(1, int(self.config.train_pp_size or 1))
            * max(1, int(self.config.train_cp_size or 1))
        )
        try:
            domain = configure(
                core_ids,
                decouple_communication_domains=bool(planner_cfg.decouple_communication_domains),
                replica_world_size=replica_width,
            )
        except TypeError:
            domain = configure(core_ids, decouple_communication_domains=bool(planner_cfg.decouple_communication_domains))
        setter = getattr(self.train_engine, "set_elastic_active_gradient_timeout", None)
        if callable(setter):
            setter(float(planner_cfg.hybrid_active_gradient_timeout_s))
        task_dir = Path(planner_cfg.hybrid_worker_task_dir)
        task_dir.mkdir(parents=True, exist_ok=True)
        endpoint_dir = Path(planner_cfg.hybrid_worker_endpoint_dir or task_dir) / "core_endpoints"
        endpoint_dir.mkdir(parents=True, exist_ok=True)

        self.train_engine.elastic_gradient_delivery_only = gradient_only_workers(self.config)
        native_receive = {}
        if self.train_engine.elastic_gradient_delivery_only:
            from RL_Framework.infra.elastic.native_nccl import receive_gradients

            native_receive["receive_nccl"] = lambda session: receive_gradients(self.train_engine, session)
        if not hasattr(self, "_ring_consensus_services"):
            self._ring_consensus_services = []
        if not hasattr(self, "_ring_transport"):
            self._ring_transport = None

        node_host = os.environ.get("SLURMD_NODENAME") or socket.gethostname()
        local_world = int(os.environ.get("LOCAL_WORLD_SIZE", "0"))
        core_world = int(getattr(self.train_engine, "world_size", os.environ.get("WORLD_SIZE", "1")))
        # A single public host alias cannot represent listeners on several Core nodes.
        multi_node = (core_world > local_world if local_world > 0
                      else int(getattr(self.config, "num_nodes", 1) or 1) > 1)
        public_host = node_host if multi_node else str(planner_cfg.gradient_server_public_host or node_host)
        bind_host = str(planner_cfg.gradient_server_host or "127.0.0.1")
        if bind_host == "127.0.0.1" and public_host not in {"", "127.0.0.1", "localhost"}:
            bind_host = "0.0.0.0"

        configure_state_xfer = getattr(self.train_engine, "configure_elastic_state_transfer", None)
        if callable(configure_state_xfer):
            if hasattr(self, "_runtime_reconfiguration_coord_dir") and hasattr(self.config, "log_dir"):
                coord_dir = self._runtime_reconfiguration_coord_dir()
            elif getattr(planner_cfg, "runtime_reconfiguration_coord_dir", ""):
                coord_dir = Path(planner_cfg.runtime_reconfiguration_coord_dir)
            else:
                coord_dir = Path(getattr(self.config, "log_dir", "./logs")) / "runtime_reconfiguration"
            configure_state_xfer(
                transport=str(getattr(planner_cfg, "state_transfer_backend", "auto") or "auto"),
                rdma_device=str(planner_cfg.native_rdma_device),
                rdma_ib_port=int(planner_cfg.native_rdma_ib_port),
                rdma_gid_index=int(planner_cfg.native_rdma_gid_index),
                per_step_async_snapshot=(
                    bool(getattr(planner_cfg, "per_step_async_snapshot_enabled", True))
                    and not bool(native_receive)
                ),
                max_retained=int(getattr(planner_cfg, "per_step_snapshot_max_retained", 2)),
                receipt_dir=coord_dir / "per_step_snapshots",
                advertised_host=public_host,
            )

        transport_backend = str(planner_cfg.gradient_transport_backend or "decoupled_ring")
        if native_receive:
            server = ElasticGradientServer(
                host=bind_host,
                port=0,
                authkey=str(planner_cfg.gradient_server_authkey),
                on_payload=self.train_engine.enqueue_hybrid_gradient_payload,
                update_timeout=float(planner_cfg.hybrid_update_timeout_s),
                **native_receive,
            )
            advertised_backend = "nccl"
        elif transport_backend in {"native_rdma", "decoupled_ring"}:
            server = NativeRDMAGradientServer(
                host=bind_host,
                port=0,
                authkey=str(planner_cfg.gradient_server_authkey),
                on_payload=self.train_engine.enqueue_hybrid_gradient_payload,
                rdma_config=NativeRDMAConfig(
                    device=str(planner_cfg.native_rdma_device),
                    gid_index=int(planner_cfg.native_rdma_gid_index),
                    ib_port=int(planner_cfg.native_rdma_ib_port),
                    max_bytes=int(planner_cfg.native_rdma_max_bytes),
                    chunk_bytes=int(planner_cfg.decoupled_ring_chunk_bytes),
                ),
                update_timeout=float(planner_cfg.hybrid_update_timeout_s),
            )
            advertised_backend = "native_rdma"
        else:
            server = ElasticGradientServer(
                host=bind_host,
                port=0,
                authkey=str(planner_cfg.gradient_server_authkey),
                on_payload=self.train_engine.enqueue_hybrid_gradient_payload,
                update_timeout=float(planner_cfg.hybrid_update_timeout_s),
            )
            advertised_backend = "tcp"
        endpoint = server.start()
        self._elastic_gradient_server = server
        if self.is_main_process and self.runtime_elastic_executor is not None:
            self.runtime_elastic_executor.gradient_server = server
        lane = getattr(self.train_engine, "get_elastic_lane_state", lambda: {})()
        self._write_json_atomic(
            endpoint_dir / f"rank_{self.rank}.json",
            {**endpoint.to_dict(), **lane, "host": public_host, "backend": advertised_backend},
        )
        session_path = task_dir / "membership_session.json"
        ring_consensus_dir = task_dir / "ring_consensus"
        if self.is_main_process:
            self._write_json_atomic(session_path, {"run_id": uuid.uuid4().hex})
            if transport_backend == "decoupled_ring" and not native_receive and domain is not None:
                from RL_Framework.infra.elastic.consensus_control_plane import RingConsensusService

                ring_consensus_dir.mkdir(parents=True, exist_ok=True)
                for lane_idx in range(max(1, int(replica_width))):
                    svc = RingConsensusService(
                        host=bind_host,
                        port=0,
                        authkey=str(planner_cfg.gradient_server_authkey),
                        heartbeat_timeout_s=float(planner_cfg.decoupled_ring_heartbeat_timeout_s),
                    )
                    _, c_port = svc.start()
                    self._ring_consensus_services.append(svc)
                    self._write_json_atomic(
                        ring_consensus_dir / f"lane_{lane_idx}.json",
                        {"host": public_host, "port": int(c_port)},
                    )
        # Reuse the existing endpoint setup barrier: the fresh leader record
        # must be visible before any rank accepts membership from this run.
        if dist.is_initialized():
            dist.barrier()
        if transport_backend == "decoupled_ring" and not native_receive and domain is not None:
            from RL_Framework.infra.elastic.decoupled_ring_transport import DecoupledRingAllReduceTransport

            local_lane = int(getattr(domain, "local_replica_rank", 0))
            c_info = json.loads((ring_consensus_dir / f"lane_{local_lane}.json").read_text(encoding="utf-8"))
            dp_rank = int(lane.get("data_parallel_rank", 0))
            ring_tx = DecoupledRingAllReduceTransport(
                member_id=f"dp{dp_rank}",
                consensus_host=str(c_info["host"]),
                consensus_port=int(c_info["port"]),
                data_bind_host=bind_host,
                data_public_host=public_host,
                role="core",
                authkey=str(planner_cfg.gradient_server_authkey),
                chunk_bytes=int(planner_cfg.decoupled_ring_chunk_bytes),
                max_inflight_chunks=int(planner_cfg.decoupled_ring_max_inflight_chunks),
                heartbeat_interval_s=float(planner_cfg.decoupled_ring_heartbeat_interval_s),
                step_timeout_s=float(planner_cfg.decoupled_ring_step_timeout_s),
                use_ibverbs=planner_cfg.decoupled_ring_use_ibverbs,
                ib_device=str(planner_cfg.native_rdma_device),
                ib_port=int(planner_cfg.native_rdma_ib_port),
                gid_index=int(planner_cfg.native_rdma_gid_index),
            )
            ring_tx.start()
            domain.transport = ring_tx
            self._ring_transport = ring_tx
            if (
                self.is_main_process
                and self.runtime_elastic_executor is not None
                and self.runtime_elastic_executor.elastic_pool is not None
            ):
                self.runtime_elastic_executor.elastic_pool.gradient_domain.transport = ring_tx
        session = json.loads(session_path.read_text(encoding="utf-8"))
        run_id = session.get("run_id")
        if not isinstance(run_id, str) or not run_id:
            raise RuntimeError(f"invalid EHP membership session: {session_path}")
        self._elastic_membership_run_id = run_id
        self._elastic_membership_epochs.clear()

        def publish_update(update: GradientUpdate) -> None:
            server.publish_update(update)
            if native_receive and (self._phase_tracer is not None or self._trace_train_phases):
                _, total, counts = self.train_engine._elastic_batch_partition
                self._trace_train_phase(update.step, "hybrid_gradients_merged",
                                        replica_id=update.replica_id, sample_count=counts[update.replica_id],
                                        global_sample_count=total, state_version=update.state_version,
                                        membership_epoch=update.membership_epoch, **lane)

        callback_setter = getattr(self.train_engine, "set_elastic_gradient_update_callback", None)
        if callable(callback_setter):
            callback_setter(publish_update)

    def _start_runtime_reconfiguration_follower(self) -> None:
        planner_cfg = self.config.global_resource_planner
        if not planner_cfg.enabled:
            return
        if not planner_cfg.runtime_coordinate_reconfiguration_ranks:
            return
        if self.train_engine is not None and not self._is_rollout_source():
            return
        if self._runtime_follow_thread is not None:
            return

        def follow_loop() -> None:
            while not self._runtime_follow_stop.is_set():
                try:
                    # Boundary decisions are the sole authority for entering a
                    # drain handshake. This poller only catches up completed
                    # non-draining transactions between PRE boundaries.
                    with self._runtime_follow_lock:
                        self._follow_applied_runtime_reconfiguration_if_available(
                            self._runtime_reconfiguration_coord_dir(),
                        )
                except Exception as exc:
                    print(f"[RuntimeElasticExecutor] follower error: {exc}")
                self._runtime_follow_stop.wait(0.5)

        self._runtime_follow_thread = threading.Thread(
            target=follow_loop,
            name=f"runtime-reconfiguration-follower-rank{self.rank}",
            daemon=True,
        )
        self._runtime_follow_thread.start()

    def _runtime_reconfiguration_coord_dir(self) -> Path:
        configured = self.config.global_resource_planner.runtime_reconfiguration_coord_dir
        if configured:
            return Path(configured)
        return Path(self.config.log_dir) / "runtime_reconfiguration"

    def _runtime_reconfiguration_pending_path(self) -> Path:
        return self._runtime_reconfiguration_coord_dir() / "planning_pending.json"

    def _write_runtime_reconfiguration_pending(self, step: int) -> None:
        planner_cfg = self.config.global_resource_planner
        if not planner_cfg.enabled:
            return
        coord_dir = self._runtime_reconfiguration_coord_dir()
        coord_dir.mkdir(parents=True, exist_ok=True)
        wait_s = float(planner_cfg.runtime_peer_request_wait_s)
        self._write_json_atomic(
            self._runtime_reconfiguration_pending_path(),
            {
                "step": int(step),
                "rank": int(self.rank),
                "job_id": os.environ.get("SLURM_JOB_ID", os.environ.get("JOB_ID", "")),
                "created_at": time.time(),
                "expires_at": time.time() + max(wait_s, 1.0) + 300.0,
            },
        )

    def _clear_runtime_reconfiguration_pending(self) -> None:
        try:
            self._runtime_reconfiguration_pending_path().unlink(missing_ok=True)
        except OSError:
            pass

    def _runtime_state_is_current(self, state: dict[str, Any]) -> bool:
        protocol = self._runtime_boundary_protocol
        return protocol is None or state.get("run_id") == protocol.run_id

    def _runtime_reconfiguration_boundary(self, step: int, point: str) -> None:
        protocol = self._runtime_boundary_protocol
        if protocol is None:
            return
        if self.is_main_process:
            protocol.publish(step, point)
            return
        decision = protocol.wait(step, point)
        if decision["decision"] == "no_reconfig":
            # Preserve completed-state catch-up, without waiting for a new request.
            if point == "pre":
                with self._runtime_follow_lock:
                    self._follow_applied_runtime_reconfiguration_if_available(
                        self._runtime_reconfiguration_coord_dir(),
                    )
            return
        self._runtime_announced_coord_id = decision["coord_id"]
        if not decision["drain_required"]:
            return
        self._follow_runtime_reconfiguration_if_requested(
            expected_coord_id=decision["coord_id"],
        )

    def _active_boundary_point(self) -> tuple[int | None, str]:
        pre_step = getattr(self, "_runtime_pre_boundary", None)
        if pre_step is not None:
            return int(pre_step), "pre"
        post_step = getattr(self, "_runtime_post_boundary", None)
        if post_step is not None:
            return int(post_step), "post"
        return None, ""

    def _publish_runtime_boundary_transaction(self, coord_id: str, drain_required: bool) -> None:
        protocol = self._runtime_boundary_protocol
        b_step, b_point = self._active_boundary_point()
        if protocol is None or b_step is None:
            return
        if drain_required:
            request = read_record(self._runtime_reconfiguration_coord_dir() / "request.json")
            if request.get("coord_id") != coord_id or not self._runtime_state_is_current(request):
                raise RuntimeError("cannot publish boundary before its drain request is visible")
        protocol.publish(b_step, b_point, coord_id=coord_id,
                         drain_required=drain_required)
        self._runtime_boundary_published = True

    def _publish_runtime_boundary_noop(self) -> None:
        protocol = self._runtime_boundary_protocol
        b_step, b_point = self._active_boundary_point()
        if protocol is None or b_step is None:
            return
        protocol.publish(b_step, b_point)
        self._runtime_boundary_published = True

    def _run_tier2_slack_rebuild_at_pre_boundary(self, step: int) -> dict[str, Any]:
        """Promote and execute a deferred Tier-2 Core Pool rebuild if step ``step`` opens in a Pipeline Slack Window."""
        self._runtime_pre_boundary = step
        self._runtime_boundary_published = False
        pre_stats: dict[str, Any] = {}
        try:
            executor = self.runtime_elastic_executor
            if executor is not None and executor.tier2_slack_controller.has_pending:
                promoted_decision, pending_rec, slack_obs = (
                    executor.poll_deferred_tier2_for_slack_window(step=step)
                )
                if promoted_decision is not None:
                    if slack_obs is not None:
                        print(
                            "[Tier2SlackWindow] "
                            f"step={step} promoting deferred Tier-2 rebuild "
                            f"(queued_step={pending_rec.queued_step if pending_rec else step}, "
                            f"ready={slack_obs.ready_samples}/{slack_obs.required_samples}, "
                            f"est_slack={slack_obs.estimated_slack_s:.2f}s, "
                            f"reason={slack_obs.trigger_reason})",
                            flush=True,
                        )
                    self._apply_global_resource_planner_decision(
                        step,
                        promoted_decision,
                        pre_stats,
                        from_pre_slack_promotion=True,
                    )
                    if (
                        self.global_resource_planner is not None
                        and getattr(promoted_decision, "candidate_plan", None) is not None
                    ):
                        self.global_resource_planner._active_plan = promoted_decision.candidate_plan
            return pre_stats
        finally:
            try:
                if not self._runtime_boundary_published:
                    self._runtime_reconfiguration_boundary(step, "pre")
            finally:
                self._runtime_pre_boundary = None

    def _on_core_parallelism_rebuilt(self, target: dict[str, Any]) -> None:
        """Synchronize trainer config and elastic endpoints on every Core rank after ``rebuild_core_parallelism``."""
        tp = int(target.get("tp", self.config.train_tp_size))
        pp = int(target.get("pp", self.config.train_pp_size))
        cp = int(target.get("cp", self.config.train_cp_size))
        ep = int(target.get("ep", self.config.train_ep_size))
        dp_fn = getattr(self.train_engine, "get_data_parallel_world_size", None)
        dp = int(target.get("dp", dp_fn() if callable(dp_fn) else self.config.train_dp_size))
        b_micro = int(target.get("b_micro", self.config.micro_batch_size))

        self.config.train_tp_size = tp
        self.config.tp_size = tp
        self.config.train_pp_size = pp
        self.config.train_cp_size = cp
        self.config.train_ep_size = ep
        self.config.train_dp_size = dp
        self.config.micro_batch_size = b_micro

        if getattr(self, "_ring_transport", None) is not None:
            try:
                self._ring_transport.close()
            except Exception:
                pass
            self._ring_transport = None
        for svc in getattr(self, "_ring_consensus_services", ()):
            try:
                svc.close()
            except Exception:
                pass
        if hasattr(self, "_ring_consensus_services"):
            self._ring_consensus_services.clear()
        if getattr(self, "_elastic_gradient_server", None) is not None:
            try:
                self._elastic_gradient_server.close()
            except Exception:
                pass
            self._elastic_gradient_server = None
            if self.runtime_elastic_executor is not None:
                self.runtime_elastic_executor.gradient_server = None

        planner_cfg = self.config.global_resource_planner
        if planner_cfg.enabled and (
            planner_cfg.elastic_hybrid_planning_enabled
            or planner_cfg.hybrid_worker_launch_enabled
        ):
            if self.is_main_process:
                task_dir = Path(planner_cfg.hybrid_worker_task_dir)
                endpoint_dir = Path(planner_cfg.hybrid_worker_endpoint_dir or task_dir) / "core_endpoints"
                ring_dir = task_dir / "ring_consensus"
                for stale in list(endpoint_dir.glob("rank_*.json")) + list(ring_dir.glob("lane_*.json")):
                    stale.unlink(missing_ok=True)
            if dist.is_available() and dist.is_initialized():
                dist.barrier()
            self._init_nonblocking_elastic_core()
            if self.runtime_elastic_executor is not None and self._elastic_membership_run_id:
                self.runtime_elastic_executor.membership_run_id = self._elastic_membership_run_id

    def _run_waterlevel_boundary(self, step, batch, stats):
        from RL_Framework.infra.elastic.in_step_training import finish_waterlevel_boundary
        from RL_Framework.infra.elastic.rollout_lending import devices, survivor_capacity
        last = step + 1 == self.config.total_steps
        if (not last and getattr(self, "_waterlevel_layout", None) is None
                and getattr(self, "global_resource_planner", None) is not None):
            self._run_global_resource_planner(step, batch, stats)
        layout = None if last else getattr(self, "_waterlevel_layout", None)
        reclaim = set()
        if layout is not None:
            executor = self.runtime_elastic_executor
            layout.step = step
            prepared = executor.prepare_transaction(layout)
            if not (prepared.should_execute and prepared.resource_reconfiguration):
                stats["global_resource_planner_runtime"] = prepared.result.to_dict()
                self._waterlevel_layout = None
                self._waterlevel_reclaim_devices = set()
                finish_waterlevel_boundary(self, step, stats)
                return
            held = (executor._lent_rollout or {}).get("engines", [])
            preview = deepcopy(self.config)
            self.global_resource_planner.apply_plan_to_config(layout.candidate_plan, preview)
            planned = {i.instance_id: i for i in preview.heterogeneous_rollout.instances}
            for meta in held:
                service = planned.get(meta.instance_id)
                if service is None or not executor._same_rollout_process(meta, service):
                    reclaim.update(devices([meta]))
            strategy = prepared.strategy
            if (held and strategy == "prewarm" and not prepared.cluster_swap_enabled
                    and preview.global_resource_planner.runtime_prewarm_no_spare_fallback_strategy == "restart_all"
                    and executor._prewarm_capacity_issue(list(planned.values()), preview.heterogeneous_rollout)):
                strategy = "restart_all"
            if held and strategy == "restart_all" and not prepared.cluster_swap_enabled:
                reclaim = devices(held)
            held_ids = {meta.instance_id for meta in held}
            if held and not reclaim and not survivor_capacity(preview.global_resource_planner, planned.keys() - held_ids):
                reclaim = devices(held)
            self._waterlevel_reclaim_devices = reclaim
            unfinished = stats["experiment_loan"]["next_batch_unfinished_trajectories"]
            if not reclaim and (not held or unfinished <= self.config.global_resource_planner.tp4_retain_threshold):
                self._execute_global_resource_plan(step, layout, stats, prepared=prepared)
                self._waterlevel_layout = None
                self._waterlevel_reclaim_devices = set()
                if stats.get("global_resource_planner_runtime", {}).get("applied"):
                    stats["experiment_loan"]["post_action"] = "retain" if held else "none"
                    return
        finish_waterlevel_boundary(self, step, stats, reclaim_devices=reclaim)

    def _run_global_resource_planner_at_boundary(self, step: int, batch: list, stats: dict) -> None:
        self._runtime_post_boundary = step
        self._runtime_boundary_published = False
        try:
            if gradient_only_workers(self.config):
                self._run_waterlevel_boundary(step, batch, stats)
                return
            if step + 1 >= self.config.total_steps:
                return
            self._run_global_resource_planner(step, batch, stats)
            executor = self.runtime_elastic_executor
            if (not self._runtime_boundary_published
                    and not getattr(self, "_runtime_decision_applied", False)
                    and executor is not None and executor.has_pending_boundary_work()):
                from RL_Framework.infra.cost_model.global_resource_planner import PlannerDecision
                planner = self.global_resource_planner
                plan = (None if getattr(planner, "elastic_hybrid_planning_enabled", False)
                        else planner._build_current_plan(self.config, planner._history))
                decision = PlannerDecision(
                    step=step, should_reconfigure=True, reason="hybrid_boundary_maintenance",
                    current_plan=plan, candidate_plan=plan,
                    resource_should_reconfigure=False,
                )
                self._apply_global_resource_planner_decision(step, decision, stats)
        finally:
            try:
                if not self._runtime_boundary_published:
                    self._runtime_reconfiguration_boundary(step, "post")
            finally:
                self._runtime_post_boundary = None
                self._runtime_decision_applied = False

    def _follow_runtime_reconfiguration_if_requested(self, *, expected_coord_id: str = "") -> None:
        # The main boundary and background follower can observe the same request.
        with self._runtime_follow_lock:
            self._consume_runtime_reconfiguration_request(expected_coord_id=expected_coord_id)

    def _consume_runtime_reconfiguration_request(self, *, expected_coord_id: str = "") -> None:
        planner_cfg = self.config.global_resource_planner
        if not planner_cfg.enabled:
            return
        if not planner_cfg.runtime_coordinate_reconfiguration_ranks:
            return
        if expected_coord_id and expected_coord_id in self._runtime_handled_request_ids:
            return
        coord_dir = self._runtime_reconfiguration_coord_dir()
        request_path = coord_dir / "request.json"
        if expected_coord_id:
            request = read_record(request_path)
            if (request.get("coord_id") != expected_coord_id
                    or not self._runtime_state_is_current(request)):
                raise RuntimeError(f"missing or mismatched drain request: {expected_coord_id}")
        if not request_path.exists():
            self._follow_applied_runtime_reconfiguration_if_available(coord_dir)
            return
        try:
            request = json.loads(request_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        current_job_id = os.environ.get("SLURM_JOB_ID", os.environ.get("JOB_ID", ""))
        request_job_id = str(request.get("job_id", ""))
        if not self._runtime_state_is_current(request):
            self._follow_applied_runtime_reconfiguration_if_available(coord_dir)
            return
        if current_job_id and request_job_id != current_job_id:
            return
        coord_id = str(request.get("coord_id", ""))
        if not coord_id or coord_id in self._runtime_handled_request_ids:
            self._follow_applied_runtime_reconfiguration_if_available(coord_dir)
            return

        resource_reconfiguration = bool(request.get("resource_reconfiguration", True))
        drain_topology = resource_reconfiguration and bool(
            planner_cfg.runtime_drain_before_reconfigure
        )
        if resource_reconfiguration and not drain_topology and not expected_coord_id:
            self._follow_applied_runtime_reconfiguration_if_available(coord_dir)
            return

        # An announced full topology change may need all Core ranks at the
        # publication collective while allowing rollout clients to keep work.
        drain_rollout = bool(request.get("rollout_drain_required", drain_topology))
        paused = False
        state = None
        try:
            if drain_rollout and self.dispatcher is not None and hasattr(self.dispatcher, "pause"):
                paused = not getattr(self.dispatcher, "is_paused", lambda: False)()
                if paused:
                    self.dispatcher.pause()
                if hasattr(self.dispatcher, "wait_until_idle"):
                    self.dispatcher.wait_until_idle(
                        timeout=float(planner_cfg.runtime_drain_timeout_s)
                    )
            if (
                drain_rollout and self.rollout_engine is not None
                and hasattr(self.rollout_engine, "wait_until_idle")
            ):
                self.rollout_engine.wait_until_idle(
                    timeout=float(planner_cfg.runtime_drain_timeout_s)
                )

            ready_dir = coord_dir / "ready"
            ready_dir.mkdir(parents=True, exist_ok=True)
            ready_path = ready_dir / f"rank_{self.rank}.json"
            tmp_ready = ready_path.with_suffix(ready_path.suffix + ".tmp")
            tmp_ready.write_text(
                json.dumps(
                    {
                        "coord_id": coord_id,
                        "run_id": request.get("run_id", ""),
                        "rank": int(self.rank),
                        "job_id": current_job_id,
                        "updated_at": time.time(),
                    },
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
            tmp_ready.replace(ready_path)

            timeout = float(planner_cfg.runtime_drain_timeout_s)
            deadline = time.monotonic() + timeout if timeout > 0 else None
            applied_path = coord_dir / "applied.json"
            aborted_path = coord_dir / "aborted.json"
            state: dict[str, Any] | None = None
            while deadline is None or time.monotonic() < deadline:
                from RL_Framework.infra.elastic.core_reconfiguration import follow_core_command
                follow_core_command(self, coord_dir, coord_id)
                if aborted_path.exists():
                    aborted = json.loads(aborted_path.read_text(encoding="utf-8"))
                    aborted_job_id = str(aborted.get("job_id", ""))
                    if (aborted.get("coord_id") == coord_id
                            and self._runtime_state_is_current(aborted)
                            and (not current_job_id or aborted_job_id == current_job_id)):
                        raise RuntimeError(
                            "runtime reconfiguration aborted on rank0: "
                            f"{aborted.get('error', '')}"
                        )
                if applied_path.exists():
                    candidate = json.loads(applied_path.read_text(encoding="utf-8"))
                    state_job_id = str(candidate.get("job_id", ""))
                    if (
                        str(candidate.get("coord_id", "")) == coord_id
                        and self._runtime_state_is_current(candidate)
                        and (not current_job_id or state_job_id == current_job_id)
                    ):
                        state = candidate
                        break
                time.sleep(0.5)
            if state is None:
                raise TimeoutError(
                    f"timed out waiting for runtime reconfiguration {coord_id} to apply"
                )
            self._apply_runtime_reconfiguration_state(state)
            self._runtime_reconfiguration_coord_id = coord_id
            self._runtime_handled_request_ids.add(coord_id)
        finally:
            loan_paused = getattr(self, "_paused_for_rollout_loan", False)
            if state is not None and (paused or loan_paused):
                ids = {item.instance_id for item in self.config.heterogeneous_rollout.instances}
                self._paused_for_rollout_loan = bool(ids) and ids.issubset(
                    getattr(self, "_rollout_unavailable_ids", set()),
                )
                if not self._paused_for_rollout_loan:
                    self._resume_rollout_pipeline()

    def _follow_applied_runtime_reconfiguration_if_available(self, coord_dir: Path) -> None:
        """Apply a completed non-draining runtime reconfiguration on peer ranks."""
        applied_path = coord_dir / "applied.json"
        state: dict[str, Any] | None = None
        if applied_path.exists():
            try:
                state = json.loads(applied_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return
        else:
            state = self._runtime_reconfiguration_state_from_manifest()
            if state is None:
                return
        current_job_id = os.environ.get("SLURM_JOB_ID", os.environ.get("JOB_ID", ""))
        state_job_id = str(state.get("job_id", ""))
        if not self._runtime_state_is_current(state):
            return
        if current_job_id and state_job_id != current_job_id:
            return
        coord_id = str(state.get("coord_id", ""))
        if not coord_id:
            return
        desired_endpoints = self._runtime_reconfiguration_endpoint_keys(state)
        current_endpoints = self._rollout_engine_endpoint_keys()
        if (
            coord_id == self._runtime_reconfiguration_coord_id
            and desired_endpoints == current_endpoints
        ):
            return

        self._apply_runtime_reconfiguration_state(state)
        self._runtime_reconfiguration_coord_id = coord_id

    def _runtime_reconfiguration_endpoint_keys(
        self,
        state: dict[str, Any],
    ) -> set[str]:
        endpoints: set[str] = set()
        for idx, inst in enumerate(state.get("instances") or []):
            host = str(inst.get("host") or "")
            port = int(
                inst.get("port")
                or (self.config.heterogeneous_rollout.vllm_base_port + idx)
            )
            endpoints.add(f"{host}:{port}")
        return endpoints

    def _rollout_engine_endpoint_keys(self) -> set[str]:
        engine = self.rollout_engine
        if engine is None:
            return set()
        endpoints = set()
        for url in getattr(engine, "instance_urls", []):
            endpoint = str(url).removeprefix("http://").removeprefix("https://")
            endpoints.add(endpoint.rstrip("/"))
        return endpoints


    def _runtime_reconfiguration_state_from_manifest(self) -> dict[str, Any] | None:
        manifest_path = Path(self.config.log_dir) / "global_resource_rollout_manifest.json"
        if not manifest_path.exists():
            return None
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if (str(manifest.get("phase", "")) != "applied"
                or not self._runtime_state_is_current(manifest)):
            return None
        instances = manifest.get("instances") or []
        if not instances:
            return None
        updated_at = float(manifest.get("updated_at", time.time()) or time.time())
        return {
            "coord_id": manifest.get("coord_id") or f"manifest_{updated_at:.6f}",
            "run_id": manifest.get("run_id", ""),
            "phase": "applied",
            "job_id": os.environ.get("SLURM_JOB_ID", os.environ.get("JOB_ID", "")),
            "updated_at": updated_at,
            "instances": instances,
            "training": manifest.get("training") or {},
        }

    def _rebind_rollout_engine_from_manifest_if_available(self, *, reason: str) -> None:
        state = self._runtime_reconfiguration_state_from_manifest()
        if state is None:
            return
        self._apply_runtime_reconfiguration_state(state)
        self._runtime_reconfiguration_coord_id = str(state.get("coord_id", ""))
        if self.is_main_process:
            instances = state.get("instances") or []
            endpoints = [
                f"{inst.get('host')}:{inst.get('port')}"
                for inst in instances
            ]
            print(
                "[RuntimeElasticExecutor] rebound rollout engine from manifest "
                f"reason={reason} endpoints={endpoints}"
            )

    def _rebind_rollout_engine_from_config(self, *, reason: str) -> None:
        if (
            self.rollout_engine is None
            or not hasattr(self.rollout_engine, "reconfigure_from_plan")
        ):
            return
        if self._use_heterogeneous:
            old_engine = self.rollout_engine
            try:
                for engine in getattr(old_engine, "engines", []):
                    if hasattr(engine, "close_sync"):
                        engine.close_sync()
            except Exception as exc:
                print(
                    "[RuntimeElasticExecutor] warning: failed to close old "
                    f"rollout clients during rebind: {exc}"
                )
            # Stop the old engine's /metrics poller thread so rebinding
            # every sync step does not leak one poller per step.
            stop_poller = getattr(old_engine, "_stop_metrics_poller", None)
            if callable(stop_poller):
                stop_poller()
            # Same for the old cross-rank shared load state: two writers
            # with the same writer_id would overwrite each other's files.
            close_shared = getattr(old_engine, "_close_shared_state", None)
            if callable(close_shared):
                close_shared()
            # Preserve learned scheduler state (output-length EMA, history
            # tables) across physical topology changes. An unconditional reset would zero the
            # EMA back to its prior each time.
            old_scheduler = getattr(old_engine, "scheduler", None)
            self.rollout_engine = HeterogeneousRolloutEngine.from_config(
                self.config,
                carry_scheduler_state_from=old_scheduler,
            )
        else:
            self.rollout_engine.reconfigure_from_plan(None, self.config)
        if hasattr(self.rollout_engine, "wait_for_ready"):
            held = self._rollout_unavailable_ids - self._restored_rollouts_pending_publication
            self.rollout_engine.wait_for_ready(
                timeout=float(self.config.global_resource_planner.vllm_ready_timeout_s),
                **({"exclude_ids": held} if held else {}),
            )
        executor = self.runtime_elastic_executor
        if executor is not None:
            executor.rollout_engine = self.rollout_engine
        if self.is_main_process:
            instances = self.config.heterogeneous_rollout.instances
            default_host = self.config.heterogeneous_rollout.vllm_host or "127.0.0.1"
            if default_host == "0.0.0.0":
                default_host = "127.0.0.1"
            endpoints = [
                f"{inst.host or default_host}:{inst.port}"
                for inst in instances
            ]
            print(
                "[RuntimeElasticExecutor] rebound rollout engine from config "
                f"reason={reason} endpoints={endpoints}"
            )

    def _apply_runtime_reconfiguration_state(self, state: dict[str, Any], *, rebind: bool = True) -> None:
        self._apply_training_reconfiguration_state(state.get("training") or {})
        from RL_Framework.infra.elastic.rollout_lifecycle import apply_availability
        self._restored_rollouts_pending_publication = set(state.get("restored_rollout_ids", ()))
        unavailable = state.get("unavailable_rollout_ids", ())
        apply_availability(self, unavailable)
        instances = state.get("instances") or []
        if not instances:
            return
        hetero = self.config.heterogeneous_rollout
        desired = [
            HeterogeneousInstanceConfig(
                instance_id=str(inst.get("instance_id", f"runtime_{idx}")),
                tp=int(inst.get("tp", 1)), gpus=[int(gpu) for gpu in inst.get("gpus", [])],
                host=str(inst.get("host") or hetero.vllm_host),
                port=int(inst.get("port") or (hetero.vllm_base_port + idx)),
                description="runtime_reconfiguration_peer_apply",
            ) for idx, inst in enumerate(instances)
        ]
        previous = hetero.instances
        same_layout = len(previous) == len(desired) and all(
            (old.instance_id, old.tp, old.gpus, old.host, old.port)
            == (new.instance_id, new.tp, new.gpus, new.host, new.port)
            for old, new in zip(previous, desired)
        )
        hetero.instances = desired
        if rebind and not unavailable and (
            not same_layout
            or self._runtime_reconfiguration_endpoint_keys(state) != self._rollout_engine_endpoint_keys()
        ):
            self._rebind_rollout_engine_from_config(reason="runtime_topology_change")

    def _apply_training_reconfiguration_state(self, state: dict[str, Any]) -> None:
        if not state or not bool(state.get("enabled", False)):
            return
        if bool(state.get("plan_only", True)):
            return
        if self.train_engine is None:
            return

        core_ids = [str(item) for item in state.get("core_replica_ids") or []]
        if not core_ids:
            dp = max(1, int(self.config.train_dp_size or 1))
            core_ids = [f"dp{i}" for i in range(dp)]

        decoupled = bool(self.config.global_resource_planner.decouple_communication_domains)
        configure = getattr(self.train_engine, "configure_elastic_training", None)
        if callable(configure):
            try:
                domain = configure(
                    core_ids,
                    decouple_communication_domains=decoupled,
                )
            except TypeError:
                domain = configure(core_ids)
        else:
            from RL_Framework.infra.elastic.hybrid_pool import InterReplicaGradientDomain

            domain = InterReplicaGradientDomain(
                core_replica_ids=core_ids,
                decouple_communication_domains=decoupled,
                require_isolated_process_group=bool(
                    self.config.global_resource_planner.elastic_hybrid_require_isolated_ccl
                ),
            )
            setter = getattr(self.train_engine, "set_elastic_gradient_domain", None)
            if callable(setter):
                setter(domain)
        if getattr(self, "_ring_transport", None) is not None and domain is not None:
            domain.transport = self._ring_transport

        hybrid_targets = {
            str(worker_id): str(target_core)
            for worker_id, target_core in (state.get("hybrid_targets") or {}).items()
        }
        explicit_active_ids = state.get("active_hybrid_ids")
        if explicit_active_ids is None:
            active_hybrid_ids = (
                set(hybrid_targets)
                if bool(state.get("activate_hybrids", False))
                else set()
            )
        else:
            active_hybrid_ids = {
                str(worker_id) for worker_id in explicit_active_ids
            }
        for active_worker_id in list(domain.active_hybrid_ids()):
            if active_worker_id not in hybrid_targets:
                domain.detach(active_worker_id)
        for worker_id, target_core in hybrid_targets.items():
            domain.request_join(worker_id, target_core)
            if worker_id in active_hybrid_ids:
                domain.mark_active(worker_id)

    def _prepare_elastic_training_step(self, step: int) -> list[str]:
        """Refresh membership before freezing this step's gradient sources."""
        self._refresh_nonblocking_elastic_membership()
        active_hybrid_ids: list[str] = []
        domain = getattr(self.train_engine, "elastic_gradient_domain", None)
        if domain is not None:
            active_hybrid_ids = list(domain.active_hybrid_ids_for_core(
                f"dp{self.train_engine.get_data_parallel_rank()}",
            ))
        set_step = getattr(self.train_engine, "set_elastic_training_step", None)
        if callable(set_step):
            set_step(step, active_hybrid_ids)
        return active_hybrid_ids

    def _initialize_rollout_source_layout(self) -> None:
        """Register stable data producers for the initialized Core DP replicas.

        Preserve their samplers and admitted groups across rollout client
        rebindings and elastic Hybrid membership changes.
        """
        source = None
        if self.train_engine.is_batch_source():
            source = (int(self.train_engine.get_data_parallel_rank()), int(self.rank))
        if dist.is_available() and dist.is_initialized():
            records = [None] * dist.get_world_size()
            dist.all_gather_object(records, source)
        else:
            records = [source]
        sources = sorted(item for item in records if item is not None)
        expected = int(self.train_engine.get_data_parallel_world_size())
        if [item[0] for item in sources] != list(range(expected)):
            raise RuntimeError("initial topology requires one logical source per DP replica")
        self._rollout_source_ranks = tuple(item[1] for item in sources)
        self._rollout_source_world_size = len(sources)
        self._rollout_source_rank = (
            self._rollout_source_ranks.index(self.rank)
            if self.rank in self._rollout_source_ranks else None
        )

    def _is_rollout_source(self) -> bool:
        if self._rollout_source_rank is not None:
            return True
        if self._rollout_source_world_size is not None:
            return False
        return self.train_engine.is_batch_source()

    def _source_batch_sample_count(self) -> int:
        source_size = int(
            self._rollout_source_world_size
            if self._rollout_source_world_size is not None
            else self.train_engine.get_data_parallel_world_size()
        )
        source_rank = (
            self._rollout_source_rank
            if self._rollout_source_rank is not None
            else (
                None
                if self._rollout_source_world_size is not None
                else self.train_engine.get_data_parallel_rank()
            )
        )
        if source_rank is None:
            return 0
        counts = complete_group_sample_counts(
            int(self.config.batch_size), int(self.config.n_samples), source_size,
        )
        return counts[int(source_rank)]

    def _collect_fixed_global_batch(self, data_gen, source_count, active_hybrid_ids):
        """Gather distinct DP sources before assigning the fixed batch to compute.

        TP/PP followers participate in the same collective but cannot overwrite
        another DP source's complete groups.
        """
        record = None
        if self._is_rollout_source():
            try:
                trajectories = self._collect_complete_grpo_batch(data_gen, source_count)
                error = "" if len(trajectories) == source_count else (
                    f"incomplete fixed batch: expected {source_count}, got {len(trajectories)}"
                )
            except Exception as exc:
                trajectories, error = [], f"{type(exc).__name__}: {exc}"
            source_rank = (
                self._rollout_source_rank
                if self._rollout_source_rank is not None
                else self.train_engine.get_data_parallel_rank()
            )
            record = {
                "source_rank": int(source_rank),
                "trajectories": trajectories, "error": error,
            }
        # Rollout may run longer than the NCCL process-group timeout. Wait
        # through the existing out-of-band readiness protocol before entering
        # the data collective, including on a source that collected an error.
        self._wait_for_all_ranks_after_rollout(
            int(self.global_step),
            record["trajectories"] if record is not None else [],
        )
        if dist.is_available() and dist.is_initialized():
            records = [None] * dist.get_world_size()
            dist.all_gather_object(records, {
                "source": record,
                "core_id": int(self.train_engine.get_data_parallel_rank()),
                "hybrids": sorted(active_hybrid_ids),
            })
        else:
            records = [{"source": record, "core_id": int(self.train_engine.get_data_parallel_rank()),
                        "hybrids": sorted(active_hybrid_ids)}]
        sources, hybrid_targets = {}, {}
        for item in records:
            for worker_id in item["hybrids"]:
                if worker_id in hybrid_targets and hybrid_targets[worker_id] != item["core_id"]:
                    raise RuntimeError(f"hybrid assigned to multiple core replicas: {worker_id}")
                hybrid_targets[worker_id] = item["core_id"]
            source = item["source"]
            if source is None:
                continue
            if source["error"]:
                raise RuntimeError(f"source {source['source_rank']} batch collection failed: {source['error']}")
            if source["source_rank"] in sources:
                raise RuntimeError(f"multiple logical batch sources for {source['source_rank']}")
            sources[source["source_rank"]] = source
        source_size = int(
            self._rollout_source_world_size
            if self._rollout_source_world_size is not None
            else self.train_engine.get_data_parallel_world_size()
        )
        if set(sources) != set(range(source_size)):
            raise RuntimeError("missing logical batch source")
        dp_size = int(self.train_engine.get_data_parallel_world_size())
        global_batch = []
        for source_rank in range(source_size):
            global_batch.extend(sources[source_rank]["trajectories"])
        hybrids = sorted(hybrid_targets)
        if len(global_batch) != int(self.config.batch_size):
            raise RuntimeError("collected batch does not match fixed global batch size")
        participants = [f"dp{i}" for i in range(dp_size)] + sorted(hybrids)
        partition_complete_grpo_groups(global_batch, int(self.config.n_samples), participants)
        return global_batch, participants

    def _assign_fixed_global_batch(self, step, global_batch, participants):
        assignments = partition_complete_grpo_groups(
            global_batch, int(self.config.n_samples), participants,
        )
        core_id = f"dp{self.train_engine.get_data_parallel_rank()}"
        core_batch = assignments[core_id]
        core_ids = {f"dp{i}" for i in range(self.train_engine.get_data_parallel_world_size())}
        hybrid_counts = {
            worker_id: len(assignments[worker_id])
            for worker_id in participants if worker_id not in core_ids
        }
        setter = getattr(self.train_engine, "set_elastic_batch_partition", None)
        if callable(setter):
            setter(len(core_batch), len(global_batch), hybrid_counts)
        elif hybrid_counts:
            raise RuntimeError("train engine cannot normalize an elastic fixed batch")
        dispatch_error = ""
        if self.is_main_process and hybrid_counts:
            self._pending_hybrid_training_batches = {
                worker_id: assignments[worker_id] for worker_id in hybrid_counts
            }
            try:
                self._dispatch_hybrid_training_batches(step)
            except Exception as exc:
                dispatch_error = f"{type(exc).__name__}: {exc}"
        if hybrid_counts and dist.is_available() and dist.is_initialized():
            errors = [None] * dist.get_world_size()
            dist.all_gather_object(errors, dispatch_error)
            dispatch_error = next((error for error in errors if error), "")
        if dispatch_error:
            raise RuntimeError(f"fixed-batch hybrid dispatch failed: {dispatch_error}")
        return core_batch

    def _refresh_nonblocking_elastic_membership(self) -> None:
        planner_cfg = self.config.global_resource_planner
        domain = getattr(self.train_engine, "elastic_gradient_domain", None)
        run_id = self._elastic_membership_run_id
        if domain is None or not run_id:
            return
        membership_dir = Path(planner_cfg.hybrid_worker_task_dir) / "membership"
        for path in membership_dir.glob("*.json"):
            try:
                state = json.loads(path.read_text(encoding="utf-8"))
                if state.get("run_id") != run_id:
                    continue
                worker_id = str(state.get("worker_id", ""))
                target = str(state.get("target_core_id", ""))
                epoch = int(state.get("membership_epoch", 0))
                role = str(state.get("role", ""))
                if role not in {"hybrid_training", "hybrid_joining", "hybrid_rollout", "core_rollout"}:
                    continue
                if not worker_id or epoch < self._elastic_membership_epochs.get(worker_id, -1):
                    continue
                if role in {"hybrid_rollout", "core_rollout"}:
                    domain.detach(worker_id, membership_epoch=epoch)
                else:
                    if (epoch > self._elastic_membership_epochs.get(worker_id, -1)
                            or domain.membership_epoch(worker_id) != epoch):
                        domain.request_join(worker_id, target, membership_epoch=epoch)
                    if role == "hybrid_training" and domain.is_joining(worker_id):
                        domain.mark_active(worker_id, membership_epoch=epoch)
                self._elastic_membership_epochs[worker_id] = epoch
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                continue

    def _dispatch_hybrid_training_batches(self, step: int, *, claim_groups: bool = False):
        if not self._pending_hybrid_training_batches or not self.is_main_process:
            return
        planner_cfg = self.config.global_resource_planner
        task_dir = Path(planner_cfg.hybrid_worker_task_dir)
        task_dir.mkdir(parents=True, exist_ok=True)
        lockstep = bool(planner_cfg.hybrid_lockstep_gradient_sync)
        domain = getattr(self.train_engine, "elastic_gradient_domain", None)
        frozen_epochs = domain.membership_state().get("membership_epochs", {}) if domain is not None else {}
        state_version = int(getattr(self.train_engine, "optimizer_revision", self.train_engine.get_version()))
        channels = {}
        for worker_id, trajectories in self._pending_hybrid_training_batches.items():
            membership_path = task_dir / "membership" / f"{worker_id}.json"
            if not membership_path.exists():
                raise RuntimeError(f"active hybrid has no membership record: {worker_id}")
            state = json.loads(membership_path.read_text(encoding="utf-8"))
            if (state.get("run_id") != self._elastic_membership_run_id
                    or str(state.get("role")) != "hybrid_training"):
                raise RuntimeError(f"active hybrid membership changed before dispatch: {worker_id}")
            if worker_id in frozen_epochs and int(state.get("membership_epoch", 0)) != int(frozen_epochs[worker_id]):
                raise RuntimeError(f"active hybrid generation changed before dispatch: {worker_id}")
            executor = self.runtime_elastic_executor
            identity = executor.hybrid_task_identity(worker_id) if executor is not None else {}
            owner = "." + identity["launch_owner"] if claim_groups else ""
            task_path = task_dir / f"{worker_id}.step_{step}{owner}.pt"
            for suffix in ("", ".done", ".failed", ".error", ".cancelled"):
                existing = Path(str(task_path) + suffix)
                if existing.exists():
                    raise RuntimeError(f"hybrid task or terminal already exists: {existing}")
            tmp_path = task_path.with_suffix(task_path.suffix + ".tmp")
            task_data = {
                    "trajectories": trajectories,
                    "grpo_objective": getattr(self.config, "grpo_objective", "legacy"),
                    "step": int(step),
                    "state_version": state_version,
                    "membership_epoch": int(state.get("membership_epoch", 0)),
                    "sample_count": len(trajectories),
                    "global_sample_count": int(self.config.batch_size),
                    "snapshot_path": "" if claim_groups or lockstep else str(self.train_engine.get_elastic_state_snapshot_path(state_version)),
                }
            if executor is not None:
                task_data.update(identity)
                task_data["membership_run_id"] = self._elastic_membership_run_id
            if claim_groups:
                from RL_Framework.infra.elastic.held_group_protocol import HeldGroupChannel

                task_data["claim_groups"] = True
                channels[worker_id] = HeldGroupChannel(task_path, task_data)
            registered = False
            try:
                torch.save(task_data, tmp_path)
                if executor is not None:
                    executor.record_hybrid_task_assignment(worker_id, task_data, task_path)
                    registered = True
                tmp_path.replace(task_path)
            except BaseException:
                if registered:
                    executor.forget_hybrid_task_assignment(worker_id, task_data)
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass  # Keep the original save/publication failure.
                raise
        self._pending_hybrid_training_batches.clear()
        return channels

    def _runtime_length_profile_path(self) -> str:
        planner_cfg = self.config.global_resource_planner
        if not planner_cfg.runtime_length_profile_enabled:
            return ""
        return str(planner_cfg.runtime_length_profile_jsonl or "")

    def _refresh_global_resource_history_from_profile(
        self,
        *,
        step: int,
        stats: dict,
    ) -> int:
        if self.global_resource_planner is None:
            return 0
        profile_path = self._runtime_length_profile_path()
        if not profile_path:
            return 0

        records = load_length_profile_records(
            profile_path,
            max_records=self.global_resource_planner.max_history_size,
        )
        if not records:
            return 0
        loaded = self.global_resource_planner.replace_history(records)
        stats["global_resource_planner_profile"] = {
            "step": int(step),
            "source": "runtime_length_profile_jsonl",
            "path": profile_path,
            "records": loaded,
        }
        return loaded

    def _run_global_resource_planner(self, step: int, batch: list, stats: dict):
        """Run global resource planner."""
        if self.global_resource_planner is None:
            return

        if self._consume_global_resource_planner_result(stats, step=step):
            return

        planner_cfg = self.config.global_resource_planner
        runtime_profile_path = self._runtime_length_profile_path()
        if runtime_profile_path:
            self.global_resource_planner.observe_training_batch(batch)
        if not planner_cfg.runtime_async_planning:
            profile_records = self._refresh_global_resource_history_from_profile(
                step=step,
                stats=stats,
            )
            plan_batch = None if profile_records > 0 else batch
            dispatcher_metrics = (
                self.dispatcher.get_runtime_metrics()
                if self.dispatcher is not None
                and hasattr(self.dispatcher, "get_runtime_metrics")
                else {}
            )
            runtime_metrics = self.global_resource_planner.observe_runtime(
                step=step,
                dispatcher_metrics=dispatcher_metrics,
                step_stats={
                    **self._planner_step_stats(stats),
                    "max_concurrent_rollouts": self.config.max_concurrent_rollouts,
                    "remaining_updates": max(0, int(self.config.total_steps) - step - 1),
                    **(
                        self.runtime_elastic_executor.hybrid_runtime_state()
                        if self.runtime_elastic_executor is not None
                        else {}
                    ),
                },
            )
            self._write_runtime_reconfiguration_pending(step)
            try:
                decision = self.global_resource_planner.plan_if_needed(
                    step=step,
                    config=self.config,
                    batch=plan_batch,
                    runtime_metrics=runtime_metrics,
                )
                self._apply_global_resource_planner_decision(step, decision, stats)
            finally:
                self._clear_runtime_reconfiguration_pending()
            return

        observed = 0
        history_source = "runtime_length_profile_jsonl" if runtime_profile_path else "batch"
        if not runtime_profile_path:
            observed = self.global_resource_planner.observe_batch(batch)
        dispatcher_metrics = (
            self.dispatcher.get_runtime_metrics()
            if self.dispatcher is not None
            and hasattr(self.dispatcher, "get_runtime_metrics")
            else {}
        )
        runtime_metrics = self.global_resource_planner.observe_runtime(
            step=step,
            dispatcher_metrics=dispatcher_metrics,
            step_stats={
                **self._planner_step_stats(stats),
                "max_concurrent_rollouts": self.config.max_concurrent_rollouts,
                "remaining_updates": max(0, int(self.config.total_steps) - step - 1),
                **(
                    self.runtime_elastic_executor.hybrid_runtime_state()
                    if self.runtime_elastic_executor is not None
                    else {}
                ),
            },
        )
        stats["global_resource_planner"] = {
            "step": step,
            "status": "observed",
            "observed_requests": observed,
            "history_source": history_source,
            "runtime_metrics": runtime_metrics.to_dict(),
        }

        if step < self.global_resource_planner.warmup_steps:
            return
        trigger = self.global_resource_planner._planning_trigger(
            step,
            runtime_metrics,
        )
        if trigger in {"interval_skip", "cooldown"}:
            return
        if self._grp_future is not None and not self._grp_future.done():
            print(
                "[GlobalResourcePlanner] "
                f"step={step} async skip reason=planner_busy "
                f"pending_step={self._grp_future_step}"
            )
            return

        if runtime_profile_path:
            observed = self._refresh_global_resource_history_from_profile(
                step=step,
                stats=stats,
            )
            if observed <= 0:
                observed = self.global_resource_planner.observe_batch(batch)
                history_source = "batch_fallback"
            stats["global_resource_planner"]["observed_requests"] = observed
            stats["global_resource_planner"]["history_source"] = history_source

        if self.global_resource_planner.history_size < self.global_resource_planner.min_history_size:
            print(
                "[GlobalResourcePlanner] "
                f"step={step} async skip reason=insufficient_history "
                f"history={self.global_resource_planner.history_size}"
            )
            return

        if self._grp_executor is None:
            self._grp_executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="global-resource-planner",
            )

        self._grp_future_step = step
        self._write_runtime_reconfiguration_pending(step)
        self._grp_future = self._grp_executor.submit(
            self.global_resource_planner.plan_if_needed,
            step=step,
            config=self.config,
            batch=None,
            runtime_metrics=runtime_metrics,
        )
        print(
            "[GlobalResourcePlanner] "
            f"step={step} submitted async evaluation "
            f"trigger={trigger} "
            f"history={self.global_resource_planner.history_size}"
        )

    @staticmethod
    def _planner_step_stats(stats: dict[str, Any]) -> dict[str, Any]:
        """Exclude planner outputs from the next planner runtime observation."""
        excluded = {
            "global_resource_planner",
            "global_resource_planner_profile",
            "global_resource_planner_runtime",
            "global_resource_planner_slack",
        }
        return {key: value for key, value in stats.items() if key not in excluded}

    def _consume_global_resource_planner_result(self, stats: dict, *, step=None):
        if self._grp_future is None or not self._grp_future.done():
            return

        step = self.global_step if step is None else step
        future = self._grp_future
        self._grp_future = None
        self._grp_future_step = None
        try:
            decision = future.result()
        except Exception as exc:
            self._clear_runtime_reconfiguration_pending()
            stats["global_resource_planner"] = {
                "step": step,
                "status": "error",
                "error": str(exc),
            }
            print(f"[GlobalResourcePlanner] step={step} async evaluation failed: {exc}")
            return

        try:
            self._apply_global_resource_planner_decision(step, decision, stats)
            self._runtime_decision_applied = True
            return True
        finally:
            self._clear_runtime_reconfiguration_pending()

    def _apply_global_resource_planner_decision(
        self,
        step: int,
        decision,
        stats: dict,
        *,
        from_pre_slack_promotion: bool = False,
    ):
        if gradient_only_workers(self.config):
            stats["global_resource_planner"] = decision.to_dict()
            if decision.resource_should_reconfigure:
                self._waterlevel_layout = decision
            return
        self._execute_global_resource_plan(
            step,
            decision,
            stats,
            from_pre_slack_promotion=from_pre_slack_promotion,
        )

    def _execute_global_resource_plan(
        self,
        step,
        decision,
        stats,
        *,
        prepared=None,
        from_pre_slack_promotion: bool = False,
    ):
        planner = self.global_resource_planner
        recheck = getattr(planner, "recheck_elastic_signal", None)
        member_only = getattr(decision, "resource_should_reconfigure", None) is False
        elastic_planning = (getattr(planner, "elastic_hybrid_planning_enabled", False)
                            or getattr(decision, "elastic_hybrid_signal", None) is not None)
        if member_only and elastic_planning and callable(recheck) and not gradient_only_workers(self.config):
            metrics = planner.observe_runtime(
                step=step,
                dispatcher_metrics=self.dispatcher.get_runtime_metrics() if self.dispatcher is not None else {},
                step_stats={
                    **self._planner_step_stats(stats),
                    "max_concurrent_rollouts": self.config.max_concurrent_rollouts,
                    "remaining_updates": max(0, int(self.config.total_steps) - step - 1),
                    **(self.runtime_elastic_executor.hybrid_runtime_state()
                       if self.runtime_elastic_executor is not None else {}),
                },
            )
            signal = recheck(step=step, config=self.config, runtime_metrics=metrics, decision=decision)
            decision.step = step
            decision.runtime_metrics = metrics
            decision.elastic_hybrid_signal = signal
            decision.candidate_plan = decision.current_plan
            decision.should_reconfigure = bool(signal is not None and signal.should_adjust)
            decision.reason = signal.reason if signal is not None else "no_elastic_estimate"

        # Tier-2 Pipeline Slack Window gating (§4.4, §7.4): at the POST boundary,
        # defer heavy Core/Resource rebuilds if training already has a fresh batch
        # ready (no slack window), while allowing Tier-1 EHP signals to act immediately.
        if (
            not from_pre_slack_promotion
            and prepared is None
            and not gradient_only_workers(self.config)
            and getattr(self, "_runtime_post_boundary", None) is not None
            and self.runtime_elastic_executor is not None
            and bool(getattr(decision, "should_reconfigure", False))
            and getattr(decision, "candidate_plan", None) is not None
            and getattr(decision, "resource_should_reconfigure", None) is not False
        ):
            should_defer, slack_obs, defer_reason = (
                self.runtime_elastic_executor.evaluate_tier2_slack_deferral(
                    step=step,
                    decision=decision,
                    fallback_rollout_s=float(stats.get("rollout_time", 0.0) or 0.0),
                )
            )
            stats["global_resource_planner_slack"] = {
                "step": int(step),
                "deferred": bool(should_defer),
                "reason": defer_reason,
                "observation": slack_obs.to_dict(),
            }
            if should_defer:
                print(
                    "[Tier2SlackWindow] "
                    f"step={step} deferring Tier-2 Core/Resource rebuild ({defer_reason}); "
                    f"ready={slack_obs.ready_samples}/{slack_obs.required_samples} "
                    f"est_slack={slack_obs.estimated_slack_s:.2f}s < "
                    f"req_slack={slack_obs.required_slack_s:.2f}s",
                    flush=True,
                )
                if planner is not None and getattr(decision, "current_plan", None) is not None:
                    planner._active_plan = decision.current_plan
                signal = getattr(decision, "elastic_hybrid_signal", None)
                if signal is not None and getattr(signal, "should_adjust", False):
                    from dataclasses import replace as _dc_replace
                    decision = _dc_replace(
                        decision,
                        candidate_plan=decision.current_plan,
                        resource_should_reconfigure=False,
                        should_reconfigure=True,
                        reason="tier1_ehp_while_tier2_deferred",
                    )
                else:
                    from RL_Framework.infra.elastic.runtime_executor import RuntimeReconfigurationResult
                    stats["global_resource_planner"] = decision.to_dict()
                    deferred_res = RuntimeReconfigurationResult(
                        applied=False,
                        deferred=True,
                        reason=defer_reason,
                        actions=["tier2_deferred_awaiting_pipeline_slack"],
                    )
                    stats["global_resource_planner_runtime"] = deferred_res.to_dict()
                    self._record_runtime_reconfiguration_event(step, decision, deferred_res)
                    self._publish_runtime_boundary_noop()
                    return

        stats["global_resource_planner"] = decision.to_dict()

        requested_reconfiguration = bool(
            decision.should_reconfigure and decision.candidate_plan is not None
        )
        if not requested_reconfiguration:
            if decision.reason not in {"interval_skip", "warmup"}:
                print(
                    "[GlobalResourcePlanner] "
                    f"step={step} skip reason={decision.reason} "
                    f"history={decision.num_requests}"
                )
        else:
            plan = decision.candidate_plan
            print(
                "[GlobalResourcePlanner] "
                f"step={step} apply "
                f"train={plan.train_config.tp}x"
                f"{getattr(plan.train_config, 'ep', 1)}x"
                f"{plan.train_config.pp}x{plan.train_config.dp} "
                f"rollout_tp={plan.rollout_tp_list} "
                f"T={plan.t_global:.3f}s "
                f"net_gain={plan.expected_gain_s:.3f}s"
            )

        if self.runtime_elastic_executor is not None:
            if prepared is None:
                prepared = self.runtime_elastic_executor.prepare_transaction(decision)
            pre_reset = bool(
                prepared.should_execute
                and prepared.resource_reconfiguration
                and self._should_pre_reset_rollout_pipeline_for_reconfigure()
            )
            paused_for_reset = False
            try:
                try:
                    if prepared.should_execute:
                        if prepared.drain_required:
                            self.runtime_elastic_executor.publish_peer_rank_drain_request(
                                prepared
                            )
                        self._publish_runtime_boundary_transaction(
                            prepared.coord_id,
                            prepared.drain_required,
                        )
                    else:
                        # Close this boundary before release-only EHP maintenance.
                        self._publish_runtime_boundary_noop()
                except Exception as exc:
                    self.runtime_elastic_executor.abort_prepared_transaction(
                        prepared,
                        exc,
                    )
                    raise

                try:
                    if pre_reset:
                        paused_for_reset = True
                        self._pause_rollout_pipeline()
                        if self.dispatcher is not None and hasattr(
                            self.dispatcher,
                            "wait_until_idle",
                        ):
                            self.dispatcher.wait_until_idle(
                                timeout=float(self.config.global_resource_planner.runtime_drain_timeout_s)
                            )
                        print(
                            "[RuntimeElasticExecutor] rollout pipeline drained "
                            "before runtime reconfiguration"
                        )
                    if prepared.drain_required:
                        self.runtime_elastic_executor.wait_for_peer_rank_drain(prepared)
                except Exception as exc:
                    self.runtime_elastic_executor.abort_prepared_transaction(
                        prepared,
                        exc,
                    )
                    raise
                result = self.runtime_elastic_executor.execute_prepared(
                    prepared,
                )
                stats["global_resource_planner_runtime"] = result.to_dict()
                self._record_runtime_reconfiguration_event(step, decision, result)
                if result.applied:
                    # The attached executor's collective topology publish has
                    # already installed the weights and rebuilt these clients.
                    if (prepared.resource_reconfiguration and prepared.rollout_runtime_enabled
                            and getattr(self.runtime_elastic_executor, "trainer", None) is not self
                            and not self._rollout_unavailable_ids):
                        self._rebind_rollout_engine_from_config(
                            reason="after_runtime_reconfiguration"
                        )
                    print(
                        "[RuntimeElasticExecutor] applied actions="
                        f"{','.join(result.actions)} "
                        f"training_actions={','.join(result.training_actions) or 'none'}"
                    )
            finally:
                if paused_for_reset:
                    self._resume_rollout_pipeline()
        elif requested_reconfiguration:
            self.global_resource_planner.apply_plan_to_config(
                decision.candidate_plan,
                self.config,
            )

        if self._resource_config_snapshot is not None:
            self._resource_config_snapshot = HistoryDataCollector.snapshot_resource_config(
                self.config
            )

    def _pause_rollout_pipeline(self) -> None:
        if self.dispatcher is not None and hasattr(self.dispatcher, "pause"):
            self.dispatcher.pause()

    def _resume_rollout_pipeline(self) -> None:
        instances = self.config.heterogeneous_rollout.instances
        if instances and len(self._rollout_unavailable_ids) == len(instances):
            return
        if self.dispatcher is not None and hasattr(self.dispatcher, "resume"):
            self.dispatcher.resume()

    def _should_pre_reset_rollout_pipeline_for_reconfigure(self) -> bool:
        grp_cfg = self.config.global_resource_planner
        strategy = str(grp_cfg.runtime_rollout_reconfigure_strategy).lower()
        cluster_swap = bool(grp_cfg.runtime_cluster_swap_enabled or strategy == "cluster_swap")
        return cluster_swap and not grp_cfg.runtime_drain_before_reconfigure

    def _record_runtime_reconfiguration_event(self, step: int, decision, result) -> None:
        try:
            coord_dir = self._runtime_reconfiguration_coord_dir()
            coord_dir.mkdir(parents=True, exist_ok=True)
            path = coord_dir / "runtime_reconfiguration_events.jsonl"
            payload = {
                "step": int(step),
                "rank": int(self.rank),
                "job_id": os.environ.get("SLURM_JOB_ID", os.environ.get("JOB_ID", "")),
                "timestamp": time.time(),
                "decision": decision.to_dict() if hasattr(decision, "to_dict") else {},
                "runtime": result.to_dict() if hasattr(result, "to_dict") else {},
            }
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, sort_keys=True) + "\n")
        except Exception as exc:
            print(f"[RuntimeElasticExecutor] failed to write event log: {exc}")

    def _init_history_collector(self):
        """Init history collector."""
        if not self.is_main_process:
            return
        planner_cfg = self.config.global_resource_planner
        runtime_profile_enabled = bool(
            planner_cfg.enabled and planner_cfg.runtime_length_profile_enabled
        )
        if not self.config.enable_history_collection and not runtime_profile_enabled:
            return

        output_dir = self.config.history_output_dir or os.path.join(
            self.config.log_dir, "history"
        )

        runtime_profile_path = ""
        if runtime_profile_enabled:
            runtime_profile_path = str(planner_cfg.runtime_length_profile_jsonl or "")
            if not runtime_profile_path:
                runtime_profile_path = os.path.join(
                    output_dir,
                    "runtime_length_profile.jsonl",
                )
            planner_cfg.runtime_length_profile_jsonl = runtime_profile_path

        experiment_name = self.config.history_experiment_name or ""
        # Keep history artifacts isolated per launched run.  The validated
        # six-node configs intentionally share a history root/name so that
        # operators do not need to edit YAML between EHP and non-EHP runs.
        # Include the scheduler/job identifier when available; this prevents
        # accidental mixing or filename collisions during retries or parallel
        # A/B experiments while preserving the configured prefix for tools
        # that discover ``*history*.jsonl`` files.
        run_id = os.environ.get("SLURM_JOB_ID") or os.environ.get("JOB_ID")
        if run_id:
            experiment_name = f"{experiment_name}_{run_id}" if experiment_name else str(run_id)

        self.history_collector = HistoryDataCollector(
            output_dir=output_dir,
            save_raw_lengths=self.config.history_save_raw_lengths,
            flush_interval=self.config.history_flush_interval,
            experiment_name=experiment_name,
            length_profile_path=runtime_profile_path,
        )
        self.history_collector.initialize()


        self._resource_config_snapshot = HistoryDataCollector.snapshot_resource_config(
            self.config
        )
        if self.train_engine is not None:
            parallel_state = self.train_engine.get_parallel_state()
            self._resource_config_snapshot.train_backend = parallel_state.get(
                "backend",
                self._resource_config_snapshot.train_backend,
            )
            self._resource_config_snapshot.train_tp = parallel_state.get(
                "train_tp",
                self._resource_config_snapshot.train_tp,
            )
            self._resource_config_snapshot.train_pp = parallel_state.get(
                "train_pp",
                self._resource_config_snapshot.train_pp,
            )
            self._resource_config_snapshot.train_dp = parallel_state.get(
                "train_dp",
                self._resource_config_snapshot.train_dp,
            )

    @staticmethod
    def _history_sequence_records(batch: list) -> list[dict[str, Any]]:
        sequence_records = []
        for traj in batch:
            if isinstance(traj, dict):
                pl = traj.get("input_len", 0)
                gl = traj.get("output_len", 0)
                if pl > 0 or gl > 0:
                    record = {
                        "input_len": int(pl),
                        "output_len": int(gl),
                        "sequence_length": int(traj["input_ids"].shape[-1]),
                    }
                    for key in (
                        "n_turns",
                        "prompt_id",
                        "tool_returns",
                        "cmlfq_request_id",
                    ):
                        if key in traj:
                            record[key] = traj[key]
                    if "total_output_tokens" in traj:
                        record["total_output_tokens"] = int(traj["total_output_tokens"])
                    sequence_records.append(record)
        return sequence_records

    def _record_history_step(
        self,
        step: int,
        batch: list,
        stats: dict,
        rollout_time: float,
        train_time: float,
        weight_sync_time: float,
        advantage_time: float,
        recompute_time: float,
        step_total_time: float,
        *,
        profiled_sequences: list[dict[str, Any]] | None = None,
        resource_config: ResourceConfig | None = None,
    ):
        """Record history step."""
        if self.history_collector is None:
            return
        write_length_profile = profiled_sequences is None
        if write_length_profile:
            sequence_records = AsyncRLTrainer._history_sequence_records(batch)
            resource_config = self._resource_config_snapshot
        else:
            sequence_records = profiled_sequences
        sm_stats = self.staleness_manager.get_stats() if self.staleness_manager else None
        control_plane = {}
        for key in (
            "global_resource_planner",
            "global_resource_planner_runtime",
            "rollout_sync_drain",
        ):
            if key in stats:
                control_plane[key] = stats[key]

        self.history_collector.record_step(
            step=step,
            sequence_records=sequence_records,
            rollout_time=rollout_time,
            train_time=train_time,
            weight_sync_time=weight_sync_time,
            advantage_time=advantage_time,
            recompute_logprob_time=recompute_time,
            step_total_time=step_total_time,
            training_stats=stats,
            pipeline_running=getattr(sm_stats, "running", 0) if sm_stats else 0,
            pipeline_accepted=getattr(sm_stats, "accepted", 0) if sm_stats else 0,
            pipeline_rejected=getattr(sm_stats, "rejected", 0) if sm_stats else 0,
            model_version=stats.get("version", 0),
            resource_config=resource_config,
            control_plane=control_plane,
            write_length_profile=write_length_profile,
        )

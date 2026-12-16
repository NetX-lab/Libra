"""Megatron-Core training backend for Qwen3-MoE reinforcement learning."""

from __future__ import annotations

import os
import copy
import json
import uuid
import threading
import time
from collections.abc import Iterable
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers import AutoTokenizer

from RL_Framework.engine.megatron_core_checkpointing import (
    MegatronDistributedCheckpointManager,
)
from RL_Framework.engine.device_utils import set_device
from RL_Framework.engine.logprob_compat import install as install_bounded_logprob
from RL_Framework.engine.optimizer_memory import bound_default_torch_adam_memory
from RL_Framework.workflow.behavior import (
    _validate_probability, is_decoupled, validate_anchor_rows, validate_behavior_rows,
)
from RL_Framework.infra.elastic import (
    GradientPayload,
    GradientUpdate,
    InterReplicaGradientDomain,
)


class MegatronCoreTrainEngine:
    """MCore TP/EP/DDP backend with streaming HF interoperability."""

    supports_pipeline_parallelism = False
    dependency_guide = "requirements-megatron.txt"

    def __init__(
        self,
        *,
        model_path: str,
        learning_rate: float = 1e-6,
        kl_coef: float = 0.001,
        clip_epsilon: float = 0.2,
        micro_batch_size: int = 1,
        recompute_micro_batch_size: int = 1,
        train_tp_size: int = 1,
        train_pp_size: int = 1,
        train_cp_size: int = 1,
        train_ep_size: int = 1,
        expert_tensor_parallel_size: int = 1,
        sequence_parallel: bool = True,
        use_distributed_optimizer: bool = True,
        grad_reduce_in_fp32: bool = False,
        use_precision_aware_optimizer: bool | None = None,
        main_grads_dtype: torch.dtype = torch.bfloat16,
        main_params_dtype: torch.dtype = torch.bfloat16,
        exp_avg_dtype: torch.dtype = torch.bfloat16,
        exp_avg_sq_dtype: torch.dtype = torch.bfloat16,
        optimizer_cpu_offload: bool = False,
        optimizer_offload_fraction: float = 0.0,
        optimizer_pin_cpu_grads: bool = True,
        optimizer_pin_cpu_params: bool = True,
        checkpoint_format: str = "torch_dist",
        fully_parallel_save: bool = True,
        async_save: bool = False,
        streaming_export: bool = True,
        use_transformer_engine: bool = True,
        use_cpu_initialization: bool = False,
        recompute_num_layers: int = 1,
        sync_path: str = "./logs/async_rl_weights",
        grpo_objective: str = "legacy",
        hybrid_weight_transport: str = "tcp",
    ):
        if grpo_objective not in {"legacy", "decoupled"}:
            raise ValueError(f"Unknown grpo_objective: {grpo_objective}")
        self.grpo_objective = grpo_objective
        self.train_backend = "megatron_core"
        self.model_path = model_path
        self.learning_rate = learning_rate
        self.kl_coef = kl_coef
        self.clip_epsilon = clip_epsilon
        self.micro_batch_size = micro_batch_size
        self.recompute_micro_batch_size = max(1, int(recompute_micro_batch_size))
        self.train_tp_size = train_tp_size
        if train_tp_size > 1:
            install_bounded_logprob(self)
        self.train_pp_size = train_pp_size
        self.train_cp_size = train_cp_size
        self.train_ep_size = train_ep_size
        self.expert_tensor_parallel_size = expert_tensor_parallel_size
        self.sequence_parallel = sequence_parallel
        self.use_distributed_optimizer = use_distributed_optimizer
        self.grad_reduce_in_fp32 = grad_reduce_in_fp32
        if use_precision_aware_optimizer is None:
            use_precision_aware_optimizer = optimizer_cpu_offload
        self.use_precision_aware_optimizer = use_precision_aware_optimizer
        if not self.use_precision_aware_optimizer:
            main_grads_dtype = torch.float32
            main_params_dtype = torch.float32
            exp_avg_dtype = torch.float32
            exp_avg_sq_dtype = torch.float32
        self.main_grads_dtype = main_grads_dtype
        self.main_params_dtype = main_params_dtype
        self.exp_avg_dtype = exp_avg_dtype
        self.exp_avg_sq_dtype = exp_avg_sq_dtype
        self.optimizer_cpu_offload = optimizer_cpu_offload
        self.optimizer_offload_fraction = optimizer_offload_fraction
        self.optimizer_pin_cpu_grads = optimizer_pin_cpu_grads
        self.optimizer_pin_cpu_params = optimizer_pin_cpu_params
        self.streaming_export = streaming_export
        self.use_transformer_engine = use_transformer_engine
        self.use_cpu_initialization = use_cpu_initialization
        self.recompute_num_layers = recompute_num_layers

        self.rank = int(os.getenv("RANK", "0"))
        self.local_rank = int(os.getenv("LOCAL_RANK", "0"))
        self.world_size = int(os.getenv("WORLD_SIZE", "1"))
        self.is_main_process = self.rank == 0
        self.current_version = 0
        self.optimizer_revision = 0
        if hybrid_weight_transport not in {"tcp", "nccl"}:
            raise ValueError(f"Unknown native Hybrid weight transport: {hybrid_weight_transport}")
        self.hybrid_weight_transport = hybrid_weight_transport
        self._native_weight_snapshots = {}
        self._elastic_state_server = None
        self._elastic_async_snapshot_mgr = None
        self._elastic_snapshot_urls = {}
        self._elastic_snapshot_complete_flags: dict[int, bool] = {}
        self._per_step_async_snapshot_enabled = False
        self._per_step_snapshot_max_retained = 2
        self._per_step_snapshot_receipt_dir: Path | None = None
        self._state_transfer_transport: str | bool = "auto"
        self._state_transfer_rdma_config: dict[str, Any] = {}
        self._state_transfer_advertised_host: str | None = None
        self._elastic_model_lock = threading.RLock()
        self._elastic_batch_partition = None
        self._elastic_expected_state_version = 0
        self._elastic_seen_payloads = set()

        self.bridge = None
        self.provider = None
        self.model: list[Any] = []
        self.optimizer = None
        self.gradient_only = False
        self.tokenizer = None
        self.max_seq_length = 0
        self.elastic_gradient_domain: InterReplicaGradientDomain | None = None
        self._elastic_gradient_process_group = None
        self._elastic_gradient_process_group_owned = False
        self._elastic_gradient_group_ranks: tuple[int, ...] = ()
        self._pending_hybrid_gradients: list[GradientPayload] = []
        self._hybrid_gradient_condition = threading.Condition()
        self._elastic_training_step = -1
        self._elastic_step_hybrid_workers: tuple[str, ...] = ()
        self._elastic_gradient_update_callback = None
        self._hybrid_optimizer_cuda_cache_released = False
        self._hybrid_gradient_communication_groups = []
        self.hybrid_lockstep_gradient_sync = True
        self._elastic_active_gradient_timeout_s = 300.0
        self.checkpoints = MegatronDistributedCheckpointManager(
            sync_path=sync_path,
            checkpoint_format=checkpoint_format,
            fully_parallel_save=fully_parallel_save,
            async_save=async_save,
        )

    def initialize(
        self,
        max_seq_length: int = 2048,
        initialize_optimizer: bool = True,
        *, gradient_only: bool = False,
    ):
        def init_phase(name: str) -> None:
            print(
                f"MCORE_INIT_PHASE rank={self.rank} local_rank={self.local_rank} {name}",
                flush=True,
            )

        init_phase("start")
        self.gradient_only = gradient_only
        if gradient_only:
            if self.world_size != self.train_tp_size or self.train_ep_size != 1 or self.train_cp_size != 1:
                raise ValueError("gradient-only Hybrid requires dense TP with DP, EP and CP equal to one")
            initialize_optimizer = False
            self.use_distributed_optimizer = False
        if not 0.0 <= self.optimizer_offload_fraction <= 1.0:
            raise ValueError("optimizer_offload_fraction must be between 0 and 1")
        if (
            self.optimizer_offload_fraction > 0.0
            and not self.optimizer_cpu_offload
        ):
            raise ValueError(
                "optimizer_offload_fraction requires optimizer_cpu_offload=True"
            )
        if self.train_pp_size != 1 and not self.supports_pipeline_parallelism:
            raise ValueError(
                "MegatronCoreTrainEngine currently supports PP=1; use TP/EP/DP "
                "for Qwen3-30B-A3B"
            )
        self._prepare_accelerator()
        self.max_seq_length = max_seq_length

        init_phase("imports_start")
        try:
            from megatron.bridge import AutoBridge
            from megatron.core.distributed import DistributedDataParallelConfig
            from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
            if not self.supports_pipeline_parallelism:
                from RL_Framework.engine.megatron_core_attention import (
                    apply_megatron_core_014_compatibility,
                )
            if not self.use_transformer_engine:
                from RL_Framework.engine.megatron_core_attention import torch_sdpa_layer_spec
        except ImportError as exc:
            raise RuntimeError(
                f"Megatron-Core dependencies are unavailable. See {self.dependency_guide}."
            ) from exc
        init_phase("imports_complete")
        if not self.supports_pipeline_parallelism:
            apply_megatron_core_014_compatibility()

        init_phase("tokenizer_load_start")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            trust_remote_code=True,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        init_phase("tokenizer_load_complete")

        init_phase("bridge_load_start")
        self.bridge = self._load_bridge(AutoBridge)
        init_phase("bridge_load_complete")
        init_phase("provider_build_start")
        self.provider = self.bridge.to_megatron_provider(load_weights=not gradient_only)
        if gradient_only:
            self.provider.perform_initialization = False
        if not self.use_transformer_engine:
            self.provider.transformer_layer_spec = torch_sdpa_layer_spec
        self._configure_provider(max_seq_length)
        init_phase("provider_finalize_start")
        self.provider.finalize()
        init_phase("provider_finalize_complete")
        init_phase("parallel_init_start")
        self.provider.initialize_model_parallel(seed=42)
        init_phase("parallel_init_complete")

        init_phase(
            "model_build_start "
            f"use_cpu_initialization={self.use_cpu_initialization}"
        )
        ddp_config = DistributedDataParallelConfig(
            grad_reduce_in_fp32=self.grad_reduce_in_fp32,
            overlap_grad_reduce=False,
            overlap_param_gather=False,
            use_distributed_optimizer=self.use_distributed_optimizer,
            check_for_nan_in_grad=True,
        )
        self.model = self.provider.provide_distributed_model(
            ddp_config=ddp_config,
            wrap_with_ddp=initialize_optimizer or gradient_only,
            bf16=True,
            use_cpu_initialization=self.use_cpu_initialization,
            data_parallel_random_init=False,
        )
        init_phase("model_build_complete")
        if not gradient_only:
            self._validate_conversion_coverage()
            if self.is_main_process:
                print("MCORE_INIT_PHASE conversion_validation_complete", flush=True)

        if initialize_optimizer:
            if self.is_main_process:
                print("MCORE_INIT_PHASE optimizer_build_start", flush=True)
            optimizer_config = OptimizerConfig(
                optimizer="adam",
                lr=self.learning_rate,
                min_lr=0.0,
                weight_decay=0.01,
                adam_beta1=0.9,
                adam_beta2=0.95,
                adam_eps=1e-8,
                bf16=True,
                params_dtype=torch.bfloat16,
                use_precision_aware_optimizer=(
                    self.use_precision_aware_optimizer
                ),
                main_grads_dtype=self.main_grads_dtype,
                main_params_dtype=self.main_params_dtype,
                exp_avg_dtype=self.exp_avg_dtype,
                exp_avg_sq_dtype=self.exp_avg_sq_dtype,
                clip_grad=1.0,
                use_distributed_optimizer=self.use_distributed_optimizer,
                overlap_param_gather=False,
                optimizer_cpu_offload=self.optimizer_cpu_offload,
                optimizer_offload_fraction=self.optimizer_offload_fraction,
                overlap_cpu_optimizer_d2h_h2d=False,
                pin_cpu_grads=self.optimizer_pin_cpu_grads,
                pin_cpu_params=self.optimizer_pin_cpu_params,
            )
            self.optimizer = get_megatron_optimizer(
                optimizer_config,
                self.model,
                use_gloo_process_groups=True,
            )
            bounded_groups = bound_default_torch_adam_memory(self.optimizer,
                release_main_gradients=(getattr(self, 'use_distributed_optimizer', False)
                    and not getattr(self, 'grad_reduce_in_fp32', False)
                    and not getattr(self, 'optimizer_cpu_offload', False)))
            if bounded_groups and self.is_main_process:
                print(
                    "MCORE_INIT_PHASE native_torch_adam_foreach_disabled "
                    f"groups={bounded_groups}",
                    flush=True,
                )
            if self.is_main_process:
                print("MCORE_INIT_PHASE optimizer_build_complete", flush=True)
        if self.is_main_process:
            print(
                "MegatronCoreTrainEngine initialized: "
                f"tp={self.train_tp_size}, pp={self.train_pp_size}, "
                f"cp={self.train_cp_size}, ep={self.train_ep_size}, "
                f"dp={self.get_data_parallel_world_size()}, "
                f"distributed_optimizer="
                f"{self.use_distributed_optimizer and initialize_optimizer}, "
                f"optimizer_cpu_offload="
                f"{self.optimizer_cpu_offload and initialize_optimizer}, "
                f"optimizer_offload_fraction="
                f"{self.optimizer_offload_fraction if initialize_optimizer else 0.0}",
                flush=True,
            )

    def _load_bridge(self, auto_bridge):
        return auto_bridge.from_hf_pretrained(self.model_path, trust_remote_code=True)

    def _configure_provider(self, max_seq_length: int) -> None:
        provider = self.provider
        provider.tensor_model_parallel_size = self.train_tp_size
        provider.pipeline_model_parallel_size = self.train_pp_size
        provider.context_parallel_size = self.train_cp_size
        provider.expert_model_parallel_size = self.train_ep_size
        provider.expert_tensor_parallel_size = self.expert_tensor_parallel_size
        provider.sequence_parallel = (
            self.sequence_parallel and self.train_tp_size > 1
        )
        provider.seq_length = max_seq_length
        provider.pipeline_dtype = torch.bfloat16
        provider.params_dtype = torch.bfloat16
        provider.bf16 = True
        provider.fp16 = False
        provider.parallel_output = True
        provider.recompute_granularity = "full"
        provider.recompute_method = "uniform"
        provider.recompute_num_layers = max(1, self.recompute_num_layers)
        # The CUDA grouped-GEMM extension is optional on the current cluster.
        provider.moe_grouped_gemm = (
            os.getenv("MCORE_MOE_GROUPED_GEMM", "1").lower()
            not in {"0", "false", "no"}
        )
        provider.moe_permute_fusion = False
        # MCore's fused bias/dropout/add path is disabled for the supported
        # CUDA stack because it is not required by the SDPA adapter.
        provider.bias_dropout_fusion = False
        provider.moe_router_dtype = None
        provider.moe_token_dispatcher_type = "alltoall"
        if self.use_transformer_engine:
            try:
                import transformer_engine  # noqa: F401
            except ImportError as exc:
                raise RuntimeError(
                    "Transformer Engine was requested but is not installed. "
                    "Set megatron_use_transformer_engine=false to use the "
                    "PyTorch Flash SDPA adapter."
                ) from exc

    def _validate_conversion_coverage(self) -> None:
        tasks = self.bridge.get_conversion_tasks(self.model)
        local_missing = [
            task.param_name
            for task in tasks
            if task.mapping is None
        ]
        if dist.is_initialized():
            missing_by_rank: list[list[str] | None] = [
                None
            ] * dist.get_world_size()
            dist.all_gather_object(missing_by_rank, local_missing)
        else:
            missing_by_rank = [local_missing]
        missing_count = sum(len(names or []) for names in missing_by_rank)
        if missing_count:
            examples = [
                f"rank={rank}:{name}"
                for rank, names in enumerate(missing_by_rank)
                for name in (names or [])[:3]
            ][:12]
            raise RuntimeError(
                "Megatron Bridge left "
                f"{missing_count} local parameters unmapped; "
                f"examples={examples}"
            )

    def get_version(self) -> int:
        return self.current_version

    def set_version(self, version: int):
        self.current_version = version

    def get_data_parallel_world_size(self) -> int:
        parallel_state = self._parallel_state()
        return int(
            parallel_state.get_data_parallel_world_size(
                with_context_parallel=True
            )
        )

    def get_data_parallel_rank(self) -> int:
        parallel_state = self._parallel_state()
        return int(
            parallel_state.get_data_parallel_rank(
                with_context_parallel=True
            )
        )

    def get_local_batch_size(self, global_batch_size: int) -> int:
        dp_size = self.get_data_parallel_world_size()
        if global_batch_size % dp_size != 0:
            raise ValueError(
                "global_batch_size must be divisible by MCore DP size: "
                f"{global_batch_size} vs {dp_size}"
            )
        return global_batch_size // dp_size

    def is_batch_source(self) -> bool:
        parallel_state = self._parallel_state()
        return (
            parallel_state.get_tensor_model_parallel_rank() == 0
            and parallel_state.is_pipeline_first_stage()
        )

    def distribute_trajectories(
        self,
        trajectories: list[dict[str, Any]] | None,
    ) -> list[dict[str, Any]]:
        if self.train_tp_size == 1 or not dist.is_initialized():
            return trajectories or []
        parallel_state = self._parallel_state()
        source_rank = parallel_state.get_tensor_model_parallel_src_rank()
        payload = [trajectories if self.rank == source_rank else None]
        dist.broadcast_object_list(
            payload,
            src=source_rank,
            group=parallel_state.get_tensor_model_parallel_group(),
        )
        return payload[0] or []

    def align_distributed_trajectories(
        self,
        trajectories: list[dict[str, Any]],
        *,
        shared_shapes: bool = False,
    ) -> list[dict[str, Any]]:
        if not dist.is_initialized() or self.world_size <= 1:
            return trajectories
        lengths = [int(item["input_ids"].shape[-1]) for item in trajectories]
        if not shared_shapes:
            distributed_lengths = torch.tensor(lengths, device=self._device(), dtype=torch.long)
            dist.all_reduce(distributed_lengths, op=dist.ReduceOp.MAX)
            lengths = distributed_lengths.tolist()
        alignment = self._sequence_parallel_alignment()
        pad_token_id = int(self.tokenizer.pad_token_id)
        for trajectory, target_length in zip(trajectories, lengths):
            current_length = int(trajectory["input_ids"].shape[-1])
            aligned_length = self._round_sequence_length(int(target_length), alignment)
            pad_width = aligned_length - current_length
            if pad_width <= 0:
                continue
            trajectory["input_ids"] = F.pad(
                trajectory["input_ids"],
                (0, pad_width),
                value=pad_token_id,
            )
            trajectory["attention_mask"] = F.pad(
                trajectory["attention_mask"],
                (0, pad_width),
                value=0,
            )
            if not is_decoupled(self) or "logprobs" in trajectory:
                trajectory["logprobs"] = F.pad(
                    trajectory["logprobs"],
                    (0, pad_width),
                    value=0.0,
                )
            trajectory["loss_mask"] = F.pad(
                trajectory["loss_mask"],
                (0, pad_width),
                value=0,
            )
        return trajectories

    def _sequence_parallel_alignment(self) -> int:
        if self.sequence_parallel and self.train_tp_size > 1:
            return int(self.train_tp_size)
        return 1

    @staticmethod
    def _round_sequence_length(length: int, alignment: int) -> int:
        if alignment <= 1:
            return int(length)
        return ((int(length) + alignment - 1) // alignment) * alignment

    def _pad_micro_batch_for_sequence_parallel(
        self,
        micro_batch: dict[str, Any],
    ) -> dict[str, Any]:
        alignment = self._sequence_parallel_alignment()
        input_ids = micro_batch["input_ids"]
        target_length = self._round_sequence_length(input_ids.shape[1], alignment)
        pad_width = target_length - input_ids.shape[1]
        if pad_width <= 0:
            return micro_batch

        pad_token_id = int(self.tokenizer.pad_token_id)
        micro_batch["input_ids"] = F.pad(
            input_ids,
            (0, pad_width),
            value=pad_token_id,
        )
        if "attention_mask" in micro_batch:
            micro_batch["attention_mask"] = F.pad(
                micro_batch["attention_mask"],
                (0, pad_width),
                value=0,
            )
        if "old_logprobs" in micro_batch:
            micro_batch["old_logprobs"] = F.pad(
                micro_batch["old_logprobs"],
                (0, pad_width),
                value=0.0,
            )
        if "behavior_logprobs" in micro_batch:
            micro_batch["behavior_logprobs"] = F.pad(
                micro_batch["behavior_logprobs"], (0, pad_width), value=0.0)
        if "loss_mask" in micro_batch:
            micro_batch["loss_mask"] = F.pad(
                micro_batch["loss_mask"],
                (0, pad_width),
                value=0,
            )
        return micro_batch

    def recompute_logprobs(self, trajectories: list[dict[str, Any]]):
        decoupled = is_decoupled(self)
        if decoupled:
            validate_behavior_rows(trajectories)
        revision = int(getattr(self, "optimizer_revision", 0))
        self._set_train_mode(False)
        try:
            with torch.no_grad():
                for micro_batch in self._iter_recompute_micro_batches(trajectories):
                    logits = self._forward(micro_batch)
                    action_log_probs = self._action_log_probs(logits, micro_batch["input_ids"]).cpu()
                    del logits
                    for row, trajectory in zip(action_log_probs, micro_batch["trajectories"]):
                        updated = (torch.zeros(trajectory["input_ids"].shape, dtype=torch.float32)
                                   if decoupled else torch.zeros_like(trajectory["logprobs"]))
                        length = min(row.shape[0], updated.shape[1] - 1)
                        if decoupled and trajectory["loss_mask"][:, 1 + length:].any():
                            raise ValueError("Anchor recomputation omitted an active action token")
                        updated[:, 1 : 1 + length] = row[:length].unsqueeze(0)
                        trajectory["logprobs"] = updated
                        if decoupled:
                            _validate_probability(trajectory, "logprobs")
                            trajectory["anchor_optimizer_revision"] = revision
            if decoupled:
                if int(self.optimizer_revision) != revision:
                    raise RuntimeError("Optimizer revision changed during anchor recomputation")
        finally:
            self._set_train_mode(True)

    def grpo_update(
        self,
        trajectories: list[dict[str, Any]],
        ppo_epochs: int = 1,
    ) -> dict[str, float]:
        if is_decoupled(self):
            if ppo_epochs != 1:
                raise ValueError("Decoupled PPO requires ppo_epochs=1")
            validate_anchor_rows(trajectories, self.optimizer_revision)
        epoch_stats: list[dict[str, float]] = []
        for _ in range(ppo_epochs):
            micro_batches = list(self._iter_micro_batches(trajectories))
            self._zero_grad()
            self._set_train_mode(True)
            local_stats: list[dict[str, float]] = []
            for micro_batch in micro_batches:
                scale = len(micro_batch["trajectories"]) / max(len(trajectories), 1)
                local_stats.append(self._backward_core_micro_batch(
                    micro_batch, scale, core_scale=self._elastic_core_loss_scale(),
                ))
            epoch_stats.append(self._finalize_core_update(local_stats))
        result = self._merge_stats(epoch_stats)
        result["version"] = self.current_version
        return result

    def grpo_update_grouped(
        self,
        groups: Iterable[list[dict[str, Any]]],
        *,
        global_sample_count: int,
    ) -> tuple[dict[str, float], float]:
        """Anchor and accumulate each still-owned group against one fixed revision."""
        self._zero_grad()
        revision = self.optimizer_revision
        # MCore's first collective averages across Core DP lanes.
        sample_scale = self.get_data_parallel_world_size() / global_sample_count
        recompute_s = 0.
        local_stats = []
        for group in groups:
            started = time.monotonic()
            self.recompute_logprobs(group)
            anchored = time.monotonic()
            recompute_s += anchored - started
            if is_decoupled(self):
                validate_anchor_rows(group, revision)
            for micro_batch in self._iter_micro_batches(group):
                scale = len(micro_batch["trajectories"]) * sample_scale
                local_stats.append(self._backward_core_micro_batch(micro_batch, scale))

        result = self._finalize_core_update(local_stats)
        result["version"] = self.current_version
        return result, recompute_s

    def _backward_core_micro_batch(self, micro_batch, scale, *, core_scale=1.0):
        logits = self._forward(micro_batch)
        loss, stats = self._loss(micro_batch, logits)
        del logits
        scaled_loss = loss * scale
        if core_scale != 1.0:
            scaled_loss = scaled_loss * core_scale
        self.optimizer.scale_loss(scaled_loss).backward()
        return stats

    def _finalize_core_update(self, local_stats):
        from megatron.core.distributed import finalize_model_grads

        finalize_model_grads(self.model)
        hybrid_stats = self._apply_elastic_inter_replica_gradients()
        grad_norm = self._commit_optimizer_step()
        merged = self._merge_stats(local_stats + (hybrid_stats or []))
        # Hybrid adds samples to this update, not additional Core norm observations.
        merged["n_updates"] = sum(float(item.get("n_updates", 1.0)) for item in local_stats)
        merged["grad_norm"] = float(grad_norm.detach().item() if isinstance(grad_norm, torch.Tensor)
                                    else grad_norm or 0.)
        return self._reduce_stats(merged)

    def _commit_optimizer_step(self):
        self.wait_pending_elastic_state_snapshot()
        with getattr(self, "_elastic_model_lock", nullcontext()):
            update_successful, grad_norm, _ = self.optimizer.step()
            if not update_successful:
                raise FloatingPointError("Megatron optimizer rejected the update")
            self.optimizer_revision += 1
            if (
                getattr(self, "_per_step_async_snapshot_enabled", False)
                and not getattr(self, "elastic_gradient_delivery_only", False)
                and not getattr(self, "gradient_only", False)
            ):
                self.capture_elastic_state_snapshot_async()
        return grad_norm

    def save_weights(self, path: str, version: int):
        if Path(path) != self.checkpoints.sync_path:
            self.checkpoints.sync_path = Path(path)
        self.checkpoints.save(
            model=self.model,
            optimizer=self.optimizer,
            bridge=self.bridge,
            version=version,
            topology=self.get_parallel_state(),
            export_for_rollout=self.streaming_export,
        )

    def stream_rollout_weights(self):
        """Yield complete HF-format tensors directly from GPU memory."""
        if self.bridge is None or not self.model:
            raise RuntimeError("Megatron Bridge/model is not initialized")
        return self.bridge.export_hf_weights(
            self.model,
            cpu=False,
            show_progress=self.is_main_process,
        )

    def load_weights(self, path: str, version: int):
        if Path(path) != self.checkpoints.sync_path:
            self.checkpoints.sync_path = Path(path)
        self.checkpoints.load(
            model=self.model,
            optimizer=self.optimizer,
            version=version,
        )
        bound_default_torch_adam_memory(self.optimizer,
            release_main_gradients=(getattr(self, 'use_distributed_optimizer', False)
                and not getattr(self, 'grad_reduce_in_fp32', False)
                and not getattr(self, 'optimizer_cpu_offload', False)))
        self.current_version = version

    def get_parallel_state(self) -> dict[str, Any]:
        return {
            "backend": self.train_backend,
            "train_tp": self.train_tp_size,
            "train_pp": self.train_pp_size,
            "train_cp": self.train_cp_size,
            "train_ep": self.train_ep_size,
            "train_dp": self.get_data_parallel_world_size(),
            "distributed_optimizer": self.use_distributed_optimizer,
            "checkpoint_format": self.checkpoints.checkpoint_format,
            "streaming_export": self.streaming_export,
            "transformer_engine": self.use_transformer_engine,
            "elastic_gradient_domain": self.elastic_gradient_domain is not None,
            "elastic_gradient_ccl_isolated": bool(
                self._elastic_gradient_process_group is not None
            ),
            "elastic_gradient_group_ranks": list(self._elastic_gradient_group_ranks),
        }

    def get_elastic_core_replica_ids(self) -> list[str]:
        return [
            f"dp{index}"
            for index in range(max(1, self.get_data_parallel_world_size()))
        ]

    def get_elastic_lane_state(self) -> dict[str, int]:
        parallel_state = self._parallel_state()
        return {
            "global_rank": self.rank,
            "data_parallel_rank": self.get_data_parallel_rank(),
            "tensor_parallel_rank": int(parallel_state.get_tensor_model_parallel_rank()),
            "pipeline_parallel_rank": int(parallel_state.get_pipeline_model_parallel_rank()),
            "context_parallel_rank": int(parallel_state.get_context_parallel_rank()),
        }

    def configure_elastic_training(
        self,
        core_replica_ids: list[str] | None = None,
        decouple_communication_domains: bool = True,
        replica_world_size: int | None = None,
    ) -> InterReplicaGradientDomain:
        core_ids = core_replica_ids or self.get_elastic_core_replica_ids()
        if decouple_communication_domains:
            self.initialize_elastic_communication_domain()
        self.elastic_gradient_domain = InterReplicaGradientDomain(
            core_replica_ids=core_ids,
            process_group=(
                None
                if decouple_communication_domains
                else self.get_elastic_core_process_group()
            ),
            communication_domains=(
                None
                if not decouple_communication_domains
                else self._elastic_communication_domains()
            ),
            decouple_communication_domains=decouple_communication_domains,
            require_isolated_process_group=decouple_communication_domains,
            replica_world_size=int(replica_world_size or max(1, self.train_tp_size * self.train_pp_size * self.train_cp_size)),
            local_replica_rank=int(self.rank % max(1, int(replica_world_size or max(1, self.train_tp_size * self.train_pp_size * self.train_cp_size)))),
        )
        return self.elastic_gradient_domain

    def get_elastic_core_process_group(self):
        return self._parallel_state().get_data_parallel_group(
            with_context_parallel=True
        )

    def set_elastic_gradient_domain(
        self,
        domain: InterReplicaGradientDomain | None,
    ) -> None:
        self.elastic_gradient_domain = domain
        if domain is not None and not domain.decoupled_communication_domains:
            domain.process_group = self.get_elastic_core_process_group()
        elif domain is not None:
            self.initialize_elastic_communication_domain()
            domain.bind_hybrid_process_group(self._elastic_gradient_process_group)

    def initialize_elastic_communication_domain(self):
        """Create one isolated NCCL communicator for the elastic DP lane.

        The communicator is created once, collectively during trainer setup,
        and is never reused for Megatron's core data-parallel collectives. The
        ``use_local_synchronization`` path is safe here because DP groups are
        disjoint for a fixed TP/PP/CP lane.
        """
        if self._elastic_gradient_process_group is not None:
            return self._elastic_gradient_process_group
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError(
                "cannot create isolated elastic CCL domain before dist init"
            )
        core_group = self.get_elastic_core_process_group()
        ranks_fn = getattr(dist, "get_process_group_ranks", None)
        if callable(ranks_fn):
            ranks = tuple(int(rank) for rank in ranks_fn(core_group))
        else:
            global_rank_fn = getattr(dist, "get_global_rank", None)
            if not callable(global_rank_fn):
                raise RuntimeError(
                    "torch.distributed lacks process-group rank introspection; "
                    "cannot safely isolate the elastic CCL domain"
                )
            ranks = tuple(
                int(global_rank_fn(core_group, index))
                for index in range(dist.get_world_size(group=core_group))
            )
        if not ranks:
            raise RuntimeError("Megatron data-parallel group has no ranks")
        backend = dist.get_backend(core_group)
        try:
            group = dist.new_group(
                ranks=list(ranks),
                backend=backend,
                use_local_synchronization=True,
            )
        except TypeError as exc:
            raise RuntimeError(
                "this torch.distributed build does not support local-synchronized "
                "isolated CCL groups; refusing to fall back to the core group"
            ) from exc
        if group is core_group:
            raise RuntimeError("isolated elastic CCL group aliases the core group")
        self._elastic_gradient_process_group = group
        self._elastic_gradient_process_group_owned = True
        self._elastic_gradient_group_ranks = ranks
        print(
            "[ElasticCCL] isolated process group created "
            f"backend={backend} ranks={list(ranks)} core_group={id(core_group)} "
            f"elastic_group={id(group)}",
            flush=True,
        )
        return group

    def _elastic_communication_domains(self):
        from RL_Framework.infra.elastic.hybrid_pool import GradientCommunicationDomains

        return GradientCommunicationDomains(
            core_process_group=self.get_elastic_core_process_group(),
            hybrid_process_group=self._elastic_gradient_process_group,
            decoupled=True,
        )

    def close_elastic_communication_domain(self) -> None:
        if getattr(self, "_elastic_async_snapshot_mgr", None) is not None:
            self._elastic_async_snapshot_mgr.close()
            self._elastic_async_snapshot_mgr = None
        if self._elastic_state_server is not None:
            self._elastic_state_server.close()
            self._elastic_state_server = None
        self._elastic_snapshot_urls.clear()
        if hasattr(self, "_elastic_snapshot_complete_flags"):
            self._elastic_snapshot_complete_flags.clear()
        self._native_weight_snapshots.clear()
        group = self._elastic_gradient_process_group
        self._elastic_gradient_process_group = None
        self._elastic_gradient_group_ranks = ()
        if group is not None and self._elastic_gradient_process_group_owned:
            try:
                dist.destroy_process_group(group)
            except Exception:
                pass
        self._elastic_gradient_process_group_owned = False

    def rebuild_core_parallelism(
        self,
        *,
        train_tp_size: int,
        train_pp_size: int = 1,
        train_cp_size: int = 1,
        train_ep_size: int = 1,
        micro_batch_size: int | None = None,
        rebuild_checkpoint_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Collectively reshard and rebuild Core ``(TP, EP, PP, CP, DP)`` inside a slack window (§4.4, §7.4)."""
        import gc
        import shutil

        new_tp = max(1, int(train_tp_size))
        new_pp = max(1, int(train_pp_size))
        new_cp = max(1, int(train_cp_size))
        new_ep = max(1, int(train_ep_size))
        if new_pp != 1 and not getattr(self, "supports_pipeline_parallelism", False):
            raise ValueError("MegatronCoreTrainEngine requires supports_pipeline_parallelism for PP > 1")
        denom = new_tp * new_pp * new_cp
        if self.world_size % denom != 0:
            raise ValueError(
                f"Core world_size={self.world_size} is not divisible by tp*pp*cp={denom}"
            )
        new_dp = self.world_size // denom
        if new_ep > 1 and new_dp % new_ep != 0:
            raise ValueError(
                f"Core DP={new_dp} is not divisible by train_ep_size={new_ep}"
            )

        if micro_batch_size is not None and int(micro_batch_size) > 0:
            self.micro_batch_size = int(micro_batch_size)

        if (
            new_tp == int(self.train_tp_size)
            and new_pp == int(self.train_pp_size)
            and new_cp == int(self.train_cp_size)
            and new_ep == int(self.train_ep_size)
        ):
            return {
                "rebuilt": False,
                "optimizer_revision": int(self.optimizer_revision),
                "version": int(self.current_version),
                "parallel_state": self.get_parallel_state(),
            }

        from megatron.core.distributed import DistributedDataParallelConfig
        from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
        if not self.use_transformer_engine:
            from RL_Framework.engine.megatron_core_attention import torch_sdpa_layer_spec

        saved_version = int(self.current_version)
        saved_revision = int(self.optimizer_revision)
        self.wait_pending_elastic_state_snapshot()
        self._synchronize_optimizer_parameters()

        ckpt_root = (
            Path(rebuild_checkpoint_dir)
            if rebuild_checkpoint_dir
            else (self.checkpoints.sync_path / f"_tier2_core_rebuild_rev{saved_revision}")
        )
        # Use a dedicated non-cached torch_dist manager so Megatron-Core dist_checkpointing
        # reshards arbitrary (TP, PP, CP, EP, DP) model + DistributedOptimizer shards cleanly.
        rebuild_ckpt = MegatronDistributedCheckpointManager(
            sync_path=str(ckpt_root),
            checkpoint_format="torch_dist",
            fully_parallel_save=False,
            async_save=False,
        )
        prev_export_only = os.environ.get("MEGATRON_ROLLOUT_EXPORT_ONLY")
        os.environ["MEGATRON_ROLLOUT_EXPORT_ONLY"] = "0"
        try:
            rebuild_ckpt.save(
                model=self.model,
                optimizer=self.optimizer,
                bridge=self.bridge,
                version=saved_revision,
                topology=self.get_parallel_state(),
                export_for_rollout=False,
            )
        finally:
            if prev_export_only is None:
                os.environ.pop("MEGATRON_ROLLOUT_EXPORT_ONLY", None)
            else:
                os.environ["MEGATRON_ROLLOUT_EXPORT_ONLY"] = prev_export_only

        had_isolated_ccl = bool(self._elastic_gradient_process_group is not None)
        had_optimizer = bool(self.optimizer is not None) and not bool(
            getattr(self, "gradient_only", False)
        )
        self.close_elastic_communication_domain()
        self.elastic_gradient_domain = None
        if hasattr(self, "_hybrid_gradient_communication_groups"):
            self._hybrid_gradient_communication_groups.clear()

        self.optimizer = None
        self.model = []
        parallel_state = self._parallel_state()
        parallel_state.destroy_model_parallel()
        try:
            from megatron.core.tensor_parallel.random import get_cuda_rng_tracker
            tracker = get_cuda_rng_tracker()
            if hasattr(tracker, "reset"):
                tracker.reset()
        except Exception:
            pass
        try:
            from megatron.core.num_microbatches_calculator import destroy_num_microbatches_calculator
            destroy_num_microbatches_calculator()
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if dist.is_initialized():
            dist.barrier()

        self.train_tp_size = new_tp
        self.train_pp_size = new_pp
        self.train_cp_size = new_cp
        self.train_ep_size = new_ep
        if new_tp > 1:
            install_bounded_logprob(self)

        try:
            self.provider = self.bridge.to_megatron_provider(load_weights=False)
        except TypeError:
            self.provider = self.bridge.to_megatron_provider(load_weights=True)
        if not self.use_transformer_engine:
            self.provider.transformer_layer_spec = torch_sdpa_layer_spec
        self._configure_provider(self.max_seq_length)
        self.provider.finalize()
        self.provider.initialize_model_parallel(seed=42)

        ddp_config = DistributedDataParallelConfig(
            grad_reduce_in_fp32=self.grad_reduce_in_fp32,
            overlap_grad_reduce=False,
            overlap_param_gather=False,
            use_distributed_optimizer=self.use_distributed_optimizer,
            check_for_nan_in_grad=True,
        )
        self.model = self.provider.provide_distributed_model(
            ddp_config=ddp_config,
            wrap_with_ddp=had_optimizer,
            bf16=True,
            use_cpu_initialization=self.use_cpu_initialization,
            data_parallel_random_init=False,
        )
        if had_optimizer:
            optimizer_config = OptimizerConfig(
                optimizer="adam",
                lr=self.learning_rate,
                min_lr=0.0,
                weight_decay=0.01,
                adam_beta1=0.9,
                adam_beta2=0.95,
                adam_eps=1e-8,
                bf16=True,
                params_dtype=torch.bfloat16,
                use_precision_aware_optimizer=self.use_precision_aware_optimizer,
                main_grads_dtype=self.main_grads_dtype,
                main_params_dtype=self.main_params_dtype,
                exp_avg_dtype=self.exp_avg_dtype,
                exp_avg_sq_dtype=self.exp_avg_sq_dtype,
                clip_grad=1.0,
                use_distributed_optimizer=self.use_distributed_optimizer,
                overlap_param_gather=False,
                optimizer_cpu_offload=self.optimizer_cpu_offload,
                optimizer_offload_fraction=self.optimizer_offload_fraction,
                overlap_cpu_optimizer_d2h_h2d=False,
                pin_cpu_grads=self.optimizer_pin_cpu_grads,
                pin_cpu_params=self.optimizer_pin_cpu_params,
            )
            self.optimizer = get_megatron_optimizer(
                optimizer_config,
                self.model,
                use_gloo_process_groups=True,
            )

        rebuild_ckpt.load(
            model=self.model,
            optimizer=self.optimizer,
            version=saved_revision,
        )
        if self.optimizer is not None:
            bound_default_torch_adam_memory(
                self.optimizer,
                release_main_gradients=(
                    getattr(self, "use_distributed_optimizer", False)
                    and not getattr(self, "grad_reduce_in_fp32", False)
                    and not getattr(self, "optimizer_cpu_offload", False)
                ),
            )
        self.current_version = saved_version
        self.optimizer_revision = saved_revision
        self._synchronize_optimizer_parameters()

        # Reset cached strategies on the main checkpoint manager so future periodic saves
        # reflect the newly rebuilt parallel distribution.
        self.checkpoints._save_strategy = None
        self.checkpoints._load_strategy = None

        if had_isolated_ccl and dist.is_initialized():
            self.initialize_elastic_communication_domain()

        if dist.is_initialized():
            dist.barrier()
        if self.is_main_process:
            shutil.rmtree(ckpt_root, ignore_errors=True)
            print(
                "[Tier2CoreRebuild] MegatronCoreTrainEngine rebuilt parallelism: "
                f"tp={self.train_tp_size}, pp={self.train_pp_size}, "
                f"cp={self.train_cp_size}, ep={self.train_ep_size}, "
                f"dp={self.get_data_parallel_world_size()}, rev={self.optimizer_revision}",
                flush=True,
            )
        if dist.is_initialized():
            dist.barrier()
        return {
            "rebuilt": True,
            "optimizer_revision": int(self.optimizer_revision),
            "version": int(self.current_version),
            "parallel_state": self.get_parallel_state(),
        }

    def get_elastic_gradient_process_group(self):
        return self._elastic_gradient_process_group

    def enqueue_hybrid_gradient_payload(self, payload: GradientPayload) -> None:
        domain = self.elastic_gradient_domain
        if domain is None:
            raise RuntimeError("hybrid gradient arrived without an elastic domain")
        membership = domain.membership_state()
        epochs = membership["membership_epochs"]
        if payload.step != self._elastic_training_step:
            raise ValueError("hybrid gradient training step does not match")
        if payload.state_version != self._elastic_expected_state_version:
            raise ValueError("hybrid gradient optimizer revision does not match")
        if payload.membership_epoch != epochs.get(payload.replica_id):
            raise ValueError("hybrid gradient membership epoch does not match")
        if payload.replica_id not in self._elastic_step_hybrid_workers:
            raise ValueError("unexpected hybrid gradient replica")
        if payload.zero_placeholder:
            raise ValueError("active hybrid replicas cannot replace assigned data with placeholders")
        if payload.replica_rank != domain.local_replica_rank or payload.replica_world_size != domain.replica_world_size:
            raise ValueError("hybrid gradient model lane does not match")
        partition = self._elastic_batch_partition
        if partition is not None:
            _, total, counts = partition
            if payload.sample_count != counts.get(payload.replica_id) or payload.global_sample_count != total:
                raise ValueError("hybrid gradient sample count does not match partition")
        identity = (payload.replica_id, payload.replica_rank, payload.step,
                    payload.state_version, payload.membership_epoch)
        with self._hybrid_gradient_condition:
            if identity in self._elastic_seen_payloads:
                raise ValueError("duplicate hybrid gradient payload")
            self._elastic_seen_payloads.add(identity)
            self._pending_hybrid_gradients.append(payload)
            self._hybrid_gradient_condition.notify_all()

    def set_elastic_training_step(self, step: int, active_hybrid_workers=None, *, state_version=None) -> None:
        self._elastic_training_step = int(step)
        self._elastic_expected_state_version = int(
            self.optimizer_revision if state_version is None else state_version
        )
        if active_hybrid_workers is not None:
            self._elastic_step_hybrid_workers = tuple(str(w) for w in active_hybrid_workers)
        self._elastic_seen_payloads = {key for key in self._elastic_seen_payloads if key[2] >= step - 1}

    def set_elastic_batch_partition(self, local_sample_count, global_sample_count, hybrid_sample_counts):
        if local_sample_count < 0 or global_sample_count <= 0 or local_sample_count > global_sample_count:
            raise ValueError("invalid fixed global batch partition")
        self._elastic_batch_partition = (int(local_sample_count), int(global_sample_count), dict(hybrid_sample_counts))

    def _elastic_core_loss_scale(self):
        partition = self._elastic_batch_partition
        if partition is None:
            return 1.0
        local_count, total_count, _ = partition
        # MCore finalizes a MEAN across core DP first. Weight before that
        # operation, then remove its duplicate copies in the elastic SUM.
        world = max(1, self.get_data_parallel_world_size())
        return local_count * world / total_count

    def set_elastic_active_gradient_timeout(self, timeout_s: float) -> None:
        self._elastic_active_gradient_timeout_s = max(0.0, float(timeout_s))

    def set_elastic_gradient_update_callback(self, callback) -> None:
        self._elastic_gradient_update_callback = callback

    def _model_main_gradients(self) -> list[torch.Tensor]:
        gradients = []
        for model_chunk in self.model:
            for param in model_chunk.parameters():
                grad = getattr(param, "main_grad", None)
                if grad is not None:
                    gradients.append(grad)
        return gradients

    def prepare_elastic_gradient_communication(self) -> int:
        """Prepare each real NCCL bucket group once before Hybrid activation."""
        if not dist.is_available() or not dist.is_initialized() or not torch.cuda.is_available():
            return 0
        device = torch.device(self._device())
        if device.type != "cuda":
            return 0
        warmed = getattr(self, "_hybrid_gradient_communication_groups", [])
        self._hybrid_gradient_communication_groups = warmed
        groups = []
        for model in self.model:
            buckets = list(getattr(model, "bucket_groups", ()))
            buckets += list(getattr(model, "expert_parallel_bucket_groups", ()))
            for bucket in buckets:
                group = (bucket.intra_distributed_optimizer_instance_group
                         if bucket.ddp_config.use_distributed_optimizer
                         else bucket.data_parallel_group)
                if group is None:
                    raise ValueError("Hybrid gradient bucket has no explicit process group")
                if any(group is known for known in groups):
                    continue
                if str(dist.get_backend(group)).lower() == "nccl":
                    groups.append(group)
        pending = [group for group in groups if not any(group is known for known in warmed)]
        if not pending:
            return 0
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
            scalar = torch.zeros((), dtype=torch.float32, device=device)
            try:
                for group in pending:
                    dist.all_reduce(scalar, group=group, async_op=False)
                    torch.cuda.synchronize(device)
                    # Cache only completed collectives, including singleton DP.
                    warmed.append(group)
            finally:
                del scalar
        return len(pending)

    def compute_elastic_gradient_payload(
        self, trajectories: list[dict[str, Any]], *, worker_id: str,
        target_core_id: str, step: int, state_version: int, membership_epoch: int,
        global_sample_count: int = 0,
    ) -> GradientPayload:
        return self._accumulate_elastic_gradient(
            (trajectories,), max(len(trajectories), 1), worker_id=worker_id,
            target_core_id=target_core_id, step=step, state_version=state_version,
            membership_epoch=membership_epoch, global_sample_count=global_sample_count,
            normalized_by_global_batch=False,
        )

    def compute_elastic_grouped_gradient_payload(
        self, groups: Iterable[list[dict[str, Any]]], *, worker_id: str,
        target_core_id: str, step: int, state_version: int, membership_epoch: int,
        global_sample_count: int,
    ) -> GradientPayload:
        """Accumulate granted groups against the same installed weights until closure."""
        return self._accumulate_elastic_gradient(
            groups, global_sample_count, worker_id=worker_id, target_core_id=target_core_id,
            step=step, state_version=state_version, membership_epoch=membership_epoch,
            global_sample_count=global_sample_count, normalized_by_global_batch=True,
        )

    def _accumulate_elastic_gradient(
        self, groups, denominator, *, worker_id, target_core_id, step, state_version,
        membership_epoch, global_sample_count, normalized_by_global_batch,
    ) -> GradientPayload:
        from megatron.core.distributed import finalize_model_grads

        if int(state_version) != self.optimizer_revision:
            raise ValueError("hybrid task optimizer revision does not match installed state")
        self._zero_grad()
        self._set_train_mode(True)
        local_stats = []
        sample_count = 0
        for group in groups:
            if is_decoupled(self):
                validate_anchor_rows(group, state_version)
            for micro_batch in self._iter_micro_batches(group):
                count = len(micro_batch["trajectories"])
                loss, stats = self._loss(micro_batch, self._forward(micro_batch))
                scaled_loss = loss * (count / denominator)
                if self.optimizer is not None:
                    scaled_loss = self.optimizer.scale_loss(scaled_loss)
                scaled_loss.backward()
                del loss, scaled_loss
                local_stats.append(stats)
            sample_count += len(group)
        finalize_model_grads(self.model)
        grads = self._model_main_gradients()
        if getattr(self, "elastic_gradients_on_device", False):
            # The Hybrid owns these buffers until the transport and merge ACK
            # finish. Its next task may then reset them in place.
            tensors = tuple(grad.detach() for grad in grads)
        else:
            tensors = tuple(grad.detach().cpu() for grad in grads)
        return GradientPayload(
            replica_id=worker_id, target_core_id=target_core_id,
            tensors=tensors,
            replica_rank=int(os.environ.get("RANK", "0")),
            replica_world_size=int(os.environ.get("WORLD_SIZE", "1")),
            step=int(step), state_version=int(state_version), membership_epoch=int(membership_epoch),
            sample_count=sample_count, global_sample_count=int(global_sample_count),
            normalized_by_global_batch=normalized_by_global_batch,
            stats=self._merge_stats(local_stats),
        )

    def apply_elastic_gradient_update(self, tensors: tuple[torch.Tensor, ...], *, state_version: int) -> None:
        local = self._model_main_gradients()
        if len(local) != len(tensors):
            raise ValueError(f"Hybrid update tensor count mismatch: {len(tensors)} != {len(local)}")
        for dst, src in zip(local, tensors):
            dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
        cache_released = False
        if not getattr(self, "_hybrid_optimizer_cuda_cache_released", False) and torch.cuda.is_available():
            device = next((grad.device for grad in local if grad.device.type == "cuda"), None)
            if device is not None:
                # Return unused cached blocks to external CUDA allocators
                # before this Hybrid's first optimizer update.
                with torch.cuda.device(device):
                    torch.cuda.empty_cache()
                cache_released = True
        ok, _norm, _zeros = self.optimizer.step()
        if not ok:
            raise FloatingPointError("Hybrid Megatron optimizer rejected the update")
        if cache_released:
            self._hybrid_optimizer_cuda_cache_released = True
        self.optimizer_revision = int(state_version)

    @staticmethod
    def _clone_cpu_state(value):
        if isinstance(value, torch.Tensor):
            return value.detach().to(device="cpu", copy=True)
        if isinstance(value, dict):
            return {key: MegatronCoreTrainEngine._clone_cpu_state(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            items = [MegatronCoreTrainEngine._clone_cpu_state(item) for item in value]
            return tuple(items) if isinstance(value, tuple) else items
        return copy.deepcopy(value)

    @classmethod
    def _distributed_state_is_complete(cls, dist_state: Any) -> bool:
        if dist_state is None:
            return True
        kind = dist_state.get("kind")
        if kind == "dp_zero":
            return dist_state.get("state") is not None
        if kind == "chain":
            return all(cls._distributed_state_is_complete(c) for c in dist_state.get("children", ()))
        return True

    def _raw_elastic_state_references(self) -> dict[str, Any]:
        """Collect tensor references without synchronous CPU copy for overlapped DMA staging."""
        if self.optimizer is not None and hasattr(self.optimizer, "finish_param_sync"):
            for index in range(len(self.model)):
                self.optimizer.finish_param_sync(index)
        optimizer = self.optimizer.state_dict()
        # MCore DistributedOptimizer deliberately omits DP-zero parameter and
        # Adam shards from state_dict; include its actual DP-zero state too.
        distributed_state = self._capture_optimizer_parameter_state(self.optimizer)
        return {
            "format_version": 1,
            "snapshot_id": uuid.uuid4().hex,
            "model": [chunk.state_dict() for chunk in self.model],
            "optimizer": optimizer,
            "distributed_optimizer": distributed_state,
            "has_distributed_optimizer": distributed_state is not None,
            "optimizer_revision": int(self.optimizer_revision),
            "version": int(self.current_version),
            "parallel_state": self.get_parallel_state(),
        }

    def capture_elastic_state(self):
        """Clone current parameters, optimizer master parameters and Adam state."""
        self.wait_pending_elastic_state_snapshot()
        self._synchronize_optimizer_parameters()
        raw = self._raw_elastic_state_references()
        return {
            "format_version": raw["format_version"],
            "snapshot_id": raw["snapshot_id"],
            "model": self._clone_cpu_state(raw["model"]),
            "optimizer": self._clone_cpu_state(raw["optimizer"]),
            "distributed_optimizer": self._clone_cpu_state(raw["distributed_optimizer"]),
            "has_distributed_optimizer": raw["has_distributed_optimizer"],
            "optimizer_revision": raw["optimizer_revision"],
            "version": raw["version"],
            "parallel_state": raw["parallel_state"],
        }

    @classmethod
    def _capture_optimizer_parameter_state(cls, optimizer):
        chained = getattr(optimizer, "chained_optimizers", None)
        if chained is not None:
            return {"kind": "chain", "children": [cls._capture_optimizer_parameter_state(child) for child in chained]}
        if hasattr(optimizer, "get_parameter_state_dp_zero"):
            if getattr(optimizer, "data_parallel_group_gloo", None) is None:
                raise RuntimeError("live EHP optimizer state requires its initialized DP Gloo group")
            return {"kind": "dp_zero", "state": optimizer.get_parameter_state_dp_zero()}
        return None

    @classmethod
    def _restore_optimizer_parameter_state(cls, optimizer, payload):
        if payload is None:
            return
        if payload["kind"] == "chain":
            children = getattr(optimizer, "chained_optimizers", ())
            if len(children) != len(payload["children"]):
                raise ValueError("live EHP optimizer chain count mismatch")
            for child, state in zip(children, payload["children"]):
                cls._restore_optimizer_parameter_state(child, state)
        elif payload["kind"] == "dp_zero":
            if not hasattr(optimizer, "load_parameter_state_from_dp_zero"):
                raise RuntimeError("optimizer cannot restore DP-zero Adam/master state")
            group = getattr(optimizer, "data_parallel_group_gloo", None)
            if payload["state"] is None and (group is None or group.rank() == 0):
                raise ValueError("live EHP snapshot lacks the master parameters and Adam state on its receiving DP root")
            optimizer.load_parameter_state_from_dp_zero(payload["state"])
        else:
            raise ValueError("unknown live EHP optimizer parameter state format")

    def _synchronize_optimizer_parameters(self):
        if self.optimizer is not None and hasattr(self.optimizer, "finish_param_sync"):
            for index in range(len(self.model)):
                self.optimizer.finish_param_sync(index)
        dev = torch.device(self._device())
        if dev.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(dev)

    def restore_elastic_state(self, payload):
        weights_only = payload.get("state_kind") == "weights"
        if weights_only != getattr(self, "gradient_only", False):
            raise ValueError("live EHP snapshot kind differs from its worker mode")
        if payload.get("format_version") != 1 or (not weights_only and "optimizer" not in payload):
            raise ValueError("live EHP snapshot is missing optimizer state")
        if weights_only:
            if int(payload["optimizer_revision"]) < self.optimizer_revision:
                raise ValueError("cannot install an older Hybrid model revision")
            parallel = self.get_parallel_state()
            if any(parallel[dimension] != payload["parallel_state"][dimension]
                   for dimension in ("train_tp", "train_pp", "train_cp", "train_ep")):
                raise ValueError("live EHP model shard has a different model-parallel shape")
        if len(payload["model"]) != len(self.model):
            raise ValueError("live EHP model chunk count mismatch")
        for chunk, state in zip(self.model, payload["model"]):
            chunk.load_state_dict(state, strict=True)
        if not weights_only:
            from RL_Framework.engine.optimizer_state import optimizer_state_load_context
            # Keep MCore's real optimizer step visible while restoring master/Adam tensors.
            with optimizer_state_load_context(self.optimizer):
                self.optimizer.load_state_dict(payload["optimizer"])
                parameter_state = payload.get("distributed_optimizer")
                if payload.get("has_distributed_optimizer", parameter_state is not None):
                    self._restore_optimizer_parameter_state(self.optimizer, parameter_state)
            bound_default_torch_adam_memory(self.optimizer,
                release_main_gradients=(getattr(self, 'use_distributed_optimizer', False)
                    and not getattr(self, 'grad_reduce_in_fp32', False)
                    and not getattr(self, 'optimizer_cpu_offload', False)))
        self.optimizer_revision = int(payload["optimizer_revision"])
        self.current_version = int(payload["version"])
        self._synchronize_optimizer_parameters()
        receipt = {"acknowledged": True, "snapshot_id": payload["snapshot_id"],
                   "state_version": self.optimizer_revision,
                   "optimizer_revision": self.optimizer_revision}
        if weights_only:
            receipt["state_kind"] = "weights"
        self._elastic_state_receipt = receipt
        return receipt

    def configure_elastic_state_transfer(
        self,
        *,
        transport: str | bool = "auto",
        rdma_device: str = "auto",
        rdma_ib_port: int = 1,
        rdma_gid_index: int = 0,
        per_step_async_snapshot: bool = True,
        max_retained: int = 2,
        receipt_dir: str | Path | None = None,
        advertised_host: str | None = None,
    ) -> None:
        self._state_transfer_transport = transport
        self._state_transfer_rdma_config = {
            "rdma_device": str(rdma_device or "auto"),
            "rdma_ib_port": int(rdma_ib_port),
            "rdma_gid_index": int(rdma_gid_index),
        }
        if advertised_host:
            self._state_transfer_advertised_host = str(advertised_host)
        self._per_step_async_snapshot_enabled = bool(per_step_async_snapshot)
        self._per_step_snapshot_max_retained = max(1, int(max_retained))
        self._per_step_snapshot_receipt_dir = Path(receipt_dir) if receipt_dir else None

    def _ensure_elastic_state_server(self):
        from RL_Framework.infra.elastic.state_transfer import LiveStateServer

        if self._elastic_state_server is None:
            rdma_cfg = getattr(self, "_state_transfer_rdma_config", {}) or {}
            self._elastic_state_server = LiveStateServer(
                advertised_host=getattr(self, "_state_transfer_advertised_host", None),
                transport=getattr(self, "_state_transfer_transport", "auto"),
                rdma_device=str(rdma_cfg.get("rdma_device", "auto")),
                rdma_ib_port=int(rdma_cfg.get("rdma_ib_port", 1)),
                rdma_gid_index=int(rdma_cfg.get("rdma_gid_index", 0)),
            )
        return self._elastic_state_server

    def _ensure_async_snapshot_manager(self):
        from RL_Framework.infra.elastic.state_transfer import AsyncSnapshotManager

        server = self._ensure_elastic_state_server()
        if getattr(self, "_elastic_async_snapshot_mgr", None) is None:
            self._elastic_async_snapshot_mgr = AsyncSnapshotManager(
                server,
                max_retained=int(getattr(self, "_per_step_snapshot_max_retained", 2)),
            )
        return self._elastic_async_snapshot_mgr

    def wait_pending_elastic_state_snapshot(self) -> None:
        mgr = getattr(self, "_elastic_async_snapshot_mgr", None)
        if mgr is not None:
            mgr.wait_pending()

    def has_complete_elastic_state_snapshot(self, version: int) -> bool:
        flags = getattr(self, "_elastic_snapshot_complete_flags", {})
        return bool(flags.get(int(version), True))

    def _write_per_step_snapshot_receipt(self, revision: int, uri: str, complete: bool) -> None:
        receipt_dir = getattr(self, "_per_step_snapshot_receipt_dir", None)
        if receipt_dir is None:
            return
        receipt_dir.mkdir(parents=True, exist_ok=True)
        path = receipt_dir / f"rev_{int(revision)}_rank_{int(self.rank)}.json"
        tmp = path.with_suffix(f".tmp.{os.getpid()}")
        record = {
            "rank": int(self.rank),
            "optimizer_revision": int(revision),
            "snapshot_uri": str(uri),
            "has_complete_state": bool(complete),
            "lane": self.get_elastic_lane_state(),
        }
        tmp.write_text(json.dumps(record, sort_keys=True), encoding="utf-8")
        tmp.replace(path)

    def _reset_elastic_snapshots_on_topology_change(self, signature) -> None:
        if getattr(self, "_elastic_snapshot_topology", signature) != signature:
            for previous in list(self._elastic_snapshot_urls):
                if isinstance(previous, tuple) and len(previous) == 2 and previous[1] == "weights":
                    self.release_elastic_state_snapshot(previous[0], weights_only=True)
                else:
                    self.release_elastic_state_snapshot(previous)
            self._native_weight_snapshots.clear()
            self._native_source_id = None
            self._elastic_snapshot_urls.clear()
        self._elastic_snapshot_topology = signature

    def capture_elastic_state_snapshot_async(self) -> int:
        """Asynchronously overlap GPU->CPU host-memory snapshot capture at step end."""
        with getattr(self, "_elastic_model_lock", nullcontext()):
            mgr = self._ensure_async_snapshot_manager()
            revision = int(self.optimizer_revision)
            signature = tuple(sorted((key, repr(value)) for key, value in self.get_parallel_state().items()))
            self._reset_elastic_snapshots_on_topology_change(signature)

            complete_holder = {"complete": True}

            def _supply_raw_state() -> dict[str, Any]:
                raw = self._raw_elastic_state_references()
                complete_holder["complete"] = self._distributed_state_is_complete(
                    raw.get("distributed_optimizer")
                )
                return raw

            uri = mgr.capture_step_async(revision, _supply_raw_state)
            self._elastic_snapshot_urls[revision] = uri
            if not hasattr(self, "_elastic_snapshot_complete_flags"):
                self._elastic_snapshot_complete_flags = {}
            self._elastic_snapshot_complete_flags[revision] = bool(complete_holder["complete"])
            self._write_per_step_snapshot_receipt(revision, uri, bool(complete_holder["complete"]))
            return revision

    def capture_elastic_state_snapshot(self, worker_id, target_core_id, *, weights_only=False):
        del worker_id, target_core_id
        with getattr(self, "_elastic_model_lock", nullcontext()):
            revision = int(self.optimizer_revision)
            parallel = self.get_parallel_state()
            signature = tuple(sorted((key, repr(value)) for key, value in parallel.items()))
            self._reset_elastic_snapshots_on_topology_change(signature)
            key = (revision, "weights") if weights_only else revision
            if weights_only:
                if key not in self._elastic_snapshot_urls:
                    from RL_Framework.infra.elastic.native_nccl import capture_lane
                    self._elastic_snapshot_urls[key] = capture_lane(self, revision, parallel)
                return revision

            server = self._ensure_elastic_state_server()
            mgr = getattr(self, "_elastic_async_snapshot_mgr", None)
            if mgr is not None:
                existing_uri = mgr.get_uri(revision)
                if existing_uri is not None:
                    mgr.pin_revision(revision)
                    self._elastic_snapshot_urls[revision] = existing_uri
                    return revision
            if revision not in self._elastic_snapshot_urls or not server.has_snapshot(self._elastic_snapshot_urls[revision]):
                payload = self.capture_elastic_state()
                if not hasattr(self, "_elastic_snapshot_complete_flags"):
                    self._elastic_snapshot_complete_flags = {}
                self._elastic_snapshot_complete_flags[revision] = self._distributed_state_is_complete(
                    payload.get("distributed_optimizer")
                )
                self._elastic_snapshot_urls[revision] = server.publish(payload)
            elif mgr is not None:
                mgr.pin_revision(revision)
            return revision

    def get_elastic_state_snapshot_path(self, version, *, weights_only=False):
        key = (int(version), "weights") if weights_only else int(version)
        if not weights_only:
            mgr = getattr(self, "_elastic_async_snapshot_mgr", None)
            if mgr is not None:
                async_uri = mgr.get_uri(int(version))
                if async_uri is not None:
                    self._elastic_snapshot_urls[int(version)] = async_uri
        try:
            return self._elastic_snapshot_urls[key]
        except KeyError as exc:
            raise RuntimeError(f"live EHP state revision {version} has not been captured") from exc

    def release_elastic_state_snapshot(self, version, *, weights_only=False):
        key = (int(version), "weights") if weights_only else int(version)
        if not weights_only:
            mgr = getattr(self, "_elastic_async_snapshot_mgr", None)
            if mgr is not None:
                mgr.release_revision(int(version))
            if hasattr(self, "_elastic_snapshot_complete_flags"):
                self._elastic_snapshot_complete_flags.pop(int(version), None)
        uri = self._elastic_snapshot_urls.pop(key, None)
        if uri is not None:
            if str(uri).startswith("ehp-nccl://"):
                self._native_weight_snapshots.pop(uri, None)
            elif self._elastic_state_server is not None:
                self._elastic_state_server.release(uri)

    def load_elastic_state_snapshot(self, snapshot_path, *, target_core_id=None, replica_rank=None):
        from RL_Framework.infra.elastic.state_transfer import (
            get_last_receive_stats,
            receive_live_state,
            receive_live_state_load_balanced,
        )

        uri = snapshot_path
        manifest = None
        lane = int(os.environ.get("RANK", "0")) if replica_rank is None else int(replica_rank)
        rdma_cfg = getattr(self, "_state_transfer_rdma_config", {}) or {}
        transport_pref = getattr(self, "_state_transfer_transport", "auto")
        if not str(snapshot_path).startswith("ehp://"):
            manifest = json.loads(Path(snapshot_path).read_text(encoding="utf-8"))
            if manifest.get("format") != "libra-ehp-lanes-v1":
                raise ValueError("invalid live EHP lane manifest")
            if target_core_id is None:
                raise ValueError("target core identity is required for a live EHP lane manifest")
            uri = manifest["lanes"][str(target_core_id)][str(lane)]
            if getattr(self, "gradient_only", False) and int(manifest["optimizer_revision"]) < self.optimizer_revision:
                raise ValueError("cannot install an older Hybrid model revision")
        if str(uri).startswith("ehp-nccl://"):
            from RL_Framework.infra.elastic.native_nccl import receive_native_snapshot

            return receive_native_snapshot(self, snapshot_path, target_core_id, lane, uri, manifest)
        if manifest is not None:
            donor_pool = list((manifest.get("donor_pool") or {}).get(str(lane), ()))
            if donor_pool:
                payload, actual_donor_uri = receive_live_state_load_balanced(
                    donor_pool,
                    preferred_uri=uri,
                    probe_live_load=False,
                    transport=transport_pref,
                    rdma_device=str(rdma_cfg.get("rdma_device", "auto")),
                    rdma_ib_port=int(rdma_cfg.get("rdma_ib_port", 1)),
                    rdma_gid_index=int(rdma_cfg.get("rdma_gid_index", 0)),
                )
            else:
                payload = receive_live_state(
                    uri,
                    transport=transport_pref,
                    rdma_device=str(rdma_cfg.get("rdma_device", "auto")),
                    rdma_ib_port=int(rdma_cfg.get("rdma_ib_port", 1)),
                    rdma_gid_index=int(rdma_cfg.get("rdma_gid_index", 0)),
                )
                actual_donor_uri = str(uri)
        else:
            payload = receive_live_state(
                uri,
                transport=transport_pref,
                rdma_device=str(rdma_cfg.get("rdma_device", "auto")),
                rdma_ib_port=int(rdma_cfg.get("rdma_ib_port", 1)),
                rdma_gid_index=int(rdma_cfg.get("rdma_gid_index", 0)),
            )
            actual_donor_uri = str(uri)
        if manifest is not None:
            if int(payload["optimizer_revision"]) != int(manifest["optimizer_revision"]):
                raise ValueError("live EHP manifest revision does not match transferred state")
            if payload.get("state_kind", "full") != manifest.get("state_kind", "full"):
                raise ValueError("live EHP manifest kind does not match transferred state")
        receipt = self.restore_elastic_state(payload)
        xfer_stats = get_last_receive_stats()
        if xfer_stats.get("transport_mode"):
            receipt["state_transport"] = str(xfer_stats["transport_mode"])
        if manifest is not None:
            receipt["lane_snapshot_id"] = receipt["snapshot_id"]
            receipt["snapshot_id"] = manifest["snapshot_id"]
            receipt["target_core_id"] = str(target_core_id)
            receipt["source_uri"] = str(uri)
            receipt["actual_donor_uri"] = str(actual_donor_uri)
        return receipt

    def _iter_micro_batches(self, trajectories: list[dict[str, Any]]):
        for start in range(0, len(trajectories), self.micro_batch_size):
            rows = trajectories[start : start + self.micro_batch_size]
            yield self._pad_micro_batch(rows)

    def _iter_recompute_micro_batches(self, trajectories: list[dict[str, Any]]):
        for start in range(0, len(trajectories), self.recompute_micro_batch_size):
            rows = trajectories[start : start + self.recompute_micro_batch_size]
            yield self._pad_micro_batch(rows, require_anchor=False)

    def _pad_micro_batch(
        self,
        trajectories: list[dict[str, Any]],
        *, require_anchor: bool = True,
    ) -> dict[str, Any]:
        device = self._device()
        max_length = max(int(item["input_ids"].shape[-1]) for item in trajectories)
        batch_size = len(trajectories)
        input_ids = torch.full(
            (batch_size, max_length),
            int(self.tokenizer.pad_token_id),
            dtype=torch.long,
            device=device,
        )
        decoupled = is_decoupled(self)
        old_logprobs = (torch.zeros((batch_size, max_length), dtype=torch.float32, device=device)
                        if require_anchor else None)
        behavior_logprobs = torch.zeros_like(old_logprobs) if require_anchor and decoupled else None
        loss_mask = torch.zeros((batch_size, max_length), dtype=torch.float32, device=device)
        rewards = torch.zeros(batch_size, dtype=torch.float32, device=device)
        advantages = torch.zeros_like(rewards)
        for index, trajectory in enumerate(trajectories):
            length = int(trajectory["input_ids"].shape[-1])
            input_ids[index, :length] = trajectory["input_ids"][0].to(device)
            if require_anchor:
                if decoupled:
                    _validate_probability(trajectory, "logprobs", contents=False)
                    _validate_probability(trajectory, "behavior_logprobs", contents=False)
                values = trajectory["logprobs"].detach()
                old_logprobs[index, :values.shape[1]] = values[0].to(device)
                if decoupled:
                    values = trajectory["behavior_logprobs"].detach()
                    behavior_logprobs[index, :values.shape[1]] = values[0].to(device)
            loss_mask[index, :length] = trajectory["loss_mask"][0].to(device)
            rewards[index] = trajectory["rewards"].reshape(-1)[0].to(device)
            advantages[index] = trajectory.get(
                "advantages",
                trajectory["rewards"],
            ).reshape(-1)[0].to(device)
        result = {
            "input_ids": input_ids,
            "loss_mask": loss_mask,
            "rewards": rewards,
            "advantages": advantages,
            "trajectories": trajectories,
        }
        if require_anchor:
            result["old_logprobs"] = old_logprobs
            if decoupled:
                result["behavior_logprobs"] = behavior_logprobs
        return result

    def _forward(self, micro_batch: dict[str, Any]) -> torch.Tensor:
        if getattr(self, "gradient_only", False) and not getattr(self, "_elastic_state_receipt", None):
            raise RuntimeError("gradient-only Hybrid must install model weights before its first forward")
        micro_batch = self._pad_micro_batch_for_sequence_parallel(micro_batch)
        input_ids = micro_batch["input_ids"]
        position_ids = torch.arange(
            input_ids.shape[1],
            device=input_ids.device,
            dtype=torch.long,
        ).unsqueeze(0).expand_as(input_ids)
        logits = self.model[0](
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=None,
            labels=None,
        )
        if logits.shape[0] == input_ids.shape[1] and logits.shape[1] == input_ids.shape[0]:
            logits = logits.transpose(0, 1).contiguous()
        return logits

    def _action_log_probs(
        self,
        logits: torch.Tensor,
        input_ids: torch.Tensor,
        action_positions: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        local_logits = logits[:, :-1, :]
        targets = input_ids[:, 1:]
        if action_positions is not None:
            local_logits = local_logits[action_positions]
            targets = targets[action_positions]
        if self.train_tp_size == 1:
            return torch.gather(
                F.log_softmax(local_logits.float(), dim=-1),
                dim=-1,
                index=targets.unsqueeze(-1),
            ).squeeze(-1)

        parallel_state = self._parallel_state()
        tp_group = parallel_state.get_tensor_model_parallel_group()
        local_max = local_logits.max(dim=-1).values.detach()
        dist.all_reduce(local_max, op=dist.ReduceOp.MAX, group=tp_group)
        shifted = local_logits.float() - local_max.unsqueeze(-1)
        denominator = torch.exp(shifted).sum(dim=-1)
        local_vocab = local_logits.shape[-1]
        vocab_start = (
            parallel_state.get_tensor_model_parallel_rank() * local_vocab
        )
        vocab_end = vocab_start + local_vocab
        local_mask = (targets >= vocab_start) & (targets < vocab_end)
        local_targets = (targets - vocab_start).masked_fill(~local_mask, 0)
        selected = torch.gather(
            local_logits.float(),
            -1,
            local_targets.unsqueeze(-1),
        ).squeeze(-1)
        selected = selected.masked_fill(~local_mask, 0.0)
        # Each rank differentiates the same full-vocabulary logprob. Only the
        # forward values are reduced; backward is local to each vocab shard.
        with torch.no_grad():
            dist.all_reduce(denominator, op=dist.ReduceOp.SUM, group=tp_group)
            dist.all_reduce(selected, op=dist.ReduceOp.SUM, group=tp_group)
        return selected - local_max - torch.log(denominator)

    def _loss(
        self,
        micro_batch: dict[str, Any],
        logits: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        loss_mask = micro_batch["loss_mask"][:, 1:]
        action_positions = loss_mask.nonzero(as_tuple=True)
        action_rows = action_positions[0]
        current = self._action_log_probs(logits, micro_batch["input_ids"], action_positions)
        anchor = micro_batch["old_logprobs"].detach()[:, 1:][action_positions]
        advantages = micro_batch["advantages"][action_rows]
        action_counts = loss_mask.sum(dim=-1).clamp_min(1.0)[action_rows]
        decoupled = is_decoupled(self)
        if decoupled:
            behavior = micro_batch["behavior_logprobs"].detach()[:, 1:][action_positions]
            weights = torch.exp(anchor - behavior)
        else:
            weights = loss_mask[action_positions]
        return self._loss_from_actions(
            current, anchor, advantages, weights, action_counts, micro_batch["rewards"],
        )

    def _loss_from_actions(self, current, anchor, advantages, weights, action_counts, rewards):
        log_ratio = current - anchor
        ratio = torch.exp(log_ratio.clamp(min=-20.0, max=20.0))
        clipped = ratio.clamp(1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon)
        weights_per_trajectory = weights / action_counts
        sample_count = rewards.numel()
        pg_per_action = torch.maximum(-advantages * ratio, -advantages * clipped)
        kl_per_action = (ratio - 1.0) - log_ratio
        pg = (weights_per_trajectory * pg_per_action).sum() / sample_count
        kl = (weights_per_trajectory * kl_per_action).sum() / sample_count
        loss = pg + self.kl_coef * kl
        if is_decoupled(self):
            checks = torch.stack((torch.isfinite(current).all() & (current <= 1e-6).all(),
                torch.isfinite(weights).all() & (weights > 0).all(), torch.isfinite(loss)))
            # One combined host read before backward; no diagnostic reductions.
            for valid, message in zip(checks.tolist(), (
                    "Active current logprobs must be finite and nonpositive",
                    "Raw anchor/behavior importance ratios overflowed or underflowed",
                    "Decoupled PPO loss is nonfinite")):
                if not valid:
                    raise FloatingPointError(message)
        return loss, dict(loss=loss.detach(), pg_loss=pg.detach(), kl=kl.detach(),
            reward_sum=rewards.sum().detach(),
            n_samples=float(sample_count), n_updates=1.0)

    def _reduce_stats(self, stats: dict[str, float], *, with_context_parallel=True) -> dict[str, float]:
        updates = float(stats["n_updates"])
        samples = float(stats["n_samples"])
        values = torch.tensor(
            [
                stats["loss"] * samples,
                stats["pg_loss"] * samples,
                stats["kl"] * samples,
                stats["reward_sum"],
                stats["n_samples"],
                updates,
                stats.get("grad_norm", 0.0) * updates,
            ],
            # Training statistics do not require double precision; float32 is
            # supported by NCCL and avoids unnecessary conversion overhead.
            dtype=torch.float32,
            device=self._device(),
        )
        group = self._parallel_state().get_data_parallel_group(
            with_context_parallel=with_context_parallel
        )
        dist.all_reduce(values, op=dist.ReduceOp.SUM, group=group)
        global_updates = values[5].clamp(min=1.0)
        global_samples = values[4].clamp(min=1.0)
        result = dict(zip(
            ("loss", "pg_loss", "kl", "reward_sum", "n_samples", "n_updates", "reward_mean", "grad_norm"),
            torch.stack((values[0] / global_samples, values[1] / global_samples,
                values[2] / global_samples, values[3], values[4], values[5],
                values[3] / global_samples, values[6] / global_updates)).tolist(),
        ))
        return result

    @staticmethod
    def _merge_stats(stats: list[dict[str, float]]) -> dict[str, float]:
        stats = [dict(item) for item in stats]
        pending = [(index, key, value) for index, item in enumerate(stats)
                   for key, value in item.items() if isinstance(value, torch.Tensor)]
        if pending:
            values = torch.stack([value.detach().float() for _, _, value in pending]).cpu().tolist()
            for (index, key, _), value in zip(pending, values):
                stats[index][key] = value
        if not stats:
            return {
                "loss": 0.0,
                "pg_loss": 0.0,
                "kl": 0.0,
                "reward_sum": 0.0,
                "reward_mean": 0.0,
                "n_samples": 0.0,
                "n_updates": 0.0,
            }
        updates = sum(float(item.get("n_updates", 1.0)) for item in stats)
        samples = sum(float(item.get("n_samples", 0.0)) for item in stats)
        reward_sum = sum(float(item.get("reward_sum", 0.0)) for item in stats)
        result = {
            "loss": sum(
                float(item["loss"]) * float(item.get("n_samples", 0.0))
                for item in stats
            ) / max(samples, 1.0),
            "pg_loss": sum(
                float(item["pg_loss"]) * float(item.get("n_samples", 0.0))
                for item in stats
            ) / max(samples, 1.0),
            "kl": sum(
                float(item["kl"]) * float(item.get("n_samples", 0.0))
                for item in stats
            ) / max(samples, 1.0),
            "reward_sum": reward_sum,
            "reward_mean": reward_sum / max(samples, 1.0),
            "n_samples": samples,
            "n_updates": updates,
            "grad_norm": sum(
                float(item.get("grad_norm", 0.0))
                * float(item.get("n_updates", 1.0))
                for item in stats
            ) / max(updates, 1.0),
        }
        return result

    def _zero_grad(self) -> None:
        for model_chunk in self.model:
            model_chunk.zero_grad_buffer()
        if self.optimizer is not None:
            self.optimizer.zero_grad()

    def _set_train_mode(self, enabled: bool) -> None:
        for model_chunk in self.model:
            model_chunk.train(enabled)

    def _materialize_elastic_core_gradients(self):
        """Restore full bucket gradients after MCore distributed-optimizer RS.

        MCore 0.14 only synchronizes the local shard of each grad bucket when
        using DistributedOptimizer. Hybrid exchange is per model lane, so its
        payload must see all finalized parameter gradients, not stale remote
        shards that remain in the bucket after reduce-scatter.
        """
        if not getattr(self, "use_distributed_optimizer", False):
            return
        if not dist.is_available() or not dist.is_initialized():
            return
        for model in self.model:
            groups = list(getattr(model, "bucket_groups", ()))
            groups += list(getattr(model, "expert_parallel_bucket_groups", ()))
            for bucket_group in groups:
                group = bucket_group.intra_distributed_optimizer_instance_group
                world = dist.get_world_size(group)
                if world <= 1:
                    continue
                rank = dist.get_rank(group)
                for bucket in bucket_group.buckets:
                    flat = bucket.grad_data.view(-1)
                    if flat.numel() % world:
                        raise ValueError("distributed optimizer grad bucket is not evenly sharded")
                    width = flat.numel() // world
                    # The output aliases the original RS input; clone only the
                    # finalized local shard before gathering back into it.
                    local = flat[rank * width:(rank + 1) * width].clone()
                    dist.all_gather_into_tensor(flat, local, group=group)

    def _apply_elastic_inter_replica_gradients(self) -> list[dict[str, float]]:
        partition = getattr(self, "_elastic_batch_partition", None)
        if not (getattr(self, "elastic_gradient_delivery_only", False) and partition):
            return self._merge_elastic_gradients()
        if not partition[2]:
            # MCore already finalized the entire sample-weighted batch.
            return []
        # Every Core enters reduce-scatter materialization before independently
        # waiting for its assigned Hybrid lanes, including Cores with no delivery.
        self._materialize_elastic_core_gradients()
        buffers = self._model_main_gradients()
        receipts = []
        try:
            stats = self._merge_elastic_gradients(receipts, buffers=buffers)
            error = ""
        except Exception as exc:
            stats, error = [], f"{type(exc).__name__}: {exc}"
        # The supported TP lanes have independent incoming sockets. Each lane
        # must finish its merge before any worker receives delivery confirmation.
        if dist.is_available() and dist.is_initialized():
            errors = [None] * dist.get_world_size()
            dist.all_gather_object(errors, error)
            error = next((item for item in errors if item), "")
        if error:
            raise RuntimeError(f"Hybrid gradient delivery failed: {error}")
        if len(self.elastic_gradient_domain.core_replica_ids) > 1:
            self.elastic_gradient_domain.exchange_core_buffers(buffers, weighted=True)
        for receipt in receipts:
            self._elastic_gradient_update_callback(receipt)
        return stats

    def _merge_elastic_gradients(self, delivery_receipts=None, *, buffers=None) -> list[dict[str, float]]:
        pending = getattr(self, "_pending_hybrid_gradients", [])
        expected = set(getattr(self, "_elastic_step_hybrid_workers", ()))
        if self.elastic_gradient_domain is None and not pending and not expected:
            return []
        if self.elastic_gradient_domain is None:
            with self._hybrid_gradient_condition:
                self._pending_hybrid_gradients.clear()
            return []
        deadline = (time.monotonic() + self._elastic_active_gradient_timeout_s
                    if self._elastic_active_gradient_timeout_s > 0 else None)
        with self._hybrid_gradient_condition:
            while expected:
                present = {
                    p.replica_id for p in self._pending_hybrid_gradients
                    if p.replica_id in expected
                    and p.step == self._elastic_training_step
                    and p.state_version == self._elastic_expected_state_version
                }
                missing = expected - present
                if not missing:
                    break
                remaining = deadline - time.monotonic() if deadline is not None else None
                if remaining is not None and remaining <= 0:
                    raise TimeoutError(
                        "timed out waiting for active hybrid gradients: "
                        f"step={self._elastic_training_step}, missing={sorted(missing)}"
                    )
                self._hybrid_gradient_condition.wait(timeout=min(remaining, 0.1) if remaining is not None else 0.1)
            pending = list(self._pending_hybrid_gradients)
        if delivery_receipts is not None:
            if {payload.replica_id for payload in pending} != expected:
                raise RuntimeError("received Hybrid gradients differ from the assigned lanes")
            if any(payload.transfer is not None for payload in pending):
                # Every Core lane services the same order of paired transfers.
                pending.sort(key=lambda payload: payload.replica_id)
        if buffers is None:
            self._materialize_elastic_core_gradients()
            buffers = self._model_main_gradients()
        if not buffers:
            if delivery_receipts is not None:
                raise RuntimeError("assigned Core lane has no gradient buffers")
            with self._hybrid_gradient_condition:
                self._pending_hybrid_gradients.clear()
            return []

        core_id = f"dp{self.get_data_parallel_rank()}"
        partition = self._elastic_batch_partition
        weighted = partition is not None
        world = len(self.elastic_gradient_domain.core_replica_ids)
        # finalize_model_grads has already averaged the weighted core sum
        # across DP. Each lane holds the same core contribution, so divide by
        # DP before the second SUM, while adding each hybrid exactly once.
        local = tuple(grad.detach() for grad in buffers)
        if weighted and world > 1:
            for grad in local:
                grad.div_(world)
        hybrid_stats = []
        reduced = self.elastic_gradient_domain.reduce_core_gradients(
            core_gradients={core_id: local}, hybrid_payloads=pending,
            core_sample_counts={core_id: partition[1]} if weighted else None,
            global_sample_count=partition[1] if weighted else 0,
            step=self._elastic_training_step,
            state_version=self._elastic_expected_state_version,
            in_place=True,
            accepted_hybrid_stats=hybrid_stats,
            defer_core_exchange=delivery_receipts is not None,
            required_hybrid_ids=expected if delivery_receipts is not None else None,
        )
        if delivery_receipts is not None:
            delivery_receipts.extend(GradientUpdate(p.replica_id, (), p.step, p.state_version, p.membership_epoch)
                                     for p in pending)
        elif self._elastic_gradient_update_callback is not None:
            # The callback can queue this update for asynchronous serialization.
            # Optimizer clipping and the next zero_grad may mutate main_grad as
            # soon as it returns. Preserve an owned CPU snapshot, rather than
            # restoring a full-model FP32 duplicate on the GPU.
            update_tensors = None
            for payload in pending:
                if payload.replica_id in expected:
                    if update_tensors is None:
                        update_tensors = tuple(
                            tensor.detach().to(device="cpu", copy=True)
                            for tensor in reduced[core_id]
                        )
                    self._elastic_gradient_update_callback(
                        GradientUpdate(
                            replica_id=payload.replica_id,
                            tensors=update_tensors,
                            step=payload.step,
                            state_version=self._elastic_expected_state_version + 1,
                            membership_epoch=payload.membership_epoch,
                        )
                    )
        with self._hybrid_gradient_condition:
            self._pending_hybrid_gradients.clear()
        return hybrid_stats

    @staticmethod
    def _parallel_state():
        from megatron.core import parallel_state

        return parallel_state

    def _prepare_accelerator(self) -> None:
        """Validate and select the CUDA device before importing MCore."""
        if not torch.cuda.is_available():
            raise RuntimeError("Megatron-Core requires CUDA, but CUDA is unavailable")
        set_device(self.local_rank, "cuda")

    def _device(self) -> torch.device | str:
        return torch.device(f"cuda:{self.local_rank}")

"""Runtime executor for Global Resource Planner decisions."""

from __future__ import annotations

import os
import json
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from RL_Framework.config import AsyncRLConfig
from RL_Framework.infra.cost_model.global_resource_planner import (
    CoreRuntimeCapabilities,
    GlobalResourcePlan,
    GlobalResourcePlanner,
    PlannerDecision,
)
from RL_Framework.infra.elastic.pipeline_slack import (
    PendingTier2Rebuild,
    PipelineSlackDetector,
    SlackWindowObservation,
    Tier2SlackRebuildController,
)

from RL_Framework.infra.elastic.weight_refresh import (
    gradient_only_workers, held_processes, needs_refresh, owned_receipt, pending_install,
    refresh_held_weights,
)

if TYPE_CHECKING:  # pragma: no cover
    from RL_Framework.infra.elastic.hybrid_pool import ElasticHybridPool


@dataclass
class ManagedRolloutProcess:
    """Subprocess owned by the runtime elastic executor."""

    instance_id: str
    command: str
    pid: int
    gpus: list[int]
    port: int
    host: str = "127.0.0.1"
    tp: int = 1
    adopted: bool = False
    log_path: str = ""


@dataclass
class ManagedHybridWorkerProcess:
    """Hybrid training worker process owned by the runtime executor."""

    worker_id: str
    target_core_id: str
    command: str
    pid: int
    snapshot_path: str
    host: str = ""
    gpus: list[int] = field(default_factory=list)
    replica_id: str = ""
    replica_rank: int = 0
    replica_world_size: int = 1
    run_id: str = ""
    generation: int = 0
    launch_owner: str = ""


@dataclass
class RuntimeReconfigurationResult:
    """Outcome of applying one planner decision at runtime."""

    applied: bool
    reason: str
    deferred: bool = False
    actions: list[str] = field(default_factory=list)
    started_processes: list[ManagedRolloutProcess] = field(default_factory=list)
    stopped_processes: list[ManagedRolloutProcess] = field(default_factory=list)
    started_hybrid_workers: list[ManagedHybridWorkerProcess] = field(default_factory=list)
    training_actions: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    slack_accounting: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "applied": self.applied,
            "reason": self.reason,
            "actions": list(self.actions),
            "started_processes": [vars(p) for p in self.started_processes],
            "stopped_processes": [vars(p) for p in self.stopped_processes],
            "started_hybrid_workers": [vars(p) for p in self.started_hybrid_workers],
            "training_actions": list(self.training_actions),
            "errors": list(self.errors),
        }
        if self.deferred:
            out["deferred"] = True
        if self.slack_accounting:
            out["slack_accounting"] = dict(self.slack_accounting)
        return out


@dataclass(frozen=True)
class PreparedRuntimeTransaction:
    """Immutable eligibility snapshot for one runtime boundary decision."""

    decision: PlannerDecision
    result: RuntimeReconfigurationResult
    should_execute: bool
    reason: str
    candidate_plan: GlobalResourcePlan | None
    effective_planner_signal: Any | None
    current_train_gpus: int
    rollout_runtime_enabled: bool
    strategy: str
    cluster_swap_enabled: bool
    drain_before_reconfigure: bool
    should_pause_dispatcher: bool
    drain_required: bool
    coord_id: str
    resource_reconfiguration: bool = True


class RuntimeElasticExecutor:
    """Apply planner decisions to rollout and elastic training control planes."""

    _TRAIN_DISTRIBUTED_ENV_KEYS = (
        "RANK",
        "WORLD_SIZE",
        "LOCAL_RANK",
        "LOCAL_WORLD_SIZE",
        "GROUP_RANK",
        "ROLE_RANK",
        "ROLE_WORLD_SIZE",
        "MASTER_ADDR",
        "MASTER_PORT",
        "TORCHELASTIC_ERROR_FILE",
        "TORCHELASTIC_MAX_RESTARTS",
        "TORCHELASTIC_RESTART_COUNT",
        "TORCHELASTIC_RUN_ID",
        "TORCHELASTIC_USE_AGENT_STORE",
    )

    @staticmethod
    def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
        """Persist a small control-plane record without exposing partial JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp")
        temporary.write_text(
            json.dumps(payload, sort_keys=True, separators=(",", ":")),
            encoding="utf-8",
        )
        os.replace(temporary, path)

    def __init__(
        self,
        *,
        config: AsyncRLConfig,
        planner: GlobalResourcePlanner,
        train_engine: Any | None = None,
        rollout_engine: Any | None = None,
        dispatcher: Any | None = None,
        elastic_pool: "ElasticHybridPool | None" = None,
        membership_run_id: str | None = None,
    ):
        self.config = config
        self.planner = planner
        self.train_engine = train_engine
        self.rollout_engine = rollout_engine
        self.dispatcher = dispatcher
        self.elastic_pool = elastic_pool
        self._processes: dict[str, subprocess.Popen] = {}
        self._process_meta: dict[str, ManagedRolloutProcess] = {}
        self._hybrid_worker_processes: dict[str, subprocess.Popen] = {}
        self._hybrid_worker_meta: dict[str, ManagedHybridWorkerProcess] = {}
        self._hybrid_launch_threads: list[threading.Thread] = []
        self._pending_hybrid_joins: dict[str, Any] = {}
        self._pending_hybrid_join_started_at: dict[str, float] = {}
        self._pending_hybrid_join_lock = threading.RLock()
        self._active_elastic_signal: dict[str, Any] | None = None
        self.gradient_server = None
        self.membership_run_id = membership_run_id or uuid.uuid4().hex
        self._membership_publication_lock = threading.Lock()
        self._lifecycle_lock = threading.RLock()
        self._closing = threading.Event()
        self._closed = False
        self.runtime_run_id = ""
        self._peer_drain_request_coord_id = ""
        self._peer_drain_completed_coord_id = ""
        self._pending_activation_lock = threading.Lock()
        self._pending_activations: dict[str, dict[str, Any]] = {}
        self._snapshot_manifests: dict[int, str] = {}
        self._snapshot_cleanup_requested = False
        self._retired_hybrid_joins: list[Any] = []
        self._snapshot_stop_pending: set[str] = set()
        self._hybrid_join_contexts: dict[str, dict[str, Any]] = {}
        self._hybrid_task_contexts: dict[tuple[str, str, int], Path] = {}
        self._leased_rollout_processes: dict[str, ManagedRolloutProcess] = {}
        self.trainer = None
        self._in_step_loan = None
        self._reserved_loan_routes = None
        self._rollout_return_grants = {}
        self._lent_rollout: dict[str, Any] | None = None
        self._rollout_loan_rollback: dict[str, Any] | None = None
        self._rollout_lending_resume_pending = False
        self._rollout_engine_reconfigured = False
        self._cluster_swap_training_slots: dict[str, Any] = {}
        self._active_runtime_coord_id: str = ""
        self._prewarmed_rollout_to_stop: list[ManagedRolloutProcess] = []
        self._blue_green_old_processes: list[ManagedRolloutProcess] = []
        planner_cfg = getattr(config, "global_resource_planner", None)
        self.slack_detector = PipelineSlackDetector(
            min_slack_window_s=float(getattr(planner_cfg, "tier2_min_slack_window_s", 2.0)),
            slack_absorption_ratio=float(getattr(planner_cfg, "tier2_slack_absorption_ratio", 0.5)),
            estimated_rebuild_cost_s=float(getattr(planner_cfg, "tier2_estimated_rebuild_cost_s", 10.0)),
            live_stall_threshold_s=float(getattr(planner_cfg, "tier2_live_stall_threshold_s", 0.20)),
        )
        self.tier2_slack_controller = Tier2SlackRebuildController()
        self._active_slack_observation: SlackWindowObservation | None = None
        self._core_parallelism_rebuilt_in_tx: bool = False

    def _hybrid_context(self, replica_id: str) -> dict[str, Any]:
        context = dict(getattr(self, "_hybrid_join_contexts", {}).get(replica_id, {}))
        meta = self._hybrid_worker_meta.get(replica_id)
        if meta is None:
            meta = next((item for item in self._hybrid_worker_meta.values()
                         if item.replica_id == replica_id), None)
        if meta is not None:
            for key in ("run_id", "generation", "launch_owner"):
                if getattr(meta, key, None):
                    context[key] = getattr(meta, key)
        return context

    def _begin_hybrid_launch(self, replica_id):
        run_id = os.environ.get("LIBRA_HYBRID_RUN_ID") or self.membership_run_id
        join = getattr(getattr(self.elastic_pool, "_activation_context", None), "join", None)
        generation = int(join[1]) if join is not None else 0
        context = dict(run_id=run_id, generation=generation,
                       launch_owner=uuid.uuid4().hex)
        self._hybrid_join_contexts[replica_id] = context
        return context

    def _set_hybrid_launch_identity(self, meta, context):
        for key in ("run_id", "generation", "launch_owner"):
            setattr(meta, key, context[key])

    def _hybrid_identity_command(self, command, context):
        variables = {
            "LIBRA_HYBRID_RUN_ID": context["run_id"],
            "LIBRA_HYBRID_GENERATION": str(context["generation"]),
            "LIBRA_HYBRID_LAUNCH_OWNER": context["launch_owner"],
        }
        return "env " + " ".join(shlex.quote(f"{key}={value}")
                                   for key, value in variables.items()) + " bash -c " + shlex.quote(command)

    def hybrid_task_identity(self, replica_id):
        with self._lifecycle_lock:
            return self._hybrid_context(replica_id)

    def record_hybrid_task_assignment(self, replica_id, data, task_path):
        key = (replica_id, str(data.get("launch_owner", "")), int(data["step"]))
        with self._lifecycle_lock:
            self._hybrid_task_contexts[key] = Path(task_path)

    def forget_hybrid_task_assignment(self, replica_id, data):
        key = (replica_id, str(data.get("launch_owner", "")), int(data["step"]))
        with self._lifecycle_lock:
            self._hybrid_task_contexts.pop(key, None)

    def _track_retired_hybrid_join(self, replica_id, handle):
        if handle.done() and hasattr(handle, "result"):
            from concurrent.futures import CancelledError
            from RL_Framework.infra.elastic.hybrid_pool import JoinCancelledError
            try:
                handle.result(timeout=0)
            except (CancelledError, JoinCancelledError):
                pass
            except Exception as exc:
                print(f"[RuntimeElasticExecutor] hybrid_replica_join_failed:{replica_id}:{exc}", flush=True)
        handle.cancel()
        if not any(item is handle for item in self._retired_hybrid_joins):
            self._retired_hybrid_joins.append(handle)
        self._snapshot_stop_pending.update(getattr(handle, "member_worker_ids", (replica_id,)))
        self._snapshot_cleanup_requested = True

    @contextmanager
    def _hybrid_resource_guard(self, handle=None):
        """Commit managed side effects atomically with shutdown/cancellation.

        Preparation and readiness waits stay outside this gate. Once close has
        acquired it, no callback can launch, register or update worker metadata.
        """
        from RL_Framework.infra.elastic.hybrid_pool import JoinCancelledError

        with self._lifecycle_lock:
            if self._closing.is_set():
                raise JoinCancelledError("runtime executor is closing")
            guard = self.elastic_pool.activation_guard(handle) if self.elastic_pool is not None else nullcontext()
            with guard:
                yield

    def prepare_transaction(self, decision: PlannerDecision) -> PreparedRuntimeTransaction:
        """Freeze runtime eligibility without launching, stopping, or waiting."""
        planner_cfg = self.config.global_resource_planner
        plan = decision.candidate_plan
        signal = getattr(decision, "elastic_hybrid_signal", None)
        resource_permission = getattr(decision, "resource_should_reconfigure", None)
        resource_reconfiguration = (
            bool(decision.should_reconfigure)
            if resource_permission is None else bool(resource_permission)
        )
        if not resource_reconfiguration:
            # EHP changes membership within the existing allocation. Its demand
            # signal does not authorize installing a rejected GRP candidate.
            plan = getattr(decision, "current_plan", None)
        should_execute = bool(decision.should_reconfigure and plan is not None)
        reason = str(decision.reason)
        loan = getattr(self, "_in_step_loan", None)
        intent = self._active_elastic_signal or {}
        if (loan is not None and getattr(self, "_lent_rollout", None)
                and intent.get("action") == "release" and intent.get("step", -1) >= loan.step):
            # Exit/wake was already selected for this grant. Finish that same
            # operation even if a retry observes zero remaining Hybrid workers.
            plan = decision.current_plan
            signal = intent
            resource_reconfiguration = False
            should_execute = plan is not None
            reason = "resume_in_step_return"
        current_train_gpus = int(self.config.train_gpus)
        capabilities = CoreRuntimeCapabilities.from_engine(
            self.train_engine,
            planner_cfg=planner_cfg,
        )
        if should_execute and resource_reconfiguration and capabilities is not None:
            rejection = capabilities.incompatibility(plan)
            if rejection:
                # Fence stale/manual decisions before publishing a peer drain,
                # pausing generation or closing live gradient servers.
                plan = getattr(decision, "current_plan", None)
                resource_reconfiguration = False
                should_execute = bool(plan is not None and signal is not None and signal.should_adjust)
                reason = "runtime_candidate_rejected:" + rejection
        if self.has_pending_boundary_work() and not should_execute:
            # Cleanup uses the same all-Core transaction as activation, even
            # when the planner has no resource change to apply.
            plan = getattr(decision, "current_plan", None)
            if plan is not None:
                should_execute = True
                resource_reconfiguration = False
                reason = "pending_hybrid_boundary_work"
        core_rebuild_needed = bool(
            should_execute
            and resource_reconfiguration
            and plan is not None
            and self._needs_core_parallel_rebuild(plan)
        )
        rollout_unchanged = bool(
            plan is not None and self._rollout_layout_unchanged(plan)
        )
        pure_core_parallel_rebuild = bool(core_rebuild_needed and rollout_unchanged)
        rollout_runtime_enabled = bool(
            planner_cfg.apply_to_runtime
            or planner_cfg.runtime_manage_rollout_processes
        )
        strategy = planner_cfg.runtime_rollout_reconfigure_strategy
        cluster_swap_enabled = self._cluster_swap_enabled(strategy) and not pure_core_parallel_rebuild
        drain_before_reconfigure = bool(
            resource_reconfiguration
            and planner_cfg.runtime_drain_before_reconfigure
            and not pure_core_parallel_rebuild
        )
        should_pause_dispatcher = (
            resource_reconfiguration
            and not pure_core_parallel_rebuild
            and not (cluster_swap_enabled and not drain_before_reconfigure)
        )

        if should_execute and not planner_cfg.runtime_dynamic_reconfiguration_enabled:
            should_execute = False
            reason = "runtime_dynamic_reconfiguration_disabled"

        collective_publication = (
            resource_reconfiguration
            and rollout_runtime_enabled
            and not pure_core_parallel_rebuild
            and getattr(self, "trainer", None) is not None
        )
        coordinate_ranks = getattr(planner_cfg, "runtime_coordinate_reconfiguration_ranks", True)
        if (should_execute and (collective_publication or core_rebuild_needed) and not coordinate_ranks
                and capabilities is not None and capabilities.world_size > 1):
            should_execute = False
            signal = None
            reason = "runtime_candidate_rejected:collective_publication_requires_rank_coordination"

        if (
            should_execute
            and resource_reconfiguration
            and plan is not None
            and planner_cfg.runtime_manage_rollout_processes
        ):
            # Metadata adoption is part of the eligibility snapshot. It does not
            # launch, stop, wait for, or reconfigure any worker.
            self._adopt_existing_rollout_processes()
            if self._runtime_plan_already_applied(
                plan,
                current_train_gpus=current_train_gpus,
            ):
                should_execute = False
                reason = "runtime_plan_already_applied"

        drain_required = bool(
            should_execute
            and (
                drain_before_reconfigure
                or collective_publication
                or core_rebuild_needed
                or not resource_reconfiguration
            )
            and coordinate_ranks
            and int(os.environ.get("WORLD_SIZE", "1") or "1") > 1
            and int(os.environ.get("RANK", "0") or "0") == 0
        )
        coord_id = uuid.uuid4().hex if should_execute else ""
        result = RuntimeReconfigurationResult(applied=False, reason=reason)
        return PreparedRuntimeTransaction(
            decision=decision,
            result=result,
            should_execute=should_execute,
            reason=reason,
            candidate_plan=plan,
            effective_planner_signal=signal,
            current_train_gpus=current_train_gpus,
            rollout_runtime_enabled=rollout_runtime_enabled,
            strategy=strategy,
            cluster_swap_enabled=cluster_swap_enabled,
            drain_before_reconfigure=drain_before_reconfigure,
            should_pause_dispatcher=should_pause_dispatcher,
            drain_required=drain_required,
            coord_id=coord_id,
            resource_reconfiguration=resource_reconfiguration,
        )

    def execute(
        self,
        decision: PlannerDecision,
        *,
        before_execute: Callable[[str, bool], None] | None = None,
        request_published: Callable[[str], None] | None = None,
    ) -> RuntimeReconfigurationResult:
        """Compatibility entry point for callers without boundary orchestration."""
        prepared = self.prepare_transaction(decision)
        try:
            if prepared.should_execute:
                self._active_runtime_coord_id = prepared.coord_id
                if prepared.drain_required:
                    self.publish_peer_rank_drain_request(prepared)
                    if request_published is not None:
                        request_published(prepared.coord_id)
                if before_execute is not None:
                    before_execute(prepared.coord_id, prepared.drain_required)
                if prepared.drain_required:
                    self.wait_for_peer_rank_drain(prepared)
        except Exception as exc:
            self.abort_prepared_transaction(prepared, exc)
            raise
        return self.execute_prepared(prepared)

    def abort_prepared_transaction(
        self,
        prepared: PreparedRuntimeTransaction,
        error: BaseException,
    ) -> None:
        if prepared.should_execute and prepared.candidate_plan is not None:
            self._write_peer_rank_reconfiguration_state(
                prepared.candidate_plan,
                phase="aborted",
                coord_id=prepared.coord_id,
                error=str(error),
                resource_reconfiguration=prepared.resource_reconfiguration,
            )

    def execute_prepared(
        self,
        prepared: PreparedRuntimeTransaction,
    ) -> RuntimeReconfigurationResult:
        """Perform maintenance and execute one previously frozen transaction."""
        self._active_runtime_coord_id = prepared.coord_id
        self._runtime_transaction_started = prepared.should_execute
        try:
            return self._execute_prepared(prepared)
        except Exception as exc:
            self.abort_prepared_transaction(prepared, exc)
            raise

    def _execute_prepared(
        self,
        prepared: PreparedRuntimeTransaction,
    ) -> RuntimeReconfigurationResult:
        decision = prepared.decision
        result = prepared.result
        self._reconcile_pending_hybrid_joins(result)
        self.accept_planner_signal(
            prepared.effective_planner_signal,
            result=result,
        )
        if prepared.should_execute:
            self._release_unused_core_snapshots_at_boundary()
        if not prepared.should_execute or prepared.candidate_plan is None:
            return result

        plan = prepared.candidate_plan
        planner_cfg = self.config.global_resource_planner
        if not prepared.resource_reconfiguration:
            return self._execute_membership_only(prepared)
        waterlevel = gradient_only_workers(self.config)
        if self._lent_rollout and not waterlevel:
            self._release_all_hybrid_workers(reason="resource_repartition", result=result)
            from RL_Framework.infra.elastic.rollout_lending import return_rollout
            result.started_processes.extend(return_rollout(self))
        rollout_runtime_enabled = prepared.rollout_runtime_enabled
        current_train_gpus = prepared.current_train_gpus
        strategy = prepared.strategy
        cluster_swap_enabled = prepared.cluster_swap_enabled
        drain_before_reconfigure = prepared.drain_before_reconfigure
        should_pause_dispatcher = prepared.should_pause_dispatcher
        config_applied = False
        prewarmed_rollout = False
        prewarmed_stopped: list[ManagedRolloutProcess] = []
        prewarmed_started: list[ManagedRolloutProcess] = []
        coordinated_peers = bool(
            prepared.drain_required
            and self._peer_drain_completed_coord_id == prepared.coord_id
        )
        core_rebuild_needed = self._needs_core_parallel_rebuild(plan)
        rollout_unchanged = self._rollout_layout_unchanged(plan)
        pure_core_parallel_rebuild = bool(core_rebuild_needed and rollout_unchanged)
        if (
            planner_cfg.runtime_manage_rollout_processes
            and strategy == "prewarm"
            and not cluster_swap_enabled
            and not pure_core_parallel_rebuild
        ):
            self._adopt_existing_rollout_processes()
            self._apply_plan_to_runtime_config(plan)
            config_applied = True
            result.actions.append("apply_config")
            capacity_issue = self._prewarm_capacity_issue(
                self._desired_rollout_processes(plan), self.config.heterogeneous_rollout)
            if capacity_issue:
                fallback_strategy = planner_cfg.runtime_prewarm_no_spare_fallback_strategy
                result.actions.append(
                    f"prewarm_unavailable:{capacity_issue}:fallback_{fallback_strategy}"
                )
                strategy = fallback_strategy
            else:
                prewarmed_stopped, prewarmed_started = (
                    self._prewarm_rollout_processes(plan)
                )
                prewarmed_rollout = True
                result.actions.append("prewarm_rollout_processes")

        if (
            cluster_swap_enabled
            and planner_cfg.runtime_manage_rollout_processes
            and not config_applied
        ):
            self._adopt_existing_rollout_processes()
            self._apply_plan_to_runtime_config(plan)
            config_applied = True
            result.actions.append("apply_config")
            self._write_rollout_manifest(plan, phase="planned")

        if (
            cluster_swap_enabled
            and config_applied
            and not coordinated_peers
            and planner_cfg.runtime_coordinate_reconfiguration_ranks
        ):
            self._coordinate_peer_rank_drain(plan, result)
            coordinated_peers = True

        if (
            planner_cfg.runtime_reconfigure_training
            and not planner_cfg.runtime_training_pool_plan_only
            and self._hybrid_training_prewarm_enabled
            and not cluster_swap_enabled
        ):
            self._ensure_elastic_pool()
            result.training_actions.extend(
                self._prewarm_hybrid_training_workers(
                    current_train_gpus,
                    plan,
                    desired_hybrid_workers=self._desired_hybrid_workers(
                        current_train_gpus,
                        plan,
                    ),
                )
            )

        paused = False
        if (
            should_pause_dispatcher
            and self.dispatcher is not None
            and hasattr(self.dispatcher, "pause")
        ):
            self.dispatcher.pause()
            paused = True
            result.actions.append("dispatcher_pause")
            if (
                not coordinated_peers
                and planner_cfg.runtime_manage_rollout_processes
                and config_applied
            ):
                self._coordinate_peer_rank_drain(plan, result)
                coordinated_peers = True
            if drain_before_reconfigure:
                if hasattr(self.dispatcher, "wait_until_idle"):
                    self.dispatcher.wait_until_idle(
                        timeout=float(planner_cfg.runtime_drain_timeout_s)
                    )
                    result.actions.append("dispatcher_drain")
        if (
            drain_before_reconfigure
            and self.rollout_engine is not None
            and hasattr(self.rollout_engine, "wait_until_idle")
        ):
            self.rollout_engine.wait_until_idle(
                timeout=float(planner_cfg.runtime_drain_timeout_s)
            )
            result.actions.append("rollout_engine_drain")

        rebuild_started_wall = time.perf_counter()
        self._core_parallelism_rebuilt_in_tx = False
        try:
            if planner_cfg.runtime_manage_rollout_processes and not pure_core_parallel_rebuild:
                self._adopt_existing_rollout_processes()

            if core_rebuild_needed:
                self._release_all_hybrid_workers(reason="tier2_core_pool_rebuild", result=result)
                if not coordinated_peers:
                    self._coordinate_peer_rank_drain(plan, result)
                    coordinated_peers = True
                self._execute_core_parallelism_rebuild(plan, result)
                self._core_parallelism_rebuilt_in_tx = True

            cluster_swap_applied = False
            if cluster_swap_enabled:
                print(
                    "[RuntimeElasticExecutor] cluster_swap_execute_begin "
                    f"current_train_gpus={current_train_gpus} "
                    f"target_train_gpus={int(planner_cfg.runtime_training_pool_target_gpus or int(plan.train_gpus))} "
                    f"rollout_tp={plan.rollout_tp_list}",
                    flush=True,
                )
                if not config_applied:
                    self._apply_plan_to_runtime_config(plan)
                    config_applied = True
                    result.actions.append("apply_config")
                    self._write_rollout_manifest(plan, phase="planned")
                if not coordinated_peers:
                    self._coordinate_peer_rank_drain(plan, result)
                    coordinated_peers = True
                self._cluster_swap_rollout_training_pools(
                    current_train_gpus,
                    plan,
                    result,
                )
                cluster_swap_applied = True
                print(
                    "[RuntimeElasticExecutor] cluster_swap_execute_complete "
                    f"actions={','.join(result.actions)} "
                    f"training_actions={','.join(result.training_actions) or 'none'}",
                    flush=True,
                )

            if (
                not cluster_swap_applied
                and not self._core_parallelism_rebuilt_in_tx
                and planner_cfg.runtime_reconfigure_training
                and not self._hybrid_worker_launch_enabled
            ):
                if planner_cfg.runtime_training_pool_plan_only:
                    result.training_actions.extend(
                        self._plan_training_pool_reconfiguration(
                            current_train_gpus,
                            plan,
                        )
                    )
                else:
                    self._ensure_elastic_pool()
                    result.training_actions.extend(
                    self._reconfigure_training_pool(current_train_gpus, plan, result)
                    )

            if (
                not prewarmed_rollout
                and not config_applied
                and (rollout_runtime_enabled or self._core_parallelism_rebuilt_in_tx)
            ):
                self._apply_plan_to_runtime_config(plan)
                result.actions.append("apply_config")
            elif not prewarmed_rollout and not config_applied:
                # The planner decision may still drive the Elastic Hybrid Pool,
                # but externally managed rollout endpoints must remain exactly
                # as launched.  Mutating the config here makes the trainer
                # rebind to planned-yet-nonexistent ports even though
                # apply_to_runtime is explicitly disabled.
                result.actions.append("preserve_external_rollout_config")

            self._write_rollout_manifest(plan, phase="planned")
            if not coordinated_peers:
                self._coordinate_peer_rank_drain(plan, result)

            rollout_reconfigured = bool(
                (cluster_swap_applied and self._rollout_engine_reconfigured)
                or pure_core_parallel_rebuild
            )
            if prewarmed_rollout:
                stopped, started = self._finish_prewarmed_rollout_cutover(plan)
                rollout_reconfigured = True
                result.stopped_processes.extend(prewarmed_stopped + stopped)
                result.started_processes.extend(prewarmed_started + started)
                result.actions.append("reconfigure_rollout_processes:prewarm")
            elif (
                not cluster_swap_applied
                and not pure_core_parallel_rebuild
                and planner_cfg.runtime_manage_rollout_processes
            ):
                stopped, started = self._reconfigure_rollout_processes(
                    plan,
                    strategy_override=strategy,
                )
                rollout_reconfigured = bool(self._rollout_engine_reconfigured)
                result.stopped_processes.extend(stopped)
                result.started_processes.extend(started)
                result.actions.append(f"reconfigure_rollout_processes:{strategy}")

            if (
                not rollout_reconfigured
                and not cluster_swap_applied
                and planner_cfg.apply_to_runtime
                and self.rollout_engine is not None
                and hasattr(self.rollout_engine, "reconfigure_from_plan")
            ):
                self._reconfigure_rollout_engine(
                    plan,
                    wait_ready=bool(planner_cfg.runtime_manage_rollout_processes),
                )
                result.actions.append("reconfigure_rollout_engine")
                if planner_cfg.runtime_manage_rollout_processes:
                    result.actions.append("wait_rollout_ready")

            if self.trainer is not None and rollout_runtime_enabled and not pure_core_parallel_rebuild:
                # Recreated services start from the HF checkpoint. Publish the
                # current optimizer state before any client can route work.
                self._publish_current_rollout_weights()
            if waterlevel and self._lent_rollout:
                self._finish_pending_activations()
                refresh_held_weights(self)
            if (not waterlevel and not cluster_swap_applied and self._hybrid_worker_launch_enabled
                    and planner_cfg.runtime_reconfigure_training
                    and not planner_cfg.runtime_training_pool_plan_only):
                from RL_Framework.infra.elastic.rollout_lending import lend_rollout
                from RL_Framework.infra.elastic.rollout_lifecycle import apply_availability, unavailable_rollouts
                self._ensure_elastic_pool()
                desired = self._desired_hybrid_workers(int(self.config.train_gpus), plan)
                if desired:
                    self._cluster_swap_training_slots = lend_rollout(self, desired)
                result.training_actions.extend(self._reconfigure_training_pool(int(self.config.train_gpus), plan, result))
                if self.trainer is not None:
                    apply_availability(self.trainer, unavailable_rollouts(self))
            self._release_unused_core_snapshots_at_boundary()
            self._write_rollout_manifest(plan, phase="applied")
            self._write_peer_rank_reconfiguration_state(plan, phase="applied")

            rebuild_elapsed_s = time.perf_counter() - rebuild_started_wall
            slack_obs = self._active_slack_observation
            if slack_obs is None and isinstance(getattr(plan, "metadata", None), dict):
                raw_slack = (plan.metadata.get("tier2_slack_window") or {}).get("observation")
                if isinstance(raw_slack, dict):
                    slack_obs = SlackWindowObservation(
                        step=int(raw_slack.get("step", 0)),
                        boundary_point=str(raw_slack.get("boundary_point", "pre")),
                        pipeline_attached=bool(raw_slack.get("pipeline_attached", True)),
                        required_samples=int(raw_slack.get("required_samples", 0)),
                        ready_samples=int(raw_slack.get("ready_samples", 0)),
                        deficit_samples=int(raw_slack.get("deficit_samples", 0)),
                        awaiting_rollout_batch=bool(raw_slack.get("awaiting_rollout_batch", False)),
                        estimated_slack_s=float(raw_slack.get("estimated_slack_s", 0.0)),
                        in_slack_window=bool(raw_slack.get("in_slack_window", False)),
                        trigger_reason=str(raw_slack.get("trigger_reason", "")),
                    )
            result.slack_accounting = self.tier2_slack_controller.record_rebuild_execution(
                rebuild_elapsed_s=rebuild_elapsed_s,
                observation=slack_obs,
            )
            self._active_slack_observation = None
            result.applied = True
            return result
        except Exception as exc:
            result.errors.append(str(exc))
            raise
        finally:
            if paused and result.applied and self.dispatcher is not None and hasattr(self.dispatcher, "resume"):
                if self.trainer is not None:
                    self.trainer._resume_rollout_pipeline()
                else:
                    self.dispatcher.resume()
                result.actions.append("dispatcher_resume")

    def _try_collect_per_step_async_receipts(self, revision: int) -> list[dict[str, Any]] | None:
        from RL_Framework.infra.elastic.runtime_boundary import read_record

        receipt_dir = self._coordination_dir() / "per_step_snapshots"
        if not receipt_dir.is_dir():
            return None
        size = max(1, int(getattr(self.train_engine, "world_size", 1)))
        first_path = receipt_dir / f"rev_{revision}_rank_0.json"
        if not first_path.is_file():
            return None
        deadline = time.monotonic() + 2.0
        while True:
            receipts = []
            for rank in range(size):
                rec = read_record(receipt_dir / f"rev_{revision}_rank_{rank}.json")
                if rec.get("rank") == rank and int(rec.get("optimizer_revision", -1)) == revision and rec.get("snapshot_uri"):
                    receipts.append(rec)
            if len(receipts) == size:
                pin_mgr = getattr(self.train_engine, "_elastic_async_snapshot_mgr", None)
                if pin_mgr is not None:
                    pin_mgr.pin_revision(revision)
                return receipts
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.01)

    def _capture_core_snapshot(self) -> str:
        from RL_Framework.infra.elastic.core_reconfiguration import dispatch_core_command
        revision = int(getattr(self.train_engine, "optimizer_revision", 0))
        if revision in self._snapshot_manifests:
            return self._snapshot_manifests[revision]
        weights = gradient_only_workers(self.config)
        receipts = None if weights else self._try_collect_per_step_async_receipts(revision)
        capture_source = "per_step_async"
        if receipts is None:
            options = {"target": {"state_kind": "weights"}} if weights else {}
            receipts = dispatch_core_command(self, "capture", **options)
            capture_source = "boundary_collective"
        return self._store_core_manifest(receipts, revision, weights, capture_source=capture_source)

    def _store_core_manifest(self, receipts, revision, weights, *, capture_source: str = "boundary_collective"):
        from RL_Framework.infra.elastic.state_transfer import assign_load_balanced_donor_lanes

        lanes: dict[str, dict[str, str]] = {}
        complete_lanes_by_core: dict[str, set[str]] = {}
        for receipt in receipts:
            if int(receipt["optimizer_revision"]) != revision:
                raise RuntimeError("core snapshot ranks disagree on optimizer revision")
            lane = receipt["lane"]
            core_id = f"dp{int(lane['data_parallel_rank'])}"
            index = (int(lane.get("tensor_parallel_rank", 0))
                     + int(lane.get("context_parallel_rank", 0)) * int(self.config.train_tp_size)
                     + int(lane.get("pipeline_parallel_rank", 0)) * int(self.config.train_tp_size)
                     * int(self.config.train_cp_size))
            lanes.setdefault(core_id, {})[str(index)] = receipt["snapshot_uri"]
            if not weights:
                has_complete = receipt.get("has_complete_state")
                if has_complete is None:
                    use_dist_opt = bool(getattr(self.config, "use_distributed_optimizer", True))
                    has_complete = (not use_dist_opt) or int(lane["data_parallel_rank"]) == 0 or int(self.config.train_ep_size) > 1
                if bool(has_complete):
                    complete_lanes_by_core.setdefault(core_id, set()).add(str(index))
        width = self._elastic_replica_size_gpus()
        all_core_ids = [f"dp{i}" for i in range(int(self.config.train_dp_size))]
        expected_lane_keys = {str(i) for i in range(width)}
        if set(lanes) != set(all_core_ids) or any(set(value) != expected_lane_keys for value in lanes.values()):
            raise RuntimeError("core snapshot is missing model-parallel lanes")
        # DistributedOptimizer gathers each TP lane's complete Adam/master
        # state on its DP-zero rank. When multiple Core DP replicas hold
        # complete state (e.g., non-sharded / replicated host snapshots),
        # assign_load_balanced_donor_lanes balances Hybrid P2P transfers across
        # all complete donors so |H_i| <= ceil(N_h / N_c).
        donor_pool: dict[str, list[str]] = {}
        if not weights and int(self.config.train_ep_size) == 1:
            complete_core_ids = [
                cid for cid in all_core_ids if complete_lanes_by_core.get(cid) == expected_lane_keys
            ]
            if not complete_core_ids:
                complete_core_ids = ["dp0"]
            lanes, donor_pool = assign_load_balanced_donor_lanes(
                lanes,
                complete_core_ids=complete_core_ids,
                all_core_ids=all_core_ids,
                replica_width=width,
            )
        manifest: dict[str, Any] = {
            "format": "libra-ehp-lanes-v1",
            "optimizer_revision": revision,
            "snapshot_id": uuid.uuid4().hex,
            "capture_mode": capture_source,
            "lanes": lanes,
        }
        if not weights:
            manifest["donor_pool"] = donor_pool
        if weights:
            manifest["state_kind"] = "weights"
            if getattr(self.train_engine, "hybrid_weight_transport", "tcp") == "nccl":
                manifest["transport"] = "nccl"
        path = self._coordination_dir() / f"ehp_state_{revision}_{manifest['snapshot_id']}.json"
        self._write_json_atomic(path, manifest)
        self._snapshot_manifests[revision] = str(path)
        self._snapshot_cleanup_requested = True
        return str(path)

    def _queue_activation(self, replica_id: str, receipt: dict[str, Any]) -> dict[str, Any]:
        """Wait for Core boundary completion or cancellation after initial ACK."""
        request = {"receipt": receipt, "event": threading.Event()}
        with self._hybrid_resource_guard():
            with self._pending_activation_lock:
                self.elastic_pool.handoff_activation_to_boundary()
                self._pending_activations[replica_id] = request
        while not request["event"].wait(0.05):
            if self._closing.is_set():
                raise RuntimeError("EHP activation cancelled during cleanup")
        if "error" in request:
            raise RuntimeError(request["error"])
        return request["receipt"]

    def has_pending_activations(self) -> bool:
        with self._pending_activation_lock:
            return bool(self._pending_activations)

    def has_pending_boundary_work(self) -> bool:
        """Request a common Core boundary; never issue collectives here."""
        if self.has_pending_activations():
            return True
        loan = getattr(self, "_in_step_loan", None)
        if loan is not None and self._pending_hybrid_joins:
            return True
        if gradient_only_workers(self.config) and any(
                needs_refresh(self, meta) for meta in held_processes(self).values()):
            return True
        with self._lifecycle_lock:
            if not self._snapshot_cleanup_requested:
                return False
            with self._pending_hybrid_join_lock:
                if any(not handle.done() for handle in self._pending_hybrid_joins.values()):
                    return False
            if any(not handle.done() for handle in self._retired_hybrid_joins):
                return False
            return bool(self._snapshot_manifests or self._snapshot_stop_pending)

    def _release_unused_core_snapshots_at_boundary(self) -> None:
        """Release collectively only after every possible loader is fenced.

        Called exclusively by execute_prepared while all Core ranks follow the
        transaction. Reconciliation and loader threads only request cleanup.
        A cancelled Future may still be fetching, so removing its membership
        does not by itself prove that its snapshot is no longer in use.
        """
        with self._lifecycle_lock:
            if not self._snapshot_cleanup_requested:
                return
            self._retired_hybrid_joins = [
                handle for handle in self._retired_hybrid_joins if not handle.done()
            ]
            with self._pending_hybrid_join_lock:
                if self._pending_hybrid_joins or self._retired_hybrid_joins:
                    return
            with self._pending_activation_lock:
                if self._pending_activations or self._snapshot_stop_pending:
                    return
            if self._snapshot_manifests:
                from RL_Framework.infra.elastic.core_reconfiguration import dispatch_core_command
                revisions = dict(self._snapshot_manifests)
                weights = gradient_only_workers(self.config)
                if weights:
                    retained = {meta.weight_contract["optimizer_revision"] for meta in self._hybrid_worker_meta.values()
                                if pending_install(meta)}
                    revisions = {rev: path for rev, path in revisions.items() if rev not in retained}
                if not revisions:
                    return
                options = {"target": {"state_kind": "weights"}} if weights else {}
                dispatch_core_command(self, "release", revisions=revisions, **options)
                # Keep manifests and the request on any rank/transport error.
                # Repeating a successful local release is idempotent.
                for revision, manifest in revisions.items():
                    Path(manifest).unlink(missing_ok=True)
                    self._snapshot_manifests.pop(revision, None)
            self._snapshot_cleanup_requested = bool(self._snapshot_manifests)

    def _stop_snapshot_loader(self, worker_id, result=None, **options):
        self._snapshot_stop_pending.add(worker_id)
        self._stop_hybrid_worker_process(worker_id, result, **options)
        self._snapshot_stop_pending.discard(worker_id)

    def _finish_pending_activations(self) -> None:
        import torch
        if self._closing.is_set():
            raise RuntimeError("EHP activation cancelled during cleanup")
        with self._pending_activation_lock:
            pending = dict(self._pending_activations)
        if not pending:
            return
        revision = int(self.train_engine.optimizer_revision)
        path = self._capture_core_snapshot()
        task_dir = Path(self.config.global_resource_planner.hybrid_worker_task_dir)
        try:
            for replica_id, request in pending.items():
                if int(request["receipt"]["optimizer_revision"]) != revision:
                    task = task_dir / f"{replica_id}.install_{uuid.uuid4().hex}.pt"
                    temporary = task.with_suffix(".tmp")
                    # This file contains only an installation command and URI.
                    torch.save({"install_state": True, "snapshot_path": path,
                                **self.hybrid_task_identity(replica_id)}, temporary)
                    temporary.replace(task)
                receipt = self._wait_hybrid_worker_ready(
                    replica_id, state_version=revision,
                    replica_world_size=self._elastic_replica_size_gpus(), snapshot_path=path,
                )
                if int(self.train_engine.optimizer_revision) != revision:
                    raise RuntimeError("optimizer advanced during the activation boundary")
                request["receipt"] = receipt
                request["event"].set()
                handle = self._pending_hybrid_joins.get(replica_id)
                if handle is not None:
                    timeout = float(self.config.global_resource_planner.elastic_hybrid_join_timeout_s)
                    handle.result(timeout=timeout if timeout > 0 else None)
            self._reconcile_pending_hybrid_joins()
        except Exception as exc:
            for request in pending.values():
                request["error"] = str(exc)
                request["event"].set()
            raise
        finally:
            with self._pending_activation_lock:
                for replica_id in pending:
                    self._pending_activations.pop(replica_id, None)
        self._snapshot_cleanup_requested = True

    def _execute_membership_only(self, prepared):
        from RL_Framework.infra.elastic.rollout_lending import (
            can_expand_loan, lend_rollout, loan_replica_capacity, return_rollout,
        )
        plan, result = prepared.candidate_plan, prepared.result
        cfg = self.config.global_resource_planner
        if cfg.runtime_reconfigure_training:
            if cfg.runtime_training_pool_plan_only:
                result.training_actions.extend(self._plan_training_pool_reconfiguration(prepared.current_train_gpus, plan))
            else:
                self._ensure_elastic_pool()
                desired = self._desired_hybrid_workers(prepared.current_train_gpus, plan)
                if self._hybrid_worker_launch_enabled and desired:
                    target_ids = (self._active_elastic_signal or {}).get("loan_instance_ids") or None
                    loan = getattr(self, "_lent_rollout", None)
                    if loan and target_ids is not None:
                        old_ids = {meta.instance_id for meta in loan["engines"]}
                        owners = {meta.instance_id: meta for meta in loan["engines"]}
                        owners.update(self._process_meta)
                        instances = list(owners.values())
                        width = self._elastic_replica_size_gpus()
                        if gradient_only_workers(self.config) and set(target_ids) < old_ids:
                            released = old_ids.difference(target_ids)
                            from .rollout_lending import devices
                            physical = devices(owners[name] for name in released)
                            replicas = {replica for replica, group in loan["replica_devices"].items()
                                        if physical.intersection(group)}
                            self._release_all_hybrid_workers(reason="grp_tp4_waterlevel", result=result,
                                                             replicas=replicas)
                            result.started_processes.extend(return_rollout(self, released))
                        elif set(target_ids) != old_ids and not can_expand_loan(
                            instances, old_ids, target_ids, width
                        ):
                            if not set(target_ids).issubset(owners):
                                raise ValueError("rollout loan targets must have current physical owners")
                            targets = [owners[identity] for identity in target_ids]
                            reserve = max(0, int(cfg.elastic_hybrid_min_rollout_gpus or 0))
                            if loan_replica_capacity(instances, targets, width, reserve) * width < desired:
                                raise ValueError("rollout replacement cannot supply the requested complete replicas and reserve")
                            self._release_all_hybrid_workers(reason="physical_loan_change", result=result)
                            result.started_processes.extend(return_rollout(self))
                    self._cluster_swap_training_slots = lend_rollout(self, desired, instance_ids=target_ids)
                result.training_actions.extend(self._reconfigure_training_pool(prepared.current_train_gpus, plan, result))
                self._finish_pending_activations()
                if desired and gradient_only_workers(self.config):
                    refresh_held_weights(self)
                if self._hybrid_worker_launch_enabled and not desired:
                    result.started_processes.extend(return_rollout(self))
        from RL_Framework.infra.elastic.rollout_lifecycle import (
            apply_availability, reopen_after_publication, unavailable_rollouts,
        )
        trainer = getattr(self, "trainer", None)
        if trainer is not None:
            borrowed = set(unavailable_rollouts(self))
            pending = set(getattr(trainer, "_restored_rollouts_pending_publication", ())) - borrowed
            trainer._restored_rollouts_pending_publication = pending
            apply_availability(trainer, borrowed | pending)
            # The legacy interval sync runs before POST. A return at this
            # boundary installs the restored endpoints before another step.
            if pending and not getattr(trainer, "_bounded_rollout_production", False):
                self._publish_current_rollout_weights(instance_ids=sorted(pending))
                reopen_after_publication(trainer)
        self._release_unused_core_snapshots_at_boundary()
        self._write_peer_rank_reconfiguration_state(plan, phase="applied", resource_reconfiguration=False)
        result.actions.append("elastic_membership_only")
        result.applied = True
        return result

    def _publish_current_rollout_weights(self, instance_ids=None):
        """Publish while all core ranks are parked and admission stays closed."""
        from RL_Framework.infra.elastic.core_reconfiguration import dispatch_core_command
        targets = [{"instance_id": inst.instance_id, "tp": int(inst.tp),
                    "gpus": list(inst.gpus), "host": inst.host, "port": inst.port}
                   for inst in self.config.heterogeneous_rollout.instances]
        target = {"instances": targets}
        if gradient_only_workers(self.config):
            target["held_rollout_ids"] = [
                meta.instance_id for meta in (self._lent_rollout or {}).get("engines", ())
            ]
        if instance_ids is not None:
            wanted = set(instance_ids)
            selected = [inst for inst in targets if inst["instance_id"] in wanted]
            if {inst["instance_id"] for inst in selected} != wanted:
                raise ValueError("returned rollout publication contains unknown instances")
            target = {"instances": selected, "scope": "returned_subset"}
        dispatch_core_command(self, "publish", target=target)

    def ready_in_step_hybrids(self, step):
        loan = getattr(self, "_in_step_loan", None)
        return loan.ready(self) if loan is not None and loan.step == step else ()

    def _reconfigure_training_pool(
        self,
        current_train_gpus: int,
        plan: GlobalResourcePlan,
        result: RuntimeReconfigurationResult,
        *, in_step_replicas=0,
    ) -> list[str]:
        if self.elastic_pool is None:
            return ["training_resize_requested_without_elastic_pool"]

        actions: list[str] = []
        replica_size = self._elastic_replica_size_gpus()
        desired_replicas = (in_step_replicas or
                            self._desired_hybrid_workers(current_train_gpus, plan) // replica_size)
        core_ids, _target_core, candidates = self._training_reconfiguration_targets(
            current_train_gpus,
            plan,
        )
        snapshot = self.elastic_pool.snapshot()
        replica_snapshot = (
            self.elastic_pool.replica_snapshot()
            if hasattr(self.elastic_pool, "replica_snapshot")
            else {}
        )
        active_replica_ids = [
            replica_id
            for replica_id, members in replica_snapshot.items()
            if members
            and all(
                self._role_name(worker.role)
                in {"hybrid_training", "hybrid_joining"}
                for worker in members
            )
        ]
        active_replicas = len(active_replica_ids)
        if not replica_snapshot and replica_size == 1:
            active_replicas = sum(
                1
                for worker in snapshot.values()
                if self._role_name(worker.role)
                in {"hybrid_training", "hybrid_joining"}
            )
        delta = desired_replicas - active_replicas

        if delta > 0:
            if self._hybrid_worker_launch_enabled:
                # Only confirmed loans/cluster swaps transfer physical GPU
                # ownership. A failed loan must not fall back to live rollout
                # slots or start a snapshot/join with an empty allocation.
                by_host: dict[str, list[str]] = {}
                physical = set()
                for worker_id in candidates:
                    slot = self._cluster_swap_training_slot(worker_id)
                    gpus = slot.get("gpus", [])
                    if len(gpus) != 1:
                        continue
                    host = str(slot.get("host", ""))
                    address = (host, int(gpus[0]))
                    if address in physical:
                        continue
                    physical.add(address)
                    by_host.setdefault(host, []).append(worker_id)
                groups = [
                    group for workers in by_host.values()
                    for group in self._candidate_replica_groups(workers, replica_size)
                ]
                if groups and not in_step_replicas:
                    self._capture_core_snapshot()
            else:
                groups = self._candidate_replica_groups(candidates, replica_size)
            for offset, (replica_id, members) in enumerate(groups[:delta]):
                target_core = core_ids[(active_replicas + offset) % len(core_ids)]
                if in_step_replicas:
                    slots = [self._cluster_swap_training_slot(wid) for wid in members]
                    self._lent_rollout.setdefault("replica_devices", {})[replica_id] = {
                        (slot["host"], int(slot["gpus"][0])) for slot in slots}

                def activate_replica(
                    _replica_id: str,
                    _members: tuple[str, ...],
                    target_core_id: str,
                    state_version: int,
                ) -> dict[str, Any]:
                    slots = [self._cluster_swap_training_slot(wid) for wid in _members]
                    hosts = {str(slot.get("host", "")) for slot in slots}
                    if len(hosts) > 1:
                        raise RuntimeError(
                            "a complete DP Replica must launch as one process group "
                            f"on one host; replica={_replica_id}, hosts={sorted(hosts)}"
                        )
                    gpus = [int(gpu) for slot in slots for gpu in slot.get("gpus", [])]
                    if len(gpus) != len(_members):
                        raise RuntimeError(
                            f"Replica { _replica_id } has {len(gpus)} GPUs for {len(_members)} members"
                        )
                    snapshot_path = self._snapshot_path_for_version(state_version)
                    with self._hybrid_resource_guard():
                        context = self._begin_hybrid_launch(_replica_id)
                    worker_argv = []
                    command = self._build_hybrid_worker_command(
                        worker_argv=worker_argv, worker_id=_replica_id,
                        target_core_id=target_core_id,
                        snapshot_path=snapshot_path,
                        host=next(iter(hosts), ""),
                        gpus=gpus,
                        replica_id=_replica_id,
                        replica_rank=0,
                        replica_world_size=len(_members),
                    )
                    command = self._hybrid_identity_command(command, context)
                    with self._hybrid_resource_guard():
                        task_dir = Path(self.config.global_resource_planner.hybrid_worker_task_dir)
                        for ready in task_dir.glob(f"{_replica_id}.rank_*.ready"):
                            ready.unlink(missing_ok=True)
                        (task_dir / f"{_replica_id}.ready").unlink(missing_ok=True)
                        host = next(iter(hosts), "")
                        if self._hybrid_worker_remote_control_enabled:
                            meta = self._request_remote_hybrid_worker(
                                worker_id=_replica_id, target_core_id=target_core_id,
                                snapshot_path=snapshot_path, command=command,
                                slot={"host": host, "gpus": gpus, "worker_argv": worker_argv},
                            )
                            pid = meta.pid
                            proc = None
                        else:
                            proc = subprocess.Popen(command, shell=True, env=os.environ.copy(), start_new_session=True)
                            self._hybrid_worker_processes[_replica_id] = proc
                            pid = proc.pid
                        for rank, worker_id in enumerate(_members):
                            if proc is not None:
                                self._hybrid_worker_processes[worker_id] = proc
                            self._hybrid_worker_meta[worker_id] = ManagedHybridWorkerProcess(
                                worker_id=worker_id,
                                target_core_id=target_core_id,
                                command=command,
                                pid=pid,
                                snapshot_path=snapshot_path,
                                host=host,
                                gpus=gpus,
                                replica_id=_replica_id,
                                replica_rank=rank,
                                replica_world_size=len(_members),
                            )
                            self._set_hybrid_launch_identity(self._hybrid_worker_meta[worker_id], context)
                    receipt = self._wait_hybrid_worker_ready(
                        _replica_id, state_version=state_version,
                        replica_world_size=len(_members), snapshot_path=snapshot_path,
                        target_core_id=target_core_id,
                        timeout_s=float(self.config.global_resource_planner.elastic_hybrid_join_timeout_s),
                    )
                    if in_step_replicas:
                        return receipt
                    return self._queue_activation(_replica_id, receipt)

                with self._hybrid_resource_guard():
                    handle = self.elastic_pool.join_replica(
                        replica_id,
                        members,
                        target_core,
                        replica_activation_barrier=(
                            activate_replica if self._hybrid_worker_launch_enabled else None
                        ),
                        timeout_s=float(self.config.global_resource_planner.elastic_hybrid_join_timeout_s),
                    )
                    with self._pending_hybrid_join_lock:
                        self._pending_hybrid_joins[replica_id] = handle
                        self._pending_hybrid_join_started_at[replica_id] = time.monotonic()
                actions.append(
                    f"join_replica_submitted:{replica_id}[{','.join(members)}]"
                    f"->{target_core}:"
                    f"generation={handle.generation}"
                )
                if len(members) == 1:
                    actions.append(
                        f"join_training_submitted:{members[0]}->{target_core}:"
                        f"generation={handle.generation}"
                    )
                    # Preserve the historical singleton-worker action for
                    # control-plane consumers while replicas use the richer
                    # membership-qualified action below.
                    actions.append(f"join_training:{members[0]}->{target_core}")
                # Keep the old prefix for log consumers while making the DP
                # replica membership explicit.
                actions.append(
                    f"join_replica_training:{replica_id}[{','.join(members)}]->{target_core}"
                )
            if delta > len(groups):
                actions.append(f"join_replica_capacity_shortfall:{delta - len(groups)}")
        elif delta < 0:
            for replica_id in active_replica_ids[: abs(delta)]:
                self.wait_for_hybrid_training_tasks(replica_id)
                with self._pending_hybrid_join_lock:
                    pending = self._pending_hybrid_joins.pop(replica_id, None)
                    self._pending_hybrid_join_started_at.pop(replica_id, None)
                if pending is not None:
                    self._track_retired_hybrid_join(replica_id, pending)
                    with self._pending_activation_lock:
                        request = self._pending_activations.pop(replica_id, None)
                        if request is not None:
                            request["error"] = "EHP activation cancelled: training_pool_reduction"
                            request["event"].set()
                members = tuple(
                    worker.worker_id for worker in replica_snapshot[replica_id]
                )
                try:
                    self.elastic_pool.release_replica_to_rollout(replica_id)
                except (KeyError, RuntimeError):
                    # A cancellation may already have completed the rollback.
                    pass
                self._publish_hybrid_membership()
                for worker_id in members:
                    self._stop_snapshot_loader(worker_id, result)
                actions.append(
                    f"release_replica_to_rollout:{replica_id}[{','.join(members)}]"
                )
            if not replica_snapshot and replica_size == 1:
                active_workers = [
                    worker_id
                    for worker_id, worker in snapshot.items()
                    if self._role_name(worker.role)
                    in {"hybrid_training", "hybrid_joining"}
                ]
                for worker_id in active_workers[: abs(delta)]:
                    self.wait_for_hybrid_training_tasks(worker_id)
                    with self._pending_hybrid_join_lock:
                        pending = self._pending_hybrid_joins.pop(worker_id, None)
                        self._pending_hybrid_join_started_at.pop(worker_id, None)
                    if pending is not None:
                        self._track_retired_hybrid_join(worker_id, pending)
                        with self._pending_activation_lock:
                            request = self._pending_activations.pop(worker_id, None)
                            if request is not None:
                                request["error"] = "EHP activation cancelled: training_pool_reduction"
                                request["event"].set()
                    try:
                        self.elastic_pool.release_to_rollout(worker_id)
                    except (KeyError, RuntimeError):
                        continue
                    self._publish_hybrid_membership()
                    self._stop_snapshot_loader(worker_id, result)
                    actions.append(f"release_to_rollout:{worker_id}")
        else:
            total_training_gpus = current_train_gpus + active_replicas * replica_size
            actions.append(
                f"training_gpus_unchanged:{total_training_gpus}:"
                f"active_hybrid_replicas={active_replicas}"
            )
            actions.append(
                f"training_gpus_unchanged:{total_training_gpus}:"
                f"active_hybrids={active_replicas}"
            )

        return actions

    def _desired_hybrid_workers(
        self,
        current_train_gpus: int,
        plan: GlobalResourcePlan | None = None,
    ) -> int:
        """Return the GRP-commanded elastic GPU count in full-replica units."""
        cfg = self.config.global_resource_planner
        replica_size = self._elastic_replica_size_gpus()
        signal = self._active_elastic_signal
        if signal is not None:
            desired = max(0, int(signal.get("desired_replicas", signal.get("desired_workers", 0))))
            return min(desired, self._elastic_replica_capacity()) * replica_size
        if getattr(cfg, "elastic_hybrid_require_planner_signal", False):
            return 0
        target_train_gpus = int(cfg.runtime_training_pool_target_gpus or 0)
        if target_train_gpus <= 0 and plan is not None:
            # Preserve the generic executor contract for callers that do not
            # require planner-only EHP control.  Production configs set
            # elastic_hybrid_require_planner_signal=true, so this fallback is
            # unreachable in the strict experiment arms.
            target_train_gpus = int(getattr(plan, "train_gpus", 0) or 0)
        desired = max(0, target_train_gpus - int(current_train_gpus))
        return min(
            desired // replica_size,
            self._elastic_replica_capacity(),
        ) * replica_size

    def _elastic_replica_size_gpus(self) -> int:
        cfg = self.config.global_resource_planner
        topology_width = (
            max(1, int(self.config.train_tp_size or 1))
            * max(1, int(self.config.train_ep_size or 1))
            * max(1, int(self.config.train_pp_size or 1))
            * max(1, int(self.config.train_cp_size or 1))
        )
        configured = int(cfg.elastic_hybrid_replica_size_gpus or 0)
        if configured > 0:
            if configured != topology_width:
                raise ValueError(
                    "elastic_hybrid_replica_size_gpus must equal one complete "
                    f"DP Replica topology width ({topology_width}); got {configured}"
                )
            return configured
        return topology_width

    def _elastic_replica_capacity(self) -> int:
        cfg = self.config.global_resource_planner
        reserve = max(0, int(cfg.elastic_hybrid_min_rollout_gpus or 0))
        return max(
            0,
            (int(self.config.rollout_gpus or 0) - reserve)
            // self._elastic_replica_size_gpus(),
        )

    @staticmethod
    def _candidate_replica_groups(
        candidates: list[str], replica_size: int
    ) -> list[tuple[str, tuple[str, ...]]]:
        groups: list[tuple[str, tuple[str, ...]]] = []
        for start in range(0, len(candidates), replica_size):
            members = tuple(candidates[start:start + replica_size])
            if len(members) != replica_size:
                break
            groups.append((f"ehp_replica_{members[0]}", members))
        return groups

    def _publish_hybrid_membership(self) -> dict[str, dict[str, Any]]:
        """Publish current membership, including retained detach versions.

        Serializing snapshot acquisition and publication prevents a delayed
        writer from overwriting a release with an older training record.
        """
        if self.elastic_pool is None:
            return {}
        directory = Path(self.config.global_resource_planner.hybrid_worker_task_dir) / "membership"
        with self._membership_publication_lock:
            records = self.elastic_pool.membership_snapshot()
            for replica_id, record in records.items():
                path = directory / f"{replica_id}.json"
                try:
                    self._write_json_atomic(path, {**record, "run_id": self.membership_run_id})
                except OSError as exc:
                    raise RuntimeError(
                        f"failed to publish EHP membership for {replica_id}: {path}"
                    ) from exc
            return records

    def hybrid_runtime_state(self) -> dict[str, Any]:
        """Expose EHP state to GRP without sharing mutable pool internals."""
        self._reconcile_pending_hybrid_joins()
        active = 0
        joining = 0
        domain_state: dict[str, Any] = {}
        if self.elastic_pool is not None:
            records = self._publish_hybrid_membership()
            active = sum(record["role"] == "hybrid_training" for record in records.values())
            joining = sum(record["role"] == "hybrid_joining" for record in records.values())
            gradient_domain = getattr(self.elastic_pool, "gradient_domain", None)
            if gradient_domain is not None and hasattr(
                gradient_domain, "membership_state"
            ):
                domain_state = dict(gradient_domain.membership_state())
        with self._pending_hybrid_join_lock:
            pending = len(self._pending_hybrid_joins)
            started_at = list(self._pending_hybrid_join_started_at.values())
        with self._pending_activation_lock:
            ready_replicas = len(self._pending_activations)
        scheduler = getattr(self.rollout_engine, "scheduler", None)
        reservation_counts = getattr(scheduler, "generation_reservation_counts", None)
        return {
            "active_hybrid_replicas": active,
            "joining_hybrid_replicas": joining,
            "pending_hybrid_replica_joins": pending,
            # Compatibility aliases now carry logical replica counts.
            "active_hybrid_workers": active,
            "joining_hybrid_workers": joining,
            "pending_hybrid_joins": pending,
            "replica_size_gpus": self._elastic_replica_size_gpus(),
            "communication_domain": domain_state,
            "planner_signal": dict(self._active_elastic_signal or {}),
            "loan_instance_ids": [meta.instance_id for meta in
                (getattr(self, "_lent_rollout", None) or {}).get("engines", ())],
            "joining_elapsed_s": max(0., time.monotonic() - min(started_at)) if started_at else 0.,
            "activation_ready": bool(ready_replicas),
            "activation_ready_replicas": ready_replicas,
            "generate_reservations_by_instance": reservation_counts() if callable(reservation_counts) else {},
        }

    def accept_planner_signal(
        self,
        signal: Any | None,
        *,
        result: RuntimeReconfigurationResult | None = None,
    ) -> None:
        """Record a versioned GRP command and apply safety-critical releases.

        Join commands are enacted by :meth:`execute`, where a candidate plan is
        available.  Release commands are safe and urgent: they cancel pending
        activation and return active workers to rollout even if the resource
        topology itself does not otherwise need reconfiguration.
        """
        if signal is None:
            return
        payload = signal.to_dict() if hasattr(signal, "to_dict") else dict(signal)
        previous_step = int((self._active_elastic_signal or {}).get("step", -1))
        signal_step = int(payload.get("step", -1))
        if signal_step < previous_step:
            return
        self._active_elastic_signal = payload
        print(
            "[RuntimeElasticExecutor] GRP_EHP_SIGNAL "
            f"step={signal_step} action={payload.get('action', 'hold')} "
            f"desired_replicas={int(payload.get('desired_replicas', payload.get('desired_workers', 0)) or 0)} "
            f"current_replicas={int(payload.get('current_replicas', payload.get('current_workers', 0)) or 0)} "
            f"capacity_replicas={int(payload.get('capacity_replicas', payload.get('max_workers', 0)) or 0)} "
            f"replica_size_gpus={int(payload.get('replica_size_gpus', self._elastic_replica_size_gpus()) or 0)} "
            f"reason={payload.get('reason', '')} "
            f"expires_step={int(payload.get('expires_step', 0) or 0)}",
            flush=True,
        )
        if int(
            payload.get("desired_replicas", payload.get("desired_workers", 0)) or 0
        ) <= 0:
            self._release_all_hybrid_workers(
                reason=f"grp_{payload.get('reason', 'release')}",
                result=result,
            )

    def _release_all_hybrid_workers(
        self, *, reason: str, result: RuntimeReconfigurationResult | None = None, replicas=None,
    ) -> None:
        with self._lifecycle_lock:
            return self._release_all_hybrid_workers_locked(reason=reason, result=result, replicas=replicas)

    def _release_all_hybrid_workers_locked(self, *, reason, result=None, replicas=None):
        if replicas is None:
            self.wait_for_hybrid_training_tasks()
        else:
            for replica in replicas:
                self.wait_for_hybrid_training_tasks(replica)
        park = (reason == "grp_tp4_waterlevel" and gradient_only_workers(self.config)
                and bool(self.config.global_resource_planner.tp4_loan_target))
        options = {"park": True} if park else {}
        self._snapshot_cleanup_requested = True
        with self._pending_activation_lock:
            for replica, request in list(self._pending_activations.items()):
                if replicas is None or replica in replicas:
                    request["error"] = f"EHP activation cancelled: {reason}"
                    request["event"].set()
                    del self._pending_activations[replica]
        with self._pending_hybrid_join_lock:
            pending_items = [(replica, handle) for replica, handle in self._pending_hybrid_joins.items()
                             if replicas is None or replica in replicas]
            for replica, _ in pending_items:
                self._pending_hybrid_joins.pop(replica)
                self._pending_hybrid_join_started_at.pop(replica, None)
        # Fence every removed generation before stopping any one worker: stop
        # may fail, but all surviving loaders must remain tracked for cleanup.
        for replica_id, handle in pending_items:
            self._track_retired_hybrid_join(replica_id, handle)
        for replica_id, handle in pending_items:
            self._publish_hybrid_membership()
            members = tuple(getattr(handle, "member_worker_ids", (replica_id,)))
            for worker_id in members:
                self._stop_snapshot_loader(worker_id, result, **options)
            if result is not None:
                result.training_actions.append(
                    f"join_replica_cancelled:{replica_id}:{reason}"
                )

        if self.elastic_pool is None:
            return
        replica_snapshot = (
            self.elastic_pool.replica_snapshot()
            if hasattr(self.elastic_pool, "replica_snapshot")
            else {}
        )
        for replica_id, members in replica_snapshot.items():
            if replicas is not None and replica_id not in replicas:
                continue
            if not any(
                self._role_name(worker.role)
                in {"hybrid_training", "hybrid_joining"}
                for worker in members
            ):
                continue
            try:
                self.elastic_pool.release_replica_to_rollout(replica_id)
            except (KeyError, RuntimeError):
                continue
            self._publish_hybrid_membership()
            for worker in members:
                self._stop_snapshot_loader(worker.worker_id, result, **options)
            if result is not None:
                result.training_actions.append(
                    f"release_replica_to_rollout:{replica_id}:{reason}"
                )
        if not replica_snapshot:
            for worker_id, worker in self.elastic_pool.snapshot().items():
                if self._role_name(worker.role) not in {
                    "hybrid_training",
                    "hybrid_joining",
                }:
                    continue
                try:
                    self.elastic_pool.release_to_rollout(worker_id)
                except RuntimeError:
                    continue
                self._publish_hybrid_membership()
                self._stop_snapshot_loader(worker_id, result, **options)

    def _reconcile_pending_hybrid_joins(
        self,
        result: RuntimeReconfigurationResult | None = None,
    ) -> None:
        """Collect joins and request cleanup without issuing Core collectives."""
        with self._lifecycle_lock:
            return self._reconcile_pending_hybrid_joins_locked(result)

    def _reconcile_pending_hybrid_joins_locked(self, result=None):
        for worker_id in list(self._snapshot_stop_pending):
            self._stop_snapshot_loader(worker_id, result)
        with self._pending_hybrid_join_lock:
            pending_items = list(self._pending_hybrid_joins.items())
        for replica_id, handle in pending_items:
            if not handle.done():
                started = self._pending_hybrid_join_started_at.get(replica_id, time.monotonic())
                timeout = float(self.config.global_resource_planner.elastic_hybrid_join_timeout_s)
                if timeout > 0 and time.monotonic() - started > timeout:
                    # Serialize the cold-timeout decision with the boundary
                    # handoff; ready joins now wait for their Core boundary.
                    with self._lifecycle_lock:
                        with self._pending_activation_lock:
                            if replica_id in self._pending_activations:
                                continue
                        self._track_retired_hybrid_join(replica_id, handle)
                    self._publish_hybrid_membership()
                    with self._pending_hybrid_join_lock:
                        self._pending_hybrid_joins.pop(replica_id, None)
                        self._pending_hybrid_join_started_at.pop(replica_id, None)
                    for worker_id in tuple(
                        getattr(handle, "member_worker_ids", (replica_id,))
                    ):
                        self._stop_snapshot_loader(worker_id, result)
                    if result is not None:
                        result.training_actions.append(
                            f"join_replica_timeout_cancelled:{replica_id}"
                        )
                continue
            try:
                joined = handle.result(timeout=0)
                workers = joined if isinstance(joined, tuple) else (joined,)
                if result is not None:
                    result.training_actions.append(
                        f"join_replica_active:{replica_id}:members="
                        f"{','.join(worker.worker_id for worker in workers)}:"
                        f"generation={handle.generation}"
                    )
            except Exception as exc:
                if result is not None:
                    result.errors.append(f"hybrid_replica_join_failed:{replica_id}:{exc}")
                else:
                    print(f"[RuntimeElasticExecutor] hybrid_replica_join_failed:{replica_id}:{exc}", flush=True)
                self._snapshot_stop_pending.update(
                    getattr(handle, "member_worker_ids", (replica_id,)))
                self._publish_hybrid_membership()
                for worker_id in tuple(
                    getattr(handle, "member_worker_ids", (replica_id,))
                ):
                    self._stop_snapshot_loader(worker_id, result)
            finally:
                self._snapshot_cleanup_requested = True
                with self._pending_hybrid_join_lock:
                    self._pending_hybrid_joins.pop(replica_id, None)
                    self._pending_hybrid_join_started_at.pop(replica_id, None)

    def _activate_hybrid_worker(
        self,
        worker_id: str,
        target_core_id: str,
        state_version: int,
        *,
        replica_id: str = "",
        replica_rank: int = 0,
        replica_world_size: int = 1,
    ) -> dict[str, Any]:
        """Activation barrier executed by the pool's background join thread."""
        from RL_Framework.infra.elastic.readiness import clear_ready_receipts
        snapshot_path = self._snapshot_path_for_version(state_version)
        task_dir = Path(self.config.global_resource_planner.hybrid_worker_task_dir)
        slot = self._cluster_swap_training_slot(worker_id)
        if not slot and self._hybrid_worker_remote_control_enabled:
            slot = self._remote_hybrid_worker_slot(worker_id)
        if not self._is_hybrid_worker_running(worker_id):
            with self._hybrid_resource_guard():
                context = self._begin_hybrid_launch(replica_id or worker_id)
            clear_ready_receipts(task_dir, worker_id)
            command = self._build_hybrid_worker_command(
                worker_id=worker_id,
                target_core_id=target_core_id,
                snapshot_path=snapshot_path,
                idle=False,
                host=str(slot.get("host", "")),
                gpus=[int(gpu) for gpu in slot.get("gpus", [])],
                replica_id=replica_id or worker_id,
                replica_rank=replica_rank,
                replica_world_size=replica_world_size,
            )
            command = self._hybrid_identity_command(command, context)
            with self._hybrid_resource_guard():
                if self._hybrid_worker_remote_control_enabled:
                    meta = self._request_remote_hybrid_worker(
                        worker_id=worker_id,
                        target_core_id=target_core_id,
                        snapshot_path=snapshot_path,
                        command=command,
                        slot=slot,
                    )
                    meta.replica_id = replica_id or worker_id
                    meta.replica_rank = replica_rank
                    meta.replica_world_size = replica_world_size
                    self._hybrid_worker_meta[worker_id] = meta
                else:
                    proc = subprocess.Popen(command, shell=True, env=os.environ.copy(), start_new_session=True)
                    self._hybrid_worker_processes[worker_id] = proc
                    self._hybrid_worker_meta[worker_id] = ManagedHybridWorkerProcess(
                        worker_id=worker_id,
                        target_core_id=target_core_id,
                        command=command,
                        pid=proc.pid,
                        snapshot_path=snapshot_path,
                        host=str(slot.get("host", "")),
                        gpus=[int(gpu) for gpu in slot.get("gpus", [])],
                        replica_id=replica_id or worker_id,
                        replica_rank=replica_rank,
                        replica_world_size=replica_world_size,
                    )
        else:
            meta = self._hybrid_worker_meta.get(worker_id)
            if meta is not None and (
                meta.snapshot_path != snapshot_path
                or meta.replica_id != (replica_id or worker_id)
                or meta.replica_rank != replica_rank
                or meta.replica_world_size != replica_world_size
            ):
                # A prewarmed process may have loaded an older checkpoint. Relaunch
                # it in the background before the domain marks it active.
                with self._hybrid_resource_guard():
                    self._stop_hybrid_worker_process(worker_id)
                with self._hybrid_resource_guard():
                    context = self._begin_hybrid_launch(replica_id or worker_id)
                clear_ready_receipts(task_dir, worker_id)
                command = self._build_hybrid_worker_command(
                    worker_id=worker_id,
                    target_core_id=target_core_id,
                    snapshot_path=snapshot_path,
                    idle=False,
                    host=str(slot.get("host", "")),
                    gpus=[int(gpu) for gpu in slot.get("gpus", [])],
                    replica_id=replica_id or worker_id,
                    replica_rank=replica_rank,
                    replica_world_size=replica_world_size,
                )
                command = self._hybrid_identity_command(command, context)
                with self._hybrid_resource_guard():
                    if self._hybrid_worker_remote_control_enabled:
                        meta = self._request_remote_hybrid_worker(
                            worker_id=worker_id,
                            target_core_id=target_core_id,
                            snapshot_path=snapshot_path,
                            command=command,
                            slot=slot,
                        )
                        meta.replica_id = replica_id or worker_id
                        meta.replica_rank = replica_rank
                        meta.replica_world_size = replica_world_size
                        self._hybrid_worker_meta[worker_id] = meta
                    else:
                        proc = subprocess.Popen(command, shell=True, env=os.environ.copy(), start_new_session=True)
                        self._hybrid_worker_processes[worker_id] = proc
                        self._hybrid_worker_meta[worker_id] = ManagedHybridWorkerProcess(
                            worker_id=worker_id,
                            target_core_id=target_core_id,
                            command=command,
                            pid=proc.pid,
                            snapshot_path=snapshot_path,
                            replica_id=replica_id or worker_id,
                            replica_rank=replica_rank,
                            replica_world_size=replica_world_size,
                        )
        meta = self._hybrid_worker_meta.get(worker_id)
        if meta is not None:
            context = getattr(self, "_hybrid_join_contexts", {}).get(replica_id or worker_id)
            if context:
                self._set_hybrid_launch_identity(meta, context)
        receipt = self._wait_hybrid_worker_ready(
            worker_id, state_version=state_version, replica_world_size=replica_world_size,
            snapshot_path=snapshot_path, target_core_id=target_core_id,
            timeout_s=float(self.config.global_resource_planner.elastic_hybrid_join_timeout_s),
        )
        return self._queue_activation(replica_id or worker_id, receipt)

    @property
    def _hybrid_worker_remote_control_enabled(self) -> bool:
        return bool(self.config.global_resource_planner.hybrid_worker_remote_control_enabled)

    def _hybrid_worker_control_dir(self) -> Path:
        cfg = self.config.global_resource_planner
        return Path(cfg.hybrid_worker_remote_control_dir or cfg.hybrid_worker_task_dir)

    def _remote_hybrid_worker_slot(self, worker_id: str) -> dict[str, Any]:
        instances = list(self.config.heterogeneous_rollout.instances or [])
        try:
            index = int(worker_id.removeprefix("rollout"))
        except ValueError:
            index = 0
        if not instances:
            raise RuntimeError("remote EHP launch requires rollout instances")
        physical_slots = sorted(
            {
                (str(instance.host), int(gpu))
                for instance in instances
                for gpu in instance.gpus
            }
        )
        if index >= len(physical_slots):
            raise RuntimeError(
                f"hybrid worker {worker_id} exceeds physical rollout slots: "
                f"{len(physical_slots)}"
            )
        host, gpu = physical_slots[index]
        return {
            "host": host,
            "gpus": [gpu],
        }

    def _request_remote_hybrid_worker(
        self,
        *,
        worker_id: str,
        target_core_id: str,
        snapshot_path: str,
        command: str,
        slot: dict[str, Any],
    ) -> ManagedHybridWorkerProcess:
        with self._hybrid_resource_guard():
            return self._request_remote_hybrid_worker_locked(
                worker_id=worker_id, target_core_id=target_core_id,
                snapshot_path=snapshot_path, command=command, slot=slot,
            )

    def _request_remote_hybrid_worker_locked(
        self,
        *,
        worker_id: str,
        target_core_id: str,
        snapshot_path: str,
        command: str,
        slot: dict[str, Any],
    ) -> ManagedHybridWorkerProcess:
        host = str(slot.get("host", ""))
        if not host:
            raise RuntimeError(f"remote EHP worker {worker_id} has no host")
        control_dir = self._hybrid_worker_control_dir()
        control_dir.mkdir(parents=True, exist_ok=True)
        for suffix in ("started", "error"):
            (control_dir / f".launch_{worker_id}.{suffix}").unlink(missing_ok=True)
        request = control_dir / f".launch_{worker_id}.json"
        tmp = request.with_suffix(request.suffix + ".tmp")
        tmp.write_text(
            json.dumps(
                {
                    "worker_id": worker_id,
                    **self.hybrid_task_identity(worker_id),
                    "target_core_id": target_core_id,
                    "snapshot_path": snapshot_path,
                    **({"worker_argv": slot["worker_argv"]} if slot.get("worker_argv") else {}),
                    "host": host,
                    "gpus": [int(gpu) for gpu in slot.get("gpus", [])],
                    "command": command,
                },
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        tmp.replace(request)
        meta = ManagedHybridWorkerProcess(
            worker_id=worker_id,
            target_core_id=target_core_id,
            command=command,
            pid=-1,
            snapshot_path=snapshot_path,
            host=host,
            gpus=[int(gpu) for gpu in slot.get("gpus", [])],
            replica_id=worker_id,
            replica_world_size=max(1, len(slot.get("gpus", []))),
        )
        context = self._hybrid_join_contexts.get(worker_id)
        if context:
            self._set_hybrid_launch_identity(meta, context)
        self._hybrid_worker_meta[worker_id] = meta
        print(
            "[RuntimeElasticExecutor] remote_hybrid_launch_requested "
            f"worker={worker_id} host={host} gpus={slot.get('gpus', [])}",
            flush=True,
        )
        return meta

    def _cluster_swap_enabled(self, strategy: str | None = None) -> bool:
        cfg = self.config.global_resource_planner
        return bool(
            cfg.runtime_cluster_swap_enabled
            or (strategy or cfg.runtime_rollout_reconfigure_strategy) == "cluster_swap"
        )

    def _needs_core_parallel_rebuild(self, plan: GlobalResourcePlan | None) -> bool:
        if plan is None or self.train_engine is None:
            return False
        tc = getattr(plan, "train_config", None)
        if tc is None:
            return False
        planner_cfg = self.config.global_resource_planner
        if not bool(getattr(planner_cfg, "tier2_core_rebuild_enabled", True)):
            return False
        if not callable(getattr(self.train_engine, "rebuild_core_parallelism", None)):
            return False
        world = getattr(self.train_engine, "world_size", None)
        plan_train_gpus = getattr(plan, "train_gpus", world)
        if isinstance(world, int) and world > 0 and plan_train_gpus is not None and int(plan_train_gpus) != world:
            return False
        getter = getattr(self.train_engine, "get_parallel_state", None)
        state = getter() if callable(getter) else {}
        cur_tp = int(state.get("train_tp", getattr(self.train_engine, "train_tp_size", self.config.train_tp_size)) or 1)
        cur_pp = int(state.get("train_pp", getattr(self.train_engine, "train_pp_size", self.config.train_pp_size)) or 1)
        cur_cp = int(state.get("train_cp", getattr(self.train_engine, "train_cp_size", self.config.train_cp_size)) or 1)
        cur_ep = int(state.get("train_ep", getattr(self.train_engine, "train_ep_size", self.config.train_ep_size)) or 1)
        return (
            int(getattr(tc, "tp", cur_tp)) != cur_tp
            or int(getattr(tc, "pp", cur_pp)) != cur_pp
            or int(getattr(tc, "cp", 1)) != cur_cp
            or int(getattr(tc, "ep", 1)) != cur_ep
        )

    def _rollout_layout_unchanged(self, plan: GlobalResourcePlan | None) -> bool:
        if plan is None:
            return True
        cur_gpus = int(getattr(self.config, "rollout_gpus", 0) or 0)
        plan_rollout_gpus = getattr(plan, "rollout_gpus", None)
        if cur_gpus > 0 and plan_rollout_gpus is not None and int(plan_rollout_gpus) != cur_gpus:
            return False
        plan_tps = getattr(plan, "rollout_tp_list", None)
        if plan_tps is None:
            return False
        instances = list(getattr(self.config.heterogeneous_rollout, "instances", None) or [])
        if not instances:
            return False
        return [int(inst.tp) for inst in instances] == list(plan_tps)

    def _execute_core_parallelism_rebuild(
        self,
        plan: GlobalResourcePlan,
        result: RuntimeReconfigurationResult,
    ) -> None:
        from RL_Framework.infra.elastic.core_reconfiguration import dispatch_core_command

        if self._snapshot_manifests:
            self._release_unused_core_snapshots_at_boundary()
            self._snapshot_manifests.clear()
        tc = plan.train_config
        runtime_dp = int(
            getattr(tc, "data_parallel_degree", int(getattr(tc, "ep", 1)) * int(tc.dp))
        )
        target = {
            "tp": int(tc.tp),
            "pp": int(tc.pp),
            "cp": int(getattr(tc, "cp", 1)),
            "ep": int(getattr(tc, "ep", 1)),
            "dp": runtime_dp,
            "b_micro": int(tc.b_micro),
            "rebuild_checkpoint_dir": str(
                self._coordination_dir() / f"tier2_core_rebuild_{uuid.uuid4().hex[:8]}"
            ),
        }
        world = int(getattr(self.train_engine, "world_size", 1) or 1)
        coord_ranks = bool(
            getattr(self.config.global_resource_planner, "runtime_coordinate_reconfiguration_ranks", True)
        )
        if world > 1 and coord_ranks:
            dispatch_core_command(self, "rebuild_core_parallelism", target=target)
        else:
            self.train_engine.rebuild_core_parallelism(
                train_tp_size=target["tp"],
                train_pp_size=target["pp"],
                train_cp_size=target["cp"],
                train_ep_size=target["ep"],
                micro_batch_size=target["b_micro"],
                rebuild_checkpoint_dir=target["rebuild_checkpoint_dir"],
            )
            if self.trainer is not None and hasattr(self.trainer, "_on_core_parallelism_rebuilt"):
                self.trainer._on_core_parallelism_rebuilt(target)

        self.config.train_tp_size = int(tc.tp)
        self.config.tp_size = int(tc.tp)
        self.config.train_pp_size = int(tc.pp)
        self.config.train_cp_size = int(getattr(tc, "cp", 1))
        self.config.train_ep_size = int(getattr(tc, "ep", 1))
        self.config.train_dp_size = runtime_dp
        self.config.micro_batch_size = int(tc.b_micro)

        if self.planner is not None and hasattr(self.planner, "refresh_runtime_capabilities"):
            self.planner.refresh_runtime_capabilities(
                self.train_engine,
                planner_cfg=self.config.global_resource_planner,
            )
        if self.elastic_pool is not None:
            self.elastic_pool.close()
            self.elastic_pool = None
        result.actions.append("tier2_core_pool_rebuild")
        result.training_actions.append(
            f"core_pool_parallel_rebuild:tp={tc.tp},ep={getattr(tc, 'ep', 1)},"
            f"pp={tc.pp},cp={getattr(tc, 'cp', 1)},dp={runtime_dp}"
        )

    def observe_pipeline_slack(
        self,
        *,
        step: int,
        boundary_point: str = "pre",
        current_plan: Any | None = None,
        candidate_plan: Any | None = None,
        **kwargs: Any,
    ) -> SlackWindowObservation:
        trainer = self.trainer
        pending_groups = getattr(trainer, "_pending_grpo_groups", None) if trainer is not None else None
        consumed_groups = getattr(trainer, "_consumed_grpo_group_ids", None) if trainer is not None else None
        src_world = (
            int(getattr(trainer, "_rollout_source_world_size", 1) or 1)
            if trainer is not None
            else 1
        )
        req_samples = kwargs.pop("required_samples", 0)
        if req_samples <= 0 and trainer is not None and hasattr(trainer, "_source_batch_sample_count"):
            req_samples = int(trainer._source_batch_sample_count())
        elif req_samples <= 0:
            req_samples = int(getattr(self.config, "batch_size", 0) or 0)
        return self.slack_detector.observe(
            step=step,
            boundary_point=boundary_point,
            dispatcher=self.dispatcher,
            pending_grpo_groups=pending_groups,
            consumed_grpo_group_ids=consumed_groups,
            required_samples=req_samples,
            n_samples_per_group=int(getattr(self.config, "n_samples", 1) or 1),
            source_world_size=src_world,
            current_plan=current_plan,
            candidate_plan=candidate_plan,
            **kwargs,
        )

    def evaluate_tier2_slack_deferral(
        self,
        *,
        step: int,
        decision: PlannerDecision,
        **observe_kwargs: Any,
    ) -> tuple[bool, SlackWindowObservation, str]:
        planner_cfg = self.config.global_resource_planner
        obs = self.observe_pipeline_slack(
            step=step,
            boundary_point="post",
            current_plan=getattr(decision, "current_plan", None),
            candidate_plan=getattr(decision, "candidate_plan", None),
            **observe_kwargs,
        )
        defer_forced = os.environ.get("GRP_DEFER_FORCED_TO_SLACK", "0") == "1"
        should_defer, reason = self.tier2_slack_controller.evaluate_post_boundary(
            step=step,
            decision=decision,
            current_config=self.config,
            observation=obs,
            defer_enabled=bool(getattr(planner_cfg, "tier2_defer_to_slack_window", True)),
            max_defer_steps=int(getattr(planner_cfg, "tier2_max_defer_steps", 16)),
            defer_forced=defer_forced,
        )
        if not should_defer and obs.pipeline_attached:
            self._active_slack_observation = obs
        return should_defer, obs, reason

    def poll_deferred_tier2_for_slack_window(
        self,
        *,
        step: int,
        **observe_kwargs: Any,
    ) -> tuple[PlannerDecision | None, PendingTier2Rebuild | None, SlackWindowObservation | None]:
        if not self.tier2_slack_controller.has_pending:
            return None, None, None
        planner_cfg = self.config.global_resource_planner
        trainer = self.trainer
        pending_groups = getattr(trainer, "_pending_grpo_groups", None) if trainer is not None else None
        consumed_groups = getattr(trainer, "_consumed_grpo_group_ids", None) if trainer is not None else None
        src_world = (
            int(getattr(trainer, "_rollout_source_world_size", 1) or 1)
            if trainer is not None
            else 1
        )
        req_samples = observe_kwargs.pop("required_samples", 0)
        if req_samples <= 0 and trainer is not None and hasattr(trainer, "_source_batch_sample_count"):
            req_samples = int(trainer._source_batch_sample_count())
        elif req_samples <= 0:
            req_samples = int(getattr(self.config, "batch_size", 0) or 0)
        cur_plan = getattr(self.planner, "active_plan", None) if self.planner is not None else None
        decision, pending_rec, obs = self.tier2_slack_controller.poll_pre_boundary_promotion(
            step=step,
            detector=self.slack_detector,
            probe_timeout_s=float(getattr(planner_cfg, "tier2_live_stall_probe_s", 0.25)),
            max_defer_steps=int(getattr(planner_cfg, "tier2_max_defer_steps", 16)),
            dispatcher=self.dispatcher,
            pending_grpo_groups=pending_groups,
            consumed_grpo_group_ids=consumed_groups,
            required_samples=req_samples,
            n_samples_per_group=int(getattr(self.config, "n_samples", 1) or 1),
            source_world_size=src_world,
            current_plan=cur_plan,
            **observe_kwargs,
        )
        if decision is not None and obs is not None:
            self._active_slack_observation = obs
        return decision, pending_rec, obs

    def _runtime_plan_already_applied(
        self,
        plan: GlobalResourcePlan,
        *,
        current_train_gpus: int,
    ) -> bool:
        if self._needs_core_parallel_rebuild(plan):
            return False
        planner_cfg = self.config.global_resource_planner
        if (
            planner_cfg.runtime_reconfigure_training
            and int(getattr(plan, "train_gpus", current_train_gpus)) != current_train_gpus
        ):
            return False
        target_train_gpus = current_train_gpus + self._desired_hybrid_workers(
            current_train_gpus,
            plan,
        )
        if planner_cfg.runtime_reconfigure_training and target_train_gpus != current_train_gpus:
            return False

        # The process builder reads the live config. A candidate with a new
        # TP layout has not been materialized there yet and cannot be a no-op.
        if [int(inst.tp) for inst in self.config.heterogeneous_rollout.instances] != list(plan.rollout_tp_list):
            return False

        desired = {
            meta.instance_id: meta
            for meta in self._desired_rollout_processes(plan)
        }
        if set(desired) != set(self._process_meta):
            return False
        return all(
            self._same_rollout_process(self._process_meta[instance_id], wanted)
            for instance_id, wanted in desired.items()
        )

    def _cluster_swap_rollout_training_pools(
        self,
        current_train_gpus: int,
        plan: GlobalResourcePlan,
        result: RuntimeReconfigurationResult,
    ) -> None:
        """Swap GPUs between rollout and training without spare prewarm GPUs."""

        planner_cfg = self.config.global_resource_planner
        reconfigure_training = bool(planner_cfg.runtime_reconfigure_training)
        plan_only = bool(planner_cfg.runtime_training_pool_plan_only)

        if reconfigure_training and not plan_only:
            self._ensure_elastic_pool()

        planned_train_gpus = int(getattr(plan, "train_gpus", current_train_gpus))
        target_train_gpus = (
            planned_train_gpus
            if planned_train_gpus < current_train_gpus
            else current_train_gpus + self._desired_hybrid_workers(
                current_train_gpus,
                plan,
            )
        )
        delta = target_train_gpus - current_train_gpus
        result.actions.append(
            f"cluster_swap_begin:train_delta={delta}:target_train_gpus={target_train_gpus}"
        )

        if reconfigure_training and plan_only:
            result.training_actions.extend(
                self._plan_training_pool_reconfiguration(current_train_gpus, plan)
            )
        elif reconfigure_training and delta <= 0:
            result.training_actions.extend(
                self._reconfigure_training_pool(current_train_gpus, plan, result)
            )

        if planner_cfg.runtime_manage_rollout_processes:
            stopped, started = self._reconfigure_rollout_processes(
                plan,
                strategy_override="cluster_swap",
            )
            result.stopped_processes.extend(stopped)
            result.started_processes.extend(started)
            result.actions.append("reconfigure_rollout_processes:cluster_swap")
            if delta > 0:
                assigned = self._assign_cluster_swap_training_slots(
                    stopped,
                    current_train_gpus,
                    plan,
                )
                if assigned:
                    result.training_actions.append(
                        "cluster_swap_training_slots:"
                        + ",".join(
                            f"{worker_id}@{slot['host']}:{slot['gpus']}"
                            for worker_id, slot in assigned.items()
                        )
                    )
        elif (
            planner_cfg.apply_to_runtime
            and self.rollout_engine is not None
            and hasattr(self.rollout_engine, "reconfigure_from_plan")
        ):
            self._reconfigure_rollout_engine(plan, wait_ready=False)
            self._rollout_engine_reconfigured = True
            result.actions.append("reconfigure_rollout_engine:cluster_swap")

        if reconfigure_training and not plan_only and delta > 0:
            result.training_actions.extend(
                self._reconfigure_training_pool(current_train_gpus, plan, result)
            )

        result.actions.append("cluster_swap_complete")

    def _assign_cluster_swap_training_slots(
        self,
        stopped_rollout: list[ManagedRolloutProcess],
        current_train_gpus: int,
        plan: GlobalResourcePlan,
    ) -> dict[str, dict[str, Any]]:
        target_train_gpus = current_train_gpus + self._desired_hybrid_workers(
            current_train_gpus,
            plan,
        )
        delta = max(0, target_train_gpus - current_train_gpus)
        if delta <= 0 or not stopped_rollout:
            self._cluster_swap_training_slots = {}
            return {}

        _core_ids, _target_core, candidates = self._training_reconfiguration_targets(
            current_train_gpus,
            plan,
        )
        desired_rollout_slots = {
            (meta.host, int(gpu))
            for meta in self._desired_rollout_processes(plan)
            for gpu in meta.gpus
        }
        slots: list[dict[str, Any]] = []
        for meta in stopped_rollout:
            for gpu in meta.gpus:
                if (meta.host, int(gpu)) in desired_rollout_slots:
                    continue
                slots.append({"host": meta.host, "gpus": [int(gpu)]})

        assigned: dict[str, dict[str, Any]] = {}
        for worker_id, slot in zip(candidates[:delta], slots[:delta]):
            assigned[str(worker_id)] = slot
        self._cluster_swap_training_slots = assigned
        return assigned

    def _cluster_swap_training_slot(self, worker_id: str) -> dict[str, Any]:
        return dict(self._cluster_swap_training_slots.get(worker_id, {}))

    def _training_reconfiguration_targets(
        self,
        current_train_gpus: int,
        plan: GlobalResourcePlan,
    ) -> tuple[list[str], str, list[str]]:
        if self.elastic_pool is not None:
            snapshot = self.elastic_pool.snapshot()
            core_ids = [
                wid for wid, worker in snapshot.items()
                if self._role_name(worker.role) == "core_training"
            ]
            target_core = core_ids[0] if core_ids else next(iter(snapshot))
            candidates = [
                wid for wid, worker in snapshot.items()
                if self._role_name(worker.role) in {"core_rollout", "hybrid_rollout"}
            ]
            return core_ids, target_core, candidates

        dp = max(1, int(self.config.train_dp_size or 1))
        core_ids = [f"dp{i}" for i in range(dp)]
        target_core = core_ids[0]
        target_train_gpus = current_train_gpus + self._desired_hybrid_workers(
            current_train_gpus,
            plan,
        )
        delta = max(0, target_train_gpus - current_train_gpus)
        rollout_workers = [
            f"rollout{i}" for i in range(max(delta, int(self.config.rollout_gpus)))
        ]
        return core_ids, target_core, rollout_workers

    def _plan_training_pool_reconfiguration(
        self,
        current_train_gpus: int,
        plan: GlobalResourcePlan,
    ) -> list[str]:
        """Record a training-pool plan without mutating Megatron process groups.

        Megatron-Core cannot safely change the live distributed optimizer or
        gradient-domain membership in the middle of a running process group.
        This mode validates the online planner and the Elastic Hybrid Pool
        control-plane decision while keeping the training update path fixed.
        A deployment with real external hybrid workers can disable
        runtime_training_pool_plan_only to attach the gradient domain.
        """

        target_train_gpus = current_train_gpus + self._desired_hybrid_workers(
            current_train_gpus,
            plan,
        )
        delta = target_train_gpus - current_train_gpus
        if delta == 0:
            return [f"plan_training_gpus_unchanged:{target_train_gpus}"]

        current_dp = max(1, int(self.config.train_dp_size or 1))
        core_ids = [f"dp{i}" for i in range(current_dp)]
        replica_size = self._elastic_replica_size_gpus()

        if delta > 0:
            rollout_workers = [
                f"rollout{i}" for i in range(max(0, int(self.config.rollout_gpus)))
            ]
            actions = ["training_pool_plan_only"]
            desired_replicas = delta // replica_size
            groups = self._candidate_replica_groups(rollout_workers, replica_size)
            for index, (replica_id, members) in enumerate(groups[:desired_replicas]):
                target_core = core_ids[index % len(core_ids)]
                actions.append(
                    f"plan_join_replica:{replica_id}[{','.join(members)}]->{target_core}"
                )
                actions.append(
                    f"plan_join_training:{replica_id}[{','.join(members)}]->{target_core}"
                )
            if desired_replicas > len(groups):
                actions.append(
                    f"plan_join_replica_shortfall:{desired_replicas - len(groups)}"
                )
            return actions

        release_count = abs(delta) // replica_size
        return [
            "training_pool_plan_only",
            *[
                f"plan_release_replica_to_rollout:ehp_replica_{i}"
                for i in range(release_count)
            ],
        ]

    def _apply_plan_to_runtime_config(self, plan: GlobalResourcePlan) -> None:
        """Apply rollout changes while preserving fixed Megatron topology if requested."""

        planner_cfg = self.config.global_resource_planner
        preserve_training = bool(
            planner_cfg.runtime_training_pool_only
            and planner_cfg.runtime_reconfigure_training
        )
        if not preserve_training:
            self.planner.apply_plan_to_config(plan, self.config)
            return

        training_fields = {
            "n_total_gpus": self.config.n_total_gpus,
            "train_gpus": self.config.train_gpus,
            "train_tp_size": self.config.train_tp_size,
            "train_ep_size": self.config.train_ep_size,
            "train_cp_size": self.config.train_cp_size,
            "tp_size": self.config.tp_size,
            "train_pp_size": self.config.train_pp_size,
            "train_dp_size": self.config.train_dp_size,
            "micro_batch_size": self.config.micro_batch_size,
        }
        self.planner.apply_plan_to_config(plan, self.config)
        for field_name, value in training_fields.items():
            setattr(self.config, field_name, value)

    def _prewarm_capacity_issue(self, desired, hetero) -> str:
        """Return a reason string when the target warm pool cannot fit."""

        current_by_id = dict(self._process_meta)
        starting: list[ManagedRolloutProcess] = []
        for wanted in desired:
            current = current_by_id.get(wanted.instance_id)
            if current is None or not self._same_rollout_process(current, wanted):
                starting.append(wanted)
        if not starting:
            return ""

        per_host_capacity: dict[str, int] = {}
        per_host_current: dict[str, int] = {}
        per_host_starting: dict[str, int] = {}

        for meta in list(current_by_id.values()) + desired:
            if not meta.gpus:
                continue
            host = meta.host or "127.0.0.1"
            per_host_capacity[host] = max(
                per_host_capacity.get(host, 0),
                max(int(gpu) for gpu in meta.gpus) + 1,
                len(meta.gpus),
            )
        if hetero.available_gpus:
            host = hetero.vllm_host or "127.0.0.1"
            if host == "0.0.0.0":
                host = "127.0.0.1"
            available = [int(gpu) for gpu in hetero.available_gpus]
            per_host_capacity[host] = max(
                per_host_capacity.get(host, 0),
                max(available) + 1,
                len(available),
            )

        for meta in current_by_id.values():
            host = meta.host or "127.0.0.1"
            per_host_current[host] = per_host_current.get(host, 0) + max(
                int(meta.tp),
                len(meta.gpus),
            )

        for meta in starting:
            host = meta.host or "127.0.0.1"
            per_host_starting[host] = per_host_starting.get(host, 0) + max(
                int(meta.tp),
                len(meta.gpus),
            )

        for host, starting_gpus in per_host_starting.items():
            capacity = per_host_capacity.get(host, 0)
            demand = per_host_current.get(host, 0) + starting_gpus
            if capacity > 0 and demand > capacity:
                return f"no_spare_gpu_capacity:{host}:{demand}>{capacity}"

        return ""

    def _coordination_dir(self) -> Path:
        configured = self.config.global_resource_planner.runtime_reconfiguration_coord_dir
        if configured:
            return Path(configured)
        return Path(self.config.log_dir) / "runtime_reconfiguration"

    def _current_coordination_id(self, plan: GlobalResourcePlan) -> str:
        return self._active_runtime_coord_id or uuid.uuid4().hex

    def _write_peer_rank_reconfiguration_state(
        self,
        plan: GlobalResourcePlan,
        *,
        phase: str,
        coord_id: str | None = None,
        error: str = "",
        elastic_signal: Any | None = None,
        resource_reconfiguration: bool = True,
        rollout_drain_required: bool = False,
    ) -> Path:
        from RL_Framework.infra.elastic.rollout_lifecycle import unavailable_rollouts

        coord_dir = self._coordination_dir()
        coord_dir.mkdir(parents=True, exist_ok=True)
        pending = set(getattr(getattr(self, "trainer", None), "_restored_rollouts_pending_publication", ()))
        if coord_id is None:
            coord_id = self._active_runtime_coord_id
        payload = {
            "coord_id": coord_id,
            "run_id": self.runtime_run_id,
            "phase": phase,
            "resource_reconfiguration": resource_reconfiguration,
            "rollout_drain_required": rollout_drain_required,
            "unavailable_rollout_ids": sorted(set(unavailable_rollouts(self)) | pending),
            "restored_rollout_ids": sorted(pending),
            "job_id": os.environ.get("SLURM_JOB_ID", os.environ.get("JOB_ID", "")),
            "updated_at": time.time(),
            "plan": plan.to_dict(),
            "instances": [
                {
                    "instance_id": inst.instance_id,
                    "tp": int(inst.tp),
                    "gpus": list(inst.gpus),
                    "host": inst.host or self.config.heterogeneous_rollout.vllm_host,
                    "port": int(inst.port or (self.config.heterogeneous_rollout.vllm_base_port + idx)),
                }
                for idx, inst in enumerate(self.config.heterogeneous_rollout.instances)
            ],
            "training": self._peer_training_reconfiguration_state(
                plan,
                elastic_signal=elastic_signal,
            ),
            "error": error,
        }
        path = coord_dir / f"{phase}.json"
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        tmp_path.replace(path)
        return path

    def _peer_training_reconfiguration_state(
        self,
        plan: GlobalResourcePlan,
        *,
        elastic_signal: Any | None = None,
    ) -> dict[str, Any]:
        planner_cfg = self.config.global_resource_planner
        if not planner_cfg.runtime_reconfigure_training:
            return {"enabled": False}

        current_train_gpus = int(self.config.train_gpus or 0)
        desired_hybrid_workers = self._desired_hybrid_workers(current_train_gpus, plan)
        target_train_gpus = current_train_gpus + desired_hybrid_workers
        dp = max(1, int(self.config.train_dp_size or 1))
        core_ids = [f"dp{i}" for i in range(dp)]
        rollout_workers = [
            f"rollout{i}" for i in range(max(0, int(self.config.rollout_gpus)))
        ]
        hybrid_targets: dict[str, str] = {}
        if desired_hybrid_workers > 0:
            replica_size = self._elastic_replica_size_gpus()
            groups = self._candidate_replica_groups(rollout_workers, replica_size)
            desired_replicas = desired_hybrid_workers // replica_size
            hybrid_targets = {
                replica_id: core_ids[index % len(core_ids)]
                for index, (replica_id, _members) in enumerate(
                    groups[:desired_replicas]
                )
            }
        active_hybrid_ids: list[str] = []
        if self.elastic_pool is not None:
            membership = self.elastic_pool.gradient_domain.membership_state()
            actual_targets = {
                str(worker_id): str(target_core)
                for worker_id, target_core in (
                    membership.get("hybrid_targets") or {}
                ).items()
            }
            if actual_targets:
                hybrid_targets = actual_targets
            active_hybrid_ids = [
                str(worker_id)
                for worker_id in membership.get("active_replica_ids", ())
                if str(worker_id) in hybrid_targets
            ]
        if elastic_signal is None:
            signal_payload = dict(self._active_elastic_signal or {})
        elif hasattr(elastic_signal, "to_dict"):
            signal_payload = dict(elastic_signal.to_dict())
        else:
            signal_payload = dict(elastic_signal)
        return {
            "enabled": True,
            "plan_only": bool(planner_cfg.runtime_training_pool_plan_only),
            "target_train_gpus": target_train_gpus,
            "current_train_gpus": current_train_gpus,
            "core_replica_ids": core_ids,
            "hybrid_targets": hybrid_targets,
            "active_hybrid_ids": active_hybrid_ids,
            "replica_size_gpus": self._elastic_replica_size_gpus(),
            "elastic_hybrid_signal": signal_payload,
            # Compatibility summary for older readers. Peers use the explicit
            # list above so a submitted join cannot become active before its
            # worker crosses the activation barrier.
            "activate_hybrids": bool(active_hybrid_ids),
        }

    def publish_peer_rank_drain_request(
        self,
        prepared: PreparedRuntimeTransaction,
    ) -> None:
        """Atomically expose a prepared drain request before its boundary decision."""
        if not prepared.should_execute or not prepared.drain_required:
            raise RuntimeError("peer drain request requires a draining transaction")
        if prepared.candidate_plan is None or not prepared.coord_id:
            raise RuntimeError("prepared drain transaction is incomplete")
        self._active_runtime_coord_id = prepared.coord_id
        self._publish_peer_rank_drain_request(
            prepared.candidate_plan,
            prepared.result,
            coord_id=prepared.coord_id,
            elastic_signal=prepared.effective_planner_signal,
            resource_reconfiguration=prepared.resource_reconfiguration,
            rollout_drain_required=(prepared.drain_before_reconfigure if prepared.resource_reconfiguration
                                    else self._membership_borrows_with_peer_drain(prepared)),
        )

    def _membership_borrows_with_peer_drain(self, prepared):
        from RL_Framework.infra.elastic.rollout_lending import loan_replica_capacity, supports_local_lending
        cfg = self.config.global_resource_planner
        if not (self._hybrid_worker_launch_enabled and getattr(cfg, "runtime_reconfigure_training", False)
                and not getattr(cfg, "runtime_training_pool_plan_only", True)):
            return False
        if supports_local_lending(self):
            return False
        width = self._elastic_replica_size_gpus()
        signal = prepared.effective_planner_signal
        if signal is not None:
            payload = signal.to_dict() if hasattr(signal, "to_dict") else signal
            desired = int(payload.get("desired_replicas", payload.get("desired_workers", 0))) * width
            targets = set(payload.get("loan_instance_ids", ()))
        else:
            desired = self._desired_hybrid_workers(prepared.current_train_gpus, prepared.candidate_plan)
            targets = set()
        existing = (getattr(self, "_lent_rollout", None) or {}).get("engines", [])
        if targets:
            return desired > 0 and bool(targets - {meta.instance_id for meta in existing})
        return desired > loan_replica_capacity(existing, existing, width, 0) * width

    def wait_for_peer_rank_drain(
        self,
        prepared: PreparedRuntimeTransaction,
    ) -> None:
        """Wait for ready records after request and boundary publication."""
        if not prepared.should_execute or not prepared.drain_required:
            raise RuntimeError("peer ready wait requires a draining transaction")
        if prepared.candidate_plan is None or not prepared.coord_id:
            raise RuntimeError("prepared drain transaction is incomplete")
        self._active_runtime_coord_id = prepared.coord_id
        self._coordinate_peer_rank_drain(
            prepared.candidate_plan,
            prepared.result,
            resource_reconfiguration=prepared.resource_reconfiguration,
        )

    def _publish_peer_rank_drain_request(
        self,
        plan: GlobalResourcePlan,
        result: RuntimeReconfigurationResult,
        *,
        coord_id: str,
        elastic_signal: Any | None = None,
        resource_reconfiguration: bool = True,
        rollout_drain_required: bool = False,
    ) -> None:
        if self._peer_drain_request_coord_id == coord_id:
            return
        coord_dir = self._coordination_dir()
        ready_dir = coord_dir / "ready"
        ready_dir.mkdir(parents=True, exist_ok=True)
        for old_ready in ready_dir.glob("rank_*.json"):
            old_ready.unlink(missing_ok=True)
        for old_state in ("request.json", "applied.json", "aborted.json"):
            (coord_dir / old_state).unlink(missing_ok=True)
        self._write_peer_rank_reconfiguration_state(
            plan,
            phase="request",
            coord_id=coord_id,
            elastic_signal=elastic_signal,
            resource_reconfiguration=resource_reconfiguration,
            rollout_drain_required=rollout_drain_required,
        )
        self._peer_drain_request_coord_id = coord_id
        self._peer_drain_completed_coord_id = ""
        result.actions.append("peer_reconfig_request")

    def _coordinate_peer_rank_drain(
        self,
        plan: GlobalResourcePlan,
        result: RuntimeReconfigurationResult,
        *, resource_reconfiguration: bool = True,
    ) -> None:
        if int(os.environ.get("WORLD_SIZE", "1") or "1") <= 1:
            return
        if int(os.environ.get("RANK", "0") or "0") != 0:
            return
        if not self.config.global_resource_planner.runtime_coordinate_reconfiguration_ranks:
            return
        coord_id = self._current_coordination_id(plan)
        if (resource_reconfiguration and self._peer_drain_request_coord_id != coord_id
                and not self.config.global_resource_planner.runtime_drain_before_reconfigure):
            result.actions.append("peer_reconfig_drain_skipped")
            return

        self._active_runtime_coord_id = coord_id
        if self._peer_drain_completed_coord_id == coord_id:
            return
        coord_dir = self._coordination_dir()
        ready_dir = coord_dir / "ready"
        if self._peer_drain_request_coord_id != coord_id:
            self._publish_peer_rank_drain_request(
                plan,
                result,
                coord_id=coord_id,
                resource_reconfiguration=resource_reconfiguration,
                rollout_drain_required=resource_reconfiguration,
            )

        timeout = float(self.config.global_resource_planner.runtime_drain_timeout_s)
        deadline = time.time() + timeout if timeout > 0 else float("inf")
        expected_ranks = self._expected_peer_ready_ranks()
        expected = [ready_dir / f"rank_{rank}.json" for rank in expected_ranks]
        job_id = os.environ.get("SLURM_JOB_ID", os.environ.get("JOB_ID", ""))

        def ready_matches(path: Path) -> bool:
            if not path.exists():
                return False
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return False
            if str(payload.get("coord_id", "")) != coord_id:
                return False
            if self.runtime_run_id and payload.get("run_id") != self.runtime_run_id:
                return False
            ready_job_id = str(payload.get("job_id", ""))
            return not job_id or ready_job_id == job_id

        while time.time() < deadline:
            if all(ready_matches(path) for path in expected):
                result.actions.append(
                    "peer_reconfig_drain:"
                    + ",".join(str(rank) for rank in expected_ranks)
                )
                self._peer_drain_completed_coord_id = coord_id
                return
            time.sleep(0.5)
        missing = [str(path) for path in expected if not ready_matches(path)]
        raise TimeoutError(
            "timed out waiting for peer ranks to drain before runtime reconfiguration: "
            + ", ".join(missing)
        )

    def _expected_peer_ready_ranks(self) -> list[int]:
        """Return ranks that own rollout clients and must drain before a cutover."""
        world_size = int(os.environ.get("WORLD_SIZE", "1") or "1")
        if world_size <= 1:
            return []
        planner_cfg = self.config.global_resource_planner
        if (planner_cfg.runtime_reconfigure_training
                or not planner_cfg.runtime_coordinate_batch_source_only):
            return list(range(1, world_size))

        model_parallel = (
            max(1, int(self.config.train_tp_size or 1))
            * max(1, int(self.config.train_pp_size or 1))
        )
        if self.config.train_backend == "megatron_core":
            model_parallel *= max(1, int(self.config.train_cp_size or 1))
        if model_parallel <= 1:
            return list(range(1, world_size))

        source_ranks = [
            rank for rank in range(world_size)
            if rank % model_parallel == 0
        ]
        return [rank for rank in source_ranks if rank != 0]

    def _ensure_elastic_pool(self):
        with self._hybrid_resource_guard():
            self._initialize_elastic_pool()

    def _initialize_elastic_pool(self):
        if self.elastic_pool is not None:
            self._ensure_gradient_server()
            self._attach_train_engine_gradient_domain()
            return
        if self.train_engine is None:
            return

        from RL_Framework.infra.elastic.hybrid_pool import (
            ElasticHybridPool,
            GradientCommunicationDomains,
            InterReplicaGradientDomain,
        )

        self._ensure_gradient_server()
        if hasattr(self.train_engine, "get_elastic_core_replica_ids"):
            core_ids = list(self.train_engine.get_elastic_core_replica_ids())
        else:
            dp = max(1, int(self.config.train_dp_size or 1))
            core_ids = [f"dp{i}" for i in range(dp)]

        rollout_workers = [
            f"rollout{i}" for i in range(max(0, int(self.config.rollout_gpus)))
        ]

        def fetch_snapshot(worker_id: str, target_core_id: str) -> int:
            if self._hybrid_worker_launch_enabled:
                if not self._snapshot_manifests:
                    raise RuntimeError("EHP join has no collective live-state snapshot at this boundary")
                loan = getattr(self, "_in_step_loan", None)
                if loan is not None and loan.revision in self._snapshot_manifests:
                    return loan.revision
                return max(self._snapshot_manifests)
            if hasattr(self.train_engine, "capture_elastic_state_snapshot"):
                return int(
                    self.train_engine.capture_elastic_state_snapshot(
                        worker_id,
                        target_core_id,
                    )
                )
            return int(getattr(self.train_engine, "current_version", 0))

        decoupled = bool(self.config.global_resource_planner.decouple_communication_domains)
        core_group = None
        hybrid_group = None
        if hasattr(self.train_engine, "get_elastic_core_process_group"):
            core_group = self.train_engine.get_elastic_core_process_group()
        if decoupled and hasattr(
            self.train_engine, "get_elastic_gradient_process_group"
        ):
            hybrid_group = self.train_engine.get_elastic_gradient_process_group()
        existing_domain = getattr(self.train_engine, "elastic_gradient_domain", None)
        inherited_transport = getattr(existing_domain, "transport", None)
        gradient_domain = InterReplicaGradientDomain(
            core_replica_ids=core_ids,
            transport=inherited_transport,
            communication_domains=GradientCommunicationDomains(
                core_process_group=core_group,
                hybrid_process_group=hybrid_group,
                decoupled=decoupled,
            ),
            require_isolated_process_group=bool(
                self.config.global_resource_planner.elastic_hybrid_require_isolated_ccl
            ),
            replica_world_size=self._elastic_replica_size_gpus(),
            local_replica_rank=(
                int(getattr(self.train_engine, "rank", os.environ.get("RANK", 0)) or 0)
                % self._elastic_replica_size_gpus()
            ),
        )
        gradient_domain.validate_communication_isolation()
        mode = "decoupled" if decoupled else "coupled"

        self.elastic_pool = ElasticHybridPool(
            core_train_workers=core_ids,
            core_rollout_workers=rollout_workers,
            gradient_domain=gradient_domain,
            snapshot_fetcher=fetch_snapshot,
            zero_sync_steps=1,
        )
        print(
            "[RuntimeElasticExecutor] elastic_gradient_domain "
            f"mode={mode} core_replicas={core_ids}",
            flush=True,
        )
        self._attach_train_engine_gradient_domain()

    @property
    def _hybrid_worker_launch_enabled(self) -> bool:
        return bool(self.config.global_resource_planner.hybrid_worker_launch_enabled)

    @property
    def _hybrid_training_prewarm_enabled(self) -> bool:
        cfg = self.config.global_resource_planner
        return bool(cfg.hybrid_training_prewarm_enabled and cfg.hybrid_worker_launch_enabled)

    def _prewarm_hybrid_training_workers(
        self,
        current_train_gpus: int,
        plan: GlobalResourcePlan,
        desired_hybrid_workers: int | None = None,
    ) -> list[str]:
        if self.elastic_pool is None:
            return []

        if desired_hybrid_workers is None:
            desired_hybrid_workers = self._desired_hybrid_workers(current_train_gpus, plan)
        snapshot = self.elastic_pool.snapshot()
        active = sum(
            1
            for worker in snapshot.values()
            if self._role_name(worker.role) in {"hybrid_training", "hybrid_joining"}
        )
        delta = max(0, int(desired_hybrid_workers) - active)
        if delta <= 0:
            return []

        _core_ids, target_core, candidates = self._training_reconfiguration_targets(
            current_train_gpus,
            plan,
        )
        worker_ids = self._hybrid_training_prewarm_worker_ids(candidates[:delta])
        actions: list[str] = []
        for worker_id in worker_ids[:delta]:
            if self._is_hybrid_worker_running(worker_id):
                actions.append(
                    f"prewarmed_hybrid_worker_already_running:{worker_id}->{target_core}"
                )
                continue
            snapshot_path = self._prewarm_snapshot_path(worker_id, target_core)
            command = self._build_hybrid_worker_command(
                worker_id=worker_id,
                target_core_id=target_core,
                snapshot_path=snapshot_path,
                idle=True,
            )
            meta = self._launch_prewarmed_hybrid_worker(
                worker_id=worker_id,
                target_core_id=target_core,
                command=command,
                snapshot_path=snapshot_path,
            )
            actions.append(
                f"prewarm_hybrid_worker:{meta.worker_id}->{meta.target_core_id}"
            )
        return actions

    def _hybrid_training_prewarm_worker_ids(
        self,
        candidates: list[str],
    ) -> list[str]:
        cfg = self.config.global_resource_planner
        configured = [str(worker_id) for worker_id in cfg.hybrid_training_prewarm_worker_ids]
        if configured:
            return configured
        count = int(cfg.hybrid_training_prewarm_count or 0)
        if count > 0:
            return candidates[:count]
        return candidates

    def _prewarm_snapshot_path(self, worker_id: str, target_core_id: str) -> str:
        if self.train_engine is not None and hasattr(
            self.train_engine,
            "capture_elastic_state_snapshot",
        ):
            version = int(
                self.train_engine.capture_elastic_state_snapshot(
                    worker_id,
                    target_core_id,
                )
            )
            return self._snapshot_path_for_version(version)
        version = int(getattr(self.train_engine, "current_version", 0) or 0)
        return self._snapshot_path_for_version(version)

    def _is_hybrid_worker_running(self, worker_id: str) -> bool:
        proc = self._hybrid_worker_processes.get(worker_id)
        if proc is None:
            return worker_id in self._hybrid_worker_meta
        return proc.poll() is None

    def _launch_prewarmed_hybrid_worker(
        self,
        *,
        worker_id: str,
        target_core_id: str,
        command: str,
        snapshot_path: str,
    ) -> ManagedHybridWorkerProcess:
        with self._hybrid_resource_guard():
            env = os.environ.copy()
            proc = subprocess.Popen(command, shell=True, env=env, start_new_session=True)
            meta = ManagedHybridWorkerProcess(
                worker_id=worker_id,
                target_core_id=target_core_id,
                command=command,
                pid=proc.pid,
                snapshot_path=snapshot_path,
            )
            self._hybrid_worker_processes[worker_id] = proc
            self._hybrid_worker_meta[worker_id] = meta
            return meta

    def _adopt_prewarmed_hybrid_worker(
        self,
        *,
        worker_id: str,
        target_core_id: str,
        handle: Any,
        result: RuntimeReconfigurationResult,
    ) -> bool:
        if not self._hybrid_training_prewarm_enabled:
            return False
        if not self._is_hybrid_worker_running(worker_id):
            return False
        worker = handle.result(timeout=None)
        with self._hybrid_resource_guard(handle):
            meta = self._hybrid_worker_meta.get(worker_id)
            if meta is None:
                meta = ManagedHybridWorkerProcess(
                    worker_id=worker_id,
                    target_core_id=target_core_id,
                    command="prewarmed_external_worker",
                    pid=-1,
                    snapshot_path=self._snapshot_path_for_version(worker.state_version),
                    host=str(self._cluster_swap_training_slot(worker_id).get("host", "")),
                    gpus=list(self._cluster_swap_training_slot(worker_id).get("gpus", [])),
                )
            else:
                meta.target_core_id = target_core_id
                meta.snapshot_path = self._snapshot_path_for_version(worker.state_version)
            self._hybrid_worker_meta[worker_id] = meta
            result.started_hybrid_workers.append(meta)
            return True

    def wait_for_hybrid_training_tasks(self, worker_id: str | None = None) -> None:
        """Wait on this launch's published inputs, including renamed failures."""
        with self._lifecycle_lock:
            if worker_id is None:
                worker_ids = {meta.replica_id or meta.worker_id
                              for meta in self._hybrid_worker_meta.values()}
            else:
                meta = self._hybrid_worker_meta.get(worker_id)
                worker_ids = {(meta.replica_id or meta.worker_id) if meta else worker_id}
            timeout = float(self.config.global_resource_planner.hybrid_update_timeout_s)
            deadline = time.monotonic() + timeout if timeout > 0 else float("inf")
            assignments = self._hybrid_task_contexts
            for identity in worker_ids:
                owner = str(self._hybrid_context(identity).get("launch_owner", ""))
                pending = [(key, path) for key, path in assignments.items()
                           if key[:2] == (identity, owner)]
                for key, task in sorted(pending):
                    while True:
                        if (task.with_suffix(task.suffix + ".failed").exists()
                                or task.with_suffix(task.suffix + ".error").exists()):
                            raise RuntimeError(f"Hybrid training task failed before completion: {task.name}")
                        if task.with_suffix(task.suffix + ".done").exists():
                            assignments.pop(key, None)
                            break
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f"Hybrid training task completion timed out: {task.name}")
                        time.sleep(.05)

    def _retire_hybrid_worker_tasks(self, worker_id: str) -> None:
        """Retire only an exited launch's pending inputs; preserve terminals."""
        owner = str(self._hybrid_context(worker_id).get("launch_owner", ""))
        assignments = self._hybrid_task_contexts
        for key, task in list(assignments.items()):
            if key[:2] != (worker_id, owner):
                continue
            if task.exists():
                task.rename(task.with_suffix(task.suffix + ".cancelled"))
            assignments.pop(key, None)

        # Catch-up commands are small URI records, separate from training data.
        # A cancelled loader may leave one behind before its ready ACK.
        import torch
        directory = Path(self.config.global_resource_planner.hybrid_worker_task_dir)
        for command in directory.glob(f"{worker_id}.install_*.pt"):
            data = torch.load(command, map_location="cpu", weights_only=False)
            if str(data.get("launch_owner", "")) == owner:
                command.rename(command.with_suffix(command.suffix + ".cancelled"))

    def _stop_hybrid_worker_process(
        self, worker_id: str, result: RuntimeReconfigurationResult | None = None, *, park: bool = False,
    ) -> None:
        with self._lifecycle_lock:
            self._stop_hybrid_worker_process_locked(worker_id, result, park=park)

    def _hybrid_worker_exit_confirmed(self, meta, acknowledgement):
        import ipaddress

        def node_identity(host):
            try:
                return str(ipaddress.ip_address(host))
            except ValueError:
                return host.rstrip(".").split(".", 1)[0].casefold()

        if (acknowledgement.get("host") and meta.host
                and node_identity(acknowledgement["host"]) != node_identity(meta.host)):
            raise RuntimeError("Hybrid stop acknowledged a different host")

    def _stop_hybrid_worker_process_locked(
        self, worker_id: str, result: RuntimeReconfigurationResult | None = None, *, park: bool = False,
    ) -> None:
        proc = self._hybrid_worker_processes.get(worker_id)
        meta = self._hybrid_worker_meta.get(worker_id)
        if proc is None:
            if meta is not None and self._hybrid_worker_remote_control_enabled:
                from RL_Framework.infra.elastic.rollout_lending import wait_hybrid_stopped
                control_dir = self._hybrid_worker_control_dir()
                control_dir.mkdir(parents=True, exist_ok=True)
                launch_id = meta.worker_id
                replica = meta.replica_id
                if replica and replica in self._hybrid_worker_meta:
                    candidate = self._hybrid_worker_meta[replica]
                    if candidate.worker_id == replica:
                        launch_id, meta = replica, candidate
                request_id = getattr(meta, "stop_request_id", None) or uuid.uuid4().hex
                meta.stop_request_id = request_id
                outstanding = False
                for suffix in ("json", "running", "done"):
                    try:
                        record = json.loads((control_dir / f".stop_{launch_id}.{suffix}").read_text(encoding="utf-8"))
                        outstanding |= record.get("request_id") == request_id
                    except FileNotFoundError:
                        pass
                if not outstanding:
                    self._write_json_atomic(control_dir / f".stop_{launch_id}.json", {
                        "worker_id": launch_id, "host": meta.host, "pid": meta.pid,
                        "request_id": request_id,
                        "launch_owner": meta.launch_owner, "generation": meta.generation,
                        "run_id": meta.run_id, **({"park": True} if park else {}),
                    })
                acknowledgement = wait_hybrid_stopped(self, launch_id, request_id)
                released = acknowledgement.get("exited") is True or park and acknowledgement.get("parked") is True
                if acknowledgement.get("request_id") != request_id or not released:
                    raise RuntimeError("Hybrid stop did not acknowledge the owned request")
                self._hybrid_worker_exit_confirmed(meta, acknowledgement)
                self._retire_hybrid_worker_tasks(launch_id)
                # Parked processes remain owned by the node controller. A subsequent
                # loan must acquire a new generation and install the current weights.
                for alias, owned in list(self._hybrid_worker_meta.items()):
                    if owned is meta or (owned.worker_id == launch_id and owned.pid == meta.pid) or (
                        owned.replica_id == launch_id and owned.host == meta.host
                    ):
                        self._hybrid_worker_meta.pop(alias, None)
            elif meta is not None:
                raise RuntimeError(f"Hybrid worker {worker_id} has metadata but no owned process or remote controller")
            if result is not None and meta is not None:
                result.training_actions.append(f"stop_hybrid_worker_meta:{worker_id}")
            return
        from RL_Framework.infra.elastic.rollout_process import stop_owned_session
        stop_owned_session(proc, timeout=float(getattr(self.config.global_resource_planner,
            "hybrid_worker_stop_timeout_s", 30.0)))
        if meta is not None:
            self._retire_hybrid_worker_tasks(meta.replica_id or meta.worker_id)
        for alias, owned in list(self._hybrid_worker_processes.items()):
            if owned is proc:
                self._hybrid_worker_processes.pop(alias, None)
                self._hybrid_worker_meta.pop(alias, None)
        if result is not None:
            result.training_actions.append(f"stop_hybrid_worker:{worker_id}")

    def _ensure_gradient_server(self):
        with self._hybrid_resource_guard():
            self._initialize_gradient_server()

    def _initialize_gradient_server(self):
        if self.gradient_server is not None:
            return
        if self.train_engine is None:
            return
        cfg = self.config.global_resource_planner
        on_payload = getattr(self.train_engine, "enqueue_hybrid_gradient_payload", lambda payload: None)
        backend = cfg.gradient_transport_backend
        if backend in {"native_rdma", "decoupled_ring"}:
            from RL_Framework.infra.elastic.native_rdma import (
                NativeRDMAConfig,
                NativeRDMAGradientServer,
            )

            self.gradient_server = NativeRDMAGradientServer(
                host=cfg.gradient_server_host,
                port=int(cfg.gradient_server_port),
                authkey=cfg.gradient_server_authkey,
                on_payload=on_payload,
                rdma_config=NativeRDMAConfig(
                    device=cfg.native_rdma_device,
                    gid_index=int(cfg.native_rdma_gid_index),
                    ib_port=int(cfg.native_rdma_ib_port),
                    max_bytes=int(cfg.native_rdma_max_bytes),
                    chunk_bytes=int(getattr(cfg, "decoupled_ring_chunk_bytes", 16 * 1024 * 1024)),
                ),
                work_dir=cfg.hybrid_worker_task_dir,
                update_timeout=float(getattr(cfg, "hybrid_update_timeout_s", 300.0)),
            )
        else:
            from RL_Framework.infra.elastic.gradient_ipc import ElasticGradientServer

            self.gradient_server = ElasticGradientServer(
                host=cfg.gradient_server_host,
                port=int(cfg.gradient_server_port),
                authkey=cfg.gradient_server_authkey,
                on_payload=on_payload,
            )
        self.gradient_server.start()

    def _attach_train_engine_gradient_domain(self):
        if self.train_engine is None or self.elastic_pool is None:
            return
        if hasattr(self.train_engine, "set_elastic_gradient_domain"):
            self.train_engine.set_elastic_gradient_domain(
                self.elastic_pool.gradient_domain
            )

    def _launch_hybrid_worker_after_join(
        self,
        handle: Any,
        result: RuntimeReconfigurationResult | None = None,
    ) -> ManagedHybridWorkerProcess | None:
        try:
            worker = handle.result(timeout=None)
            snapshot_path = self._snapshot_path_for_version(worker.state_version)
            slot = self._cluster_swap_training_slot(worker.worker_id)
            command = self._build_hybrid_worker_command(
                worker_id=worker.worker_id,
                target_core_id=handle.target_core_id,
                snapshot_path=snapshot_path,
                host=str(slot.get("host", "")),
                gpus=[int(gpu) for gpu in slot.get("gpus", [])],
            )
            with self._hybrid_resource_guard(handle):
                env = os.environ.copy()
                proc = subprocess.Popen(command, shell=True, env=env, start_new_session=True)
                meta = ManagedHybridWorkerProcess(
                    worker_id=worker.worker_id,
                    target_core_id=handle.target_core_id,
                    command=command,
                    pid=proc.pid,
                    snapshot_path=snapshot_path,
                    host=str(slot.get("host", "")),
                    gpus=[int(gpu) for gpu in slot.get("gpus", [])],
                )
                self._hybrid_worker_processes[worker.worker_id] = proc
                self._hybrid_worker_meta[worker.worker_id] = meta
                if result is not None:
                    result.started_hybrid_workers.append(meta)
                return meta
        except Exception as exc:
            if result is not None:
                result.errors.append(f"hybrid_worker_launch_failed:{exc}")
            return None

    def _wait_hybrid_worker_ready(
        self, worker_id: str, *, state_version: int | None = None,
        replica_world_size: int | None = None, snapshot_path: str | None = None,
        target_core_id: str | None = None, timeout_s: float | None = None,
    ) -> dict[str, Any]:
        from RL_Framework.infra.elastic.readiness import snapshot_contract
        task_dir = Path(self.config.global_resource_planner.hybrid_worker_task_dir)
        meta = self._hybrid_worker_meta.get(worker_id)
        if meta is None:
            meta = next((value for value in self._hybrid_worker_meta.copy().values()
                         if value.replica_id == worker_id), None)
        if snapshot_path is None and meta is not None:
            snapshot_path = meta.snapshot_path
        if target_core_id is None and meta is not None:
            target_core_id = meta.target_core_id
        width = int(replica_world_size if replica_world_size is not None else getattr(meta, "replica_world_size", 1))
        if width <= 0:
            raise ValueError("Hybrid readiness requires positive model-lane coverage")
        contract = snapshot_contract(snapshot_path, state_version=state_version, target_core_id=target_core_id)
        control_dir = self._hybrid_worker_control_dir()
        error_path = control_dir / f".launch_{worker_id}.error"
        started_path = control_dir / f".launch_{worker_id}.started"
        # Cold startup and its first installation use the overall join budget,
        # still bounded by the pool's original deadline through the guard below.
        # A running worker's catch-up installation keeps the shorter ACK budget.
        timeout = float(
            timeout_s
            if timeout_s is not None
            else self.config.global_resource_planner.hybrid_worker_ready_timeout_s
        )
        deadline = time.monotonic() + timeout if timeout > 0 else None
        while True:
            if self._closing.is_set():
                from RL_Framework.infra.elastic.hybrid_pool import JoinCancelledError
                raise JoinCancelledError(f"Hybrid readiness cancelled during cleanup: {worker_id}")
            with self._hybrid_resource_guard():
                if error_path.exists():
                    raise RuntimeError(f"remote hybrid worker {worker_id} launch failed: {error_path.read_text(encoding='utf-8')[-1000:]}")
                proc = self._hybrid_worker_processes.get(worker_id)
                if proc is not None and proc.poll() is not None:
                    raise RuntimeError(f"hybrid worker {worker_id} exited before ready")
                receipt = owned_receipt(task_dir, worker_id, width, contract, meta)
                if receipt is not None:
                    if meta is not None and contract.get("state_kind") == "weights":
                        meta.weight_contract = contract
                    if meta is not None and started_path.exists():
                        started = json.loads(started_path.read_text(encoding="utf-8"))
                        if started.get("worker_id", worker_id) != worker_id:
                            raise RuntimeError("Hybrid launch controller returned a different worker identity")
                        meta.pid = int(started["pid"])
                    if meta is not None:
                        meta.snapshot_path = str(snapshot_path)
                    return receipt
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(f"hybrid worker {worker_id} did not acknowledge snapshot {contract['snapshot_id']} revision {contract['optimizer_revision']} on all {width} lanes after {timeout:.0f}s")
            self._closing.wait(.05)

    def _snapshot_path_for_version(self, version: int) -> str:
        if int(version) in self._snapshot_manifests:
            return self._snapshot_manifests[int(version)]
        if self.train_engine is not None and hasattr(
            self.train_engine,
            "get_elastic_state_snapshot_path",
        ):
            return str(self.train_engine.get_elastic_state_snapshot_path(version))
        state_dir = os.getenv(
            "ELASTIC_TRAINING_STATE_DIR",
            "./logs/elastic_training_state",
        )
        rank = int(getattr(self.train_engine, "rank", 0) if self.train_engine else 0)
        return str(Path(state_dir) / f"v{version}" / f"rank_{rank}.pt")

    def _build_hybrid_worker_command(
        self,
        *,
        worker_id: str,
        target_core_id: str,
        snapshot_path: str,
        worker_argv: list[str] | None = None,
        idle: bool = False,
        host: str = "",
        gpus: list[int] | None = None,
        replica_id: str = "",
        replica_rank: int = 0,
        replica_world_size: int = 1,
    ) -> str:
        cfg = self.config.global_resource_planner
        if self._hybrid_worker_launch_enabled:
            config_path = self._coordination_dir() / f"hybrid-config-{self._active_runtime_coord_id or 'in-step'}.yaml"
            config_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = config_path.with_name(f".{config_path.name}.{uuid.uuid4().hex}.tmp")
            self.config.to_yaml(str(temporary))
            temporary.replace(config_path)
            cfg.hybrid_worker_config_path = str(config_path)
        endpoint = self.gradient_server.endpoint
        gradient_host = cfg.gradient_server_public_host or endpoint.host
        rl_root = Path(__file__).resolve().parents[2]
        template = cfg.hybrid_worker_command_template
        assigned_gpus = [int(gpu) for gpu in (gpus or [])]
        cuda_visible_devices = ",".join(str(gpu) for gpu in assigned_gpus)
        values = {
            "python": shlex.quote(cfg.hybrid_worker_python or sys.executable),
            "rl_framework_path": shlex.quote(str(rl_root)),
            "gradient_transport_backend": shlex.quote(cfg.gradient_transport_backend),
            "worker_id": shlex.quote(worker_id),
            "replica_id": shlex.quote(replica_id or worker_id),
            "replica_rank": int(replica_rank),
            "replica_world_size": int(replica_world_size),
            "target_core_id": shlex.quote(target_core_id),
            "snapshot_path": shlex.quote(snapshot_path),
            "host": shlex.quote(host),
            "gpus": cuda_visible_devices,
            "cuda_visible_devices": shlex.quote(cuda_visible_devices),
            "worker_mode": shlex.quote(cfg.hybrid_worker_mode),
            "worker_config": shlex.quote(
                cfg.hybrid_worker_config_path
                or os.environ.get("RUNTIME_CONFIG", os.environ.get("CONFIG_PATH", ""))
            ),
            "gradient_endpoint_dir": shlex.quote(str(Path(
                cfg.hybrid_worker_endpoint_dir
                or cfg.hybrid_worker_task_dir
            ) / "core_endpoints")),
            "replica_gpus": len(assigned_gpus) or int(replica_world_size),
            "gradient_host": shlex.quote(gradient_host),
            "gradient_port": endpoint.port,
            "authkey": shlex.quote(endpoint.authkey),
            "task_dir": shlex.quote(cfg.hybrid_worker_task_dir),
            "idle_flag": "--idle" if idle else "",
            "native_rdma_device": shlex.quote(cfg.native_rdma_device),
            "native_rdma_gid_index": int(cfg.native_rdma_gid_index),
            "native_rdma_ib_port": int(cfg.native_rdma_ib_port),
            "native_rdma_max_bytes": int(cfg.native_rdma_max_bytes),
        }
        if template:
            return template.format(**values)
        env_prefix = ""
        if cuda_visible_devices:
            env_prefix = f"CUDA_VISIBLE_DEVICES={values['cuda_visible_devices']} "
        worker_script = f"{values['rl_framework_path']}/scripts/elastic_hybrid_worker.py"
        launcher = ""
        # MCore initializes env:// even for TP1; torchrun supplies an isolated
        # rank/rendezvous environment for every complete Hybrid replica.
        if cfg.hybrid_worker_mode == "megatron_core":
            launcher = f"{values['python']} -m torch.distributed.run --standalone --nproc_per_node={values['replica_gpus']} "
        else:
            launcher = f"{values['python']} "
        arguments = (
            f"--worker-id {values['worker_id']} "
            f"--replica-id {values['replica_id']} "
            f"--replica-rank {values['replica_rank']} "
            f"--replica-world-size {values['replica_world_size']} "
            f"--target-core-id {values['target_core_id']} "
            f"--snapshot-path {values['snapshot_path']} "
            f"--gradient-host {values['gradient_host']} "
            f"--gradient-port {values['gradient_port']} "
            f"--worker-mode {values['worker_mode']} "
            f"--config {values['worker_config']} "
            f"--gradient-endpoint-dir {values['gradient_endpoint_dir']} "
            f"--authkey {values['authkey']} "
            f"--task-dir {values['task_dir']} "
            f"--gradient-transport {values['gradient_transport_backend']} "
            f"{values['idle_flag']} "
            f"--native-rdma-device {values['native_rdma_device']} "
            f"--native-rdma-gid-index {values['native_rdma_gid_index']} "
            f"--native-rdma-ib-port {values['native_rdma_ib_port']} "
            f"--native-rdma-max-bytes {values['native_rdma_max_bytes']}"
        )
        if gradient_only_workers(self.config):
            arguments += " --gradient-only --parkable"
            if worker_argv is not None:
                worker_argv.extend(shlex.split(arguments))
        return f"{env_prefix}{launcher}{worker_script} {arguments}"

    @staticmethod
    def _role_name(role: Any) -> str:
        return str(getattr(role, "value", role))

    def _stop_managed_rollout_processes(self) -> list[ManagedRolloutProcess]:
        stopped: list[ManagedRolloutProcess] = []
        for instance_id in list(self._process_meta):
            stopped.extend(self._stop_rollout_process(instance_id))
        return stopped

    def _adopt_existing_rollout_processes(self) -> None:
        """Track already configured rollout endpoints as externally managed.

        Slurm launchers often start vLLM outside the Python trainer.  Adopting
        those endpoints lets the diff planner keep unchanged slots without ever
        sending signals to processes it does not own.
        """
        cfgs = getattr(self.rollout_engine, "instance_configs", None)
        if not cfgs or self._process_meta:
            return
        if not self.config.global_resource_planner.runtime_adopt_existing_rollout_processes:
            return
        registry = self._load_rollout_pid_registry()
        for idx, cfg in enumerate(cfgs):
            instance_id = str(cfg.get("instance_id") or f"adopted_{idx}")
            host = str(cfg.get("host") or self.config.heterogeneous_rollout.vllm_host)
            if host == "0.0.0.0":
                host = "127.0.0.1"
            registry_meta = registry.get(instance_id, {})
            meta = ManagedRolloutProcess(
                instance_id=instance_id,
                command="",
                pid=int(registry_meta.get("pid", -1)),
                gpus=list(registry_meta.get("gpus") or cfg.get("gpu_ids") or []),
                port=int(
                    registry_meta.get(
                        "port",
                        cfg.get(
                            "port",
                            self.config.heterogeneous_rollout.vllm_base_port + idx,
                        ),
                    )
                ),
                host=str(registry_meta.get("host") or host),
                tp=int(registry_meta.get("tp", cfg.get("tp_degree", 1))),
                adopted=True,
                log_path=str(registry_meta.get("log_path") or ""),
            )
            self._process_meta[instance_id] = meta

    def _load_rollout_pid_registry(self) -> dict[str, dict[str, Any]]:
        path = (
            self.config.global_resource_planner.runtime_rollout_pid_registry_path
            or os.getenv("GRP_ROLLOUT_PID_REGISTRY_PATH", "")
        )
        if not path:
            return {}
        registry_path = Path(path)
        if not registry_path.exists():
            return {}
        registry: dict[str, dict[str, Any]] = {}
        for line in registry_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            instance_id = str(payload.get("instance_id") or "")
            if instance_id:
                registry[instance_id] = payload
        return registry

    def _reconfigure_rollout_processes(
        self,
        plan: GlobalResourcePlan,
        *,
        strategy_override: str | None = None,
    ) -> tuple[list[ManagedRolloutProcess], list[ManagedRolloutProcess]]:
        self._rollout_engine_reconfigured = False
        strategy = (
            strategy_override
            or self.config.global_resource_planner.runtime_rollout_reconfigure_strategy
        )
        if strategy == "restart_all":
            stopped = self._stop_managed_rollout_processes()
            self._sleep_after_rollout_stop(stopped)
            started = self._start_rollout_processes(plan)
            self._reconfigure_rollout_engine(plan, wait_ready=True)
            self._rollout_engine_reconfigured = True
            return stopped, started
        if strategy == "blue_green":
            return self._blue_green_reconfigure_rollout_processes(plan)
        if strategy == "cluster_swap":
            return self._cluster_swap_reconfigure_rollout_processes(plan)

        # Keep diff semantics, but use a blue-green ordering.  Async rollout
        # requests may still be in flight even after dispatcher drain, so
        # stopping old vLLM endpoints before the logical cutover can disconnect
        # requests that already selected an old endpoint.
        return self._blue_green_reconfigure_rollout_processes(plan)

    def _cluster_swap_reconfigure_rollout_processes(
        self,
        plan: GlobalResourcePlan,
    ) -> tuple[list[ManagedRolloutProcess], list[ManagedRolloutProcess]]:
        """Reconfigure rollout using only GPUs handed between live clusters."""

        desired = {
            meta.instance_id: meta
            for meta in self._desired_rollout_processes(plan)
        }
        stopped: list[ManagedRolloutProcess] = []
        started: list[ManagedRolloutProcess] = []
        satisfied_current: set[str] = set()
        satisfied_desired: set[str] = set()

        for instance_id, current in list(self._process_meta.items()):
            wanted = desired.get(instance_id)
            if wanted is not None and self._same_rollout_process(current, wanted):
                satisfied_current.add(instance_id)
                satisfied_desired.add(instance_id)
                continue

        for wanted_id, wanted in desired.items():
            if wanted_id in satisfied_desired:
                continue
            match_id = next(
                (
                    current_id
                    for current_id, current in self._process_meta.items()
                    if current_id not in satisfied_current
                    and self._same_rollout_process(current, wanted)
                ),
                None,
            )
            if match_id is not None:
                self._adopt_rollout_process_identity(match_id, wanted)
                satisfied_current.add(wanted_id)
                satisfied_desired.add(wanted_id)

        for instance_id, current in list(self._process_meta.items()):
            if instance_id in satisfied_desired:
                continue
            wanted = desired.get(instance_id)
            if wanted is not None and self._same_rollout_process(current, wanted):
                continue
            stopped.extend(self._stop_rollout_process(instance_id))

        self._sleep_after_rollout_stop(stopped)

        for instance_id, wanted in desired.items():
            current = self._process_meta.get(instance_id)
            if current is not None and self._same_rollout_process(current, wanted):
                continue
            started_meta = self._start_one_rollout_process(wanted)
            started.append(started_meta)
            self._wait_rollout_process_start_ready(started_meta)

        self._reconfigure_rollout_engine(plan, wait_ready=bool(started))
        self._rollout_engine_reconfigured = True
        return stopped, started

    def _adopt_rollout_process_identity(
        self,
        old_instance_id: str,
        wanted: ManagedRolloutProcess,
    ) -> ManagedRolloutProcess:
        current = self._process_meta.pop(old_instance_id)
        proc = self._processes.pop(old_instance_id, None)
        adopted = ManagedRolloutProcess(
            instance_id=wanted.instance_id,
            command=wanted.command or current.command,
            pid=current.pid,
            gpus=list(current.gpus),
            port=current.port,
            host=current.host,
            tp=current.tp,
            adopted=current.adopted,
            log_path=current.log_path or wanted.log_path,
        )
        self._process_meta[wanted.instance_id] = adopted
        if proc is not None:
            self._processes[wanted.instance_id] = proc
        return adopted

    def _prewarm_rollout_processes(
        self,
        plan: GlobalResourcePlan,
    ) -> tuple[list[ManagedRolloutProcess], list[ManagedRolloutProcess]]:
        """Start the target rollout pool before pausing traffic.

        New or changed instances are launched on spare ports so they can load
        weights and pass health checks while existing endpoints keep serving.
        The actual traffic cutover is finished later by
        ``_finish_prewarmed_rollout_cutover`` inside the short paused window.
        """

        desired = [
            meta for meta in self._desired_rollout_processes(plan)
        ]
        current = dict(self._process_meta)
        current_ports = {meta.port for meta in current.values()}
        desired_ports = {meta.port for meta in desired}
        next_spare_port = max(
            current_ports
            | desired_ports
            | {int(self.config.heterogeneous_rollout.vllm_base_port)}
        ) + 1
        started: list[ManagedRolloutProcess] = []
        to_stop: list[str] = []

        for instance_id, meta in current.items():
            wanted = next(
                (item for item in desired if item.instance_id == instance_id),
                None,
            )
            if wanted is None or not self._same_rollout_process(meta, wanted):
                to_stop.append(instance_id)

        for wanted in desired:
            existing = current.get(wanted.instance_id)
            if existing is not None and self._same_rollout_process(existing, wanted):
                continue
            wanted.port = next_spare_port
            next_spare_port += 1
            self._set_config_instance_port(wanted.instance_id, wanted.port)
            wanted.command = self._command_for_instance_id(
                wanted.instance_id,
                wanted.port,
            )
            started_meta = self._start_one_rollout_process(wanted)
            self._wait_rollout_process_start_ready(started_meta)
            started.append(started_meta)

        self._prewarmed_rollout_to_stop = to_stop
        return [], started

    def _finish_prewarmed_rollout_cutover(
        self,
        plan: GlobalResourcePlan,
    ) -> tuple[list[ManagedRolloutProcess], list[ManagedRolloutProcess]]:
        stopped: list[ManagedRolloutProcess] = []
        self._reconfigure_rollout_engine(plan, wait_ready=True)
        self._rollout_engine_reconfigured = True
        to_stop = list(self._prewarmed_rollout_to_stop)
        if to_stop or self._blue_green_old_processes:
            self._sleep_before_rollout_stop()
        for instance_id in to_stop:
            stopped.extend(self._stop_rollout_process(instance_id))
        for old_meta, old_proc in list(self._blue_green_old_processes):
            stopped.extend(self._stop_process_meta(old_meta, old_proc))
        self._blue_green_old_processes = []
        self._prewarmed_rollout_to_stop = []
        return stopped, []

    def _blue_green_reconfigure_rollout_processes(
        self,
        plan: GlobalResourcePlan,
    ) -> tuple[list[ManagedRolloutProcess], list[ManagedRolloutProcess]]:
        """Preserve blue-green overlap only when replacements use different GPUs."""

        desired_processes = list(self._desired_rollout_processes(plan))
        desired = {meta.instance_id: meta for meta in desired_processes}
        if len(desired) != len(desired_processes):
            raise ValueError('Blue-green rollout targets require distinct instance IDs')
        stopped: list[ManagedRolloutProcess] = []
        started: list[ManagedRolloutProcess] = []
        to_stop: list[str] = []

        used_ports = {meta.port for meta in self._process_meta.values()}
        # A spare port must also avoid new services not processed yet.
        next_spare_port = max(
            used_ports | {meta.port for meta in desired.values()}
            | {int(self.config.heterogeneous_rollout.vllm_base_port)}
        ) + 1
        used_ports_by_instance = {
            meta.port: instance_id
            for instance_id, meta in self._process_meta.items()
        }

        for instance_id, current in list(self._process_meta.items()):
            wanted = desired.get(instance_id)
            if wanted is None:
                to_stop.append(instance_id)
                continue
            if self._same_rollout_process(current, wanted):
                continue
            if wanted.port in used_ports:
                wanted.port = next_spare_port
                next_spare_port += 1
                self._set_config_instance_port(instance_id, wanted.port)
                wanted.command = self._command_for_instance_id(instance_id, wanted.port)
            to_stop.append(instance_id)

        starting = []
        for instance_id, wanted in desired.items():
            current = self._process_meta.get(instance_id)
            if current is not None and self._same_rollout_process(current, wanted):
                continue
            owner = used_ports_by_instance.get(wanted.port)
            if owner is not None and owner != instance_id:
                wanted.port = next_spare_port
                next_spare_port += 1
                self._set_config_instance_port(instance_id, wanted.port)
                wanted.command = self._command_for_instance_id(instance_id, wanted.port)
                used_ports.add(wanted.port)
            starting.append(wanted)

        def physical_gpus(meta):
            host = meta.host or '127.0.0.1'
            if host in {'localhost', '0.0.0.0', '127.0.0.1', '::', '::1'}:
                host = '127.0.0.1'
            return {(host, int(gpu)) for gpu in meta.gpus}

        unchanged = set(desired) - {meta.instance_id for meta in starting}
        desired_owners = {}
        for wanted in desired.values():
            for slot in physical_gpus(wanted):
                owner = desired_owners.get(slot)
                if owner is not None:
                    if owner in unchanged or wanted.instance_id in unchanged:
                        raise ValueError(f'Blue-green target overlaps an unchanged rollout: {owner}, {wanted.instance_id}, {slot}')
                    raise ValueError(f'Blue-green desired rollout GPU overlap: {owner}, {wanted.instance_id}, {slot}')
                desired_owners[slot] = wanted.instance_id
        starting_slots = set().union(*(physical_gpus(meta) for meta in starting))
        stop_before_start = [identity for identity in to_stop
            if physical_gpus(self._process_meta[identity]) & starting_slots]
        if stop_before_start and not getattr(
            self.config.global_resource_planner, 'runtime_drain_before_reconfigure', True
        ):
            raise RuntimeError('Overlapping rollout GPUs require drain before blue-green reconfiguration')
        # A spare port does not provide spare GPU memory. The normal runtime
        # transaction has drained this pool before entering this path; release
        # only replaced physical owners, leaving survivor processes untouched.
        for identity in stop_before_start:
            released = self._stop_rollout_process(identity)
            if not released:
                raise RuntimeError(f'Blue-green retirement did not confirm process exit: {identity}')
            stopped.extend(released)
        to_stop = [identity for identity in to_stop if identity not in stop_before_start]
        self._sleep_after_rollout_stop(stopped)

        for wanted in starting:
            started.append(self._start_one_rollout_process(wanted))
            self._wait_rollout_process_start_ready(wanted)

        self._reconfigure_rollout_engine(plan, wait_ready=True)
        self._rollout_engine_reconfigured = True
        if to_stop or self._blue_green_old_processes:
            self._sleep_before_rollout_stop()

        for instance_id in to_stop:
            current = self._process_meta.get(instance_id)
            if current is not None and any(p.instance_id == instance_id for p in started):
                # _start_one_rollout_process replaces metadata with the new process.
                # Stop only the old adopted/external process through its saved handle.
                continue
            stopped.extend(self._stop_rollout_process(instance_id))

        # Stop old same-id processes that were replaced before metadata changed.
        for old_meta, old_proc in list(self._blue_green_old_processes):
            stopped.extend(self._stop_process_meta(old_meta, old_proc))
        self._blue_green_old_processes = []
        return stopped, started

    def _start_rollout_processes(
        self,
        plan: GlobalResourcePlan,
    ) -> list[ManagedRolloutProcess]:
        started: list[ManagedRolloutProcess] = []
        for meta in self._desired_rollout_processes(plan):
            started_meta = self._start_one_rollout_process(meta)
            started.append(started_meta)
        for started_meta in started:
            self._wait_rollout_process_start_ready(started_meta)
        return started

    def _desired_rollout_processes(
        self,
        plan: GlobalResourcePlan,
    ) -> list[ManagedRolloutProcess]:
        del plan
        hetero = self.config.heterogeneous_rollout
        base_port = int(hetero.vllm_base_port)
        desired: list[ManagedRolloutProcess] = []
        for idx, inst in enumerate(hetero.instances):
            port = int(inst.port) if inst.port else base_port + idx
            host = inst.host or hetero.vllm_host
            if host == "0.0.0.0":
                host = "127.0.0.1"
            desired.append(ManagedRolloutProcess(
                instance_id=inst.instance_id or f"grp_tp{inst.tp}_{idx}",
                command=self._build_vllm_command(inst, port),
                pid=0,
                gpus=list(inst.gpus),
                port=port,
                host=host,
                tp=int(inst.tp),
                log_path=self._rollout_log_path(inst.instance_id or f"grp_tp{inst.tp}_{idx}"),
            ))
        return desired

    def _start_one_rollout_process(
        self,
        meta: ManagedRolloutProcess,
    ) -> ManagedRolloutProcess:
        old = self._process_meta.get(meta.instance_id)
        if old is not None and not self._same_rollout_process(old, meta):
            self._blue_green_old_processes.append((old, self._processes.get(meta.instance_id)))
        env = self._rollout_launch_env(meta)
        stdout = None
        log_handle = None
        if meta.log_path:
            Path(meta.log_path).parent.mkdir(parents=True, exist_ok=True)
            log_handle = open(meta.log_path, "a", encoding="utf-8")
            log_handle.write(
                f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
                f"starting {meta.instance_id} host={meta.host} port={meta.port} "
                f"tp={meta.tp} gpus={meta.gpus}\n{meta.command}\n"
            )
            log_handle.flush()
            stdout = log_handle
        try:
            from RL_Framework.infra.elastic.rollout_process import launch_rollout_process
            proc = launch_rollout_process(
                meta, env,
                stdout=stdout,
                control_dir=self.config.rollout_weight_sync_control_dir,
            )
        finally:
            if log_handle is not None:
                log_handle.close()
        started = ManagedRolloutProcess(
            instance_id=meta.instance_id,
            command=meta.command,
            pid=proc.pid,
            gpus=list(meta.gpus),
            port=meta.port,
            host=meta.host,
            tp=meta.tp,
            adopted=False,
            log_path=meta.log_path,
        )
        self._processes[started.instance_id] = proc
        self._process_meta[started.instance_id] = started
        return started

    def _rollout_launch_env(self, meta: ManagedRolloutProcess) -> dict[str, str]:
        env = os.environ.copy()
        for key in self._TRAIN_DISTRIBUTED_ENV_KEYS:
            env.pop(key, None)
        for key in tuple(env):
            if key.startswith('TORCHELASTIC_'):
                env.pop(key)
        devices = ",".join(str(gpu) for gpu in meta.gpus)
        env["PLANNED_CUDA_VISIBLE_DEVICES"] = devices
        env["CUDA_VISIBLE_DEVICES"] = devices
        env["RL_FRAMEWORK_ROLE"] = "runtime_rollout"
        env["LIBRA_INSTANCE_ID"] = meta.instance_id
        env["LIBRA_SERVICE_LABEL"] = meta.instance_id
        env["LIBRA_EXPECTED_TP_SIZE"] = str(meta.tp)
        env.setdefault("LIBRA_CAPTURE_BEHAVIOR", "0")
        if getattr(self.config, "grpo_objective", "legacy") == "decoupled":
            env["LIBRA_CAPTURE_BEHAVIOR"] = "1"
        env.setdefault("LIBRA_CHECK_PREFIX_CACHE", "1")
        env.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
        backend = str(self.config.heterogeneous_rollout.scheduling.cmlfq_kv_backend)
        if backend == "cpu_offload":
            directory = str(Path(self.config.rollout_weight_sync_control_dir) / "kv-store")
            env["LIBRA_KV_STORAGE_PATH"] = os.environ.get("LIBRA_KV_STORAGE_PATH", directory)
        return env

    def _stop_rollout_process(self, instance_id: str) -> list[ManagedRolloutProcess]:
        meta = self._process_meta.get(instance_id)
        if meta is None:
            return []
        proc = self._processes.get(instance_id)
        self._stop_process_meta(meta, proc)
        # Retain ownership on a failed stop: a retry must still be able to find
        # the live service, and its GPUs cannot yet be lent to training.
        self._processes.pop(instance_id, None)
        self._process_meta.pop(instance_id, None)
        return [meta]

    def _stop_process_meta(
        self,
        meta: ManagedRolloutProcess,
        proc: subprocess.Popen | None,
    ) -> list[ManagedRolloutProcess]:
        if meta.adopted or proc is None:
            template = self.config.global_resource_planner.vllm_stop_command_template
            if template:
                self._run_external_stop(meta)
            elif meta.pid > 0:
                self._terminate_external_pid(meta)
            else:
                raise RuntimeError(f"No process ownership or stop command for rollout {meta.instance_id}")
        else:
            from RL_Framework.infra.elastic.rollout_process import stop_rollout_process
            timeout = float(self.config.global_resource_planner.vllm_stop_timeout_s)
            stop_rollout_process(proc, meta, timeout=timeout,
                                 control_dir=self.config.rollout_weight_sync_control_dir)
        grants = getattr(self, '_rollout_return_grants', {})
        if grants.pop(meta.instance_id, None) is not None:
            trainer = getattr(self, 'trainer', None)
            if trainer is not None:
                getattr(trainer, '_restored_rollouts_pending_publication', set()).discard(meta.instance_id)
                getattr(trainer, '_rollout_unavailable_ids', set()).discard(meta.instance_id)
        return [meta]

    @staticmethod
    def _same_rollout_process(
        a: ManagedRolloutProcess,
        b: ManagedRolloutProcess,
    ) -> bool:
        return (
            a.host == b.host
            and a.port == b.port
            and a.tp == b.tp
            and list(a.gpus) == list(b.gpus)
        )

    def _rollout_log_path(self, instance_id: str) -> str:
        log_dir = self.config.global_resource_planner.runtime_rollout_log_dir
        if not log_dir:
            log_dir = os.path.join(self.config.log_dir, "runtime_rollout")
        return str(Path(log_dir) / f"{instance_id}.log")

    def _set_config_instance_port(self, instance_id: str, port: int) -> None:
        for inst in self.config.heterogeneous_rollout.instances:
            if (inst.instance_id or "") == instance_id:
                inst.port = int(port)
                return

    def _command_for_instance_id(self, instance_id: str, port: int) -> str:
        for inst in self.config.heterogeneous_rollout.instances:
            if (inst.instance_id or "") == instance_id:
                return self._build_vllm_command(inst, port)
        raise KeyError(instance_id)

    def _reconfigure_rollout_engine(
        self,
        plan: GlobalResourcePlan,
        *,
        wait_ready: bool,
    ) -> None:
        if (
            not self.config.global_resource_planner.apply_to_runtime
            or self.rollout_engine is None
            or not hasattr(self.rollout_engine, "reconfigure_from_plan")
        ):
            return
        self.rollout_engine.reconfigure_from_plan(plan, self.config)
        if wait_ready and hasattr(self.rollout_engine, "wait_for_ready"):
            held = {meta.instance_id for meta in (getattr(self, "_lent_rollout", None) or {}).get("engines", ())}
            self.rollout_engine.wait_for_ready(
                timeout=self.config.global_resource_planner.vllm_ready_timeout_s,
                **({"exclude_ids": held} if held else {}),
            )

    def _run_external_stop(self, meta: ManagedRolloutProcess) -> None:
        template = self.config.global_resource_planner.vllm_stop_command_template
        if not template:
            return
        values = {
            "instance_id": shlex.quote(meta.instance_id),
            "host": shlex.quote(meta.host),
            "port": meta.port,
            "tp": meta.tp,
            "gpus": ",".join(str(g) for g in meta.gpus),
            "pid": meta.pid,
        }
        command = template.format(**values)
        log_path = meta.log_path or self._rollout_log_path(meta.instance_id)
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as log_handle:
            log_handle.write(
                f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
                f"stopping {meta.instance_id} host={meta.host} port={meta.port} "
                f"tp={meta.tp} gpus={meta.gpus}\n{command}\n"
            )
            log_handle.flush()
            try:
                completed = subprocess.run(
                    command,
                    shell=True,
                    check=False,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    timeout=(float(self.config.global_resource_planner.vllm_stop_timeout_s) or None),
                )
                log_handle.write(
                    f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
                    f"stop exit_code={completed.returncode}\n"
                )
                if completed.returncode != 0:
                    raise RuntimeError(f"rollout stop failed for {meta.instance_id}: exit_code={completed.returncode}")
            except subprocess.TimeoutExpired as exc:
                log_handle.write(
                    f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] stop timeout\n"
                )

                raise TimeoutError(f"rollout stop timed out for {meta.instance_id}") from exc

    def _wait_rollout_process_start_ready(self, meta: ManagedRolloutProcess) -> None:
        planner_cfg = self.config.global_resource_planner
        if not planner_cfg.runtime_wait_rollout_process_start_ready:
            return
        timeout = float(planner_cfg.vllm_ready_timeout_s)
        url = f"http://{meta.host}:{meta.port}/health"
        deadline = time.time() + timeout
        log_path = meta.log_path or self._rollout_log_path(meta.instance_id)
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as log_handle:
            log_handle.write(
                f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
                f"waiting for health {url}\n"
            )
            log_handle.flush()
            while time.time() < deadline:
                proc = self._processes.get(meta.instance_id)
                if proc is not None and proc.poll() is not None:
                    raise RuntimeError(
                        f"rollout process {meta.instance_id} exited before ready"
                    )
                try:
                    with urllib.request.urlopen(url, timeout=2.0) as response:
                        if 200 <= int(response.status) < 300:
                            log_handle.write(
                                f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
                                f"health ready {url}\n"
                            )
                            return
                except (OSError, urllib.error.URLError):
                    time.sleep(5.0)
            raise TimeoutError(
                f"rollout process {meta.instance_id} not ready after {timeout:.0f}s"
            )

    def _sleep_after_rollout_stop(self, stopped: list[ManagedRolloutProcess]) -> None:
        if not stopped:
            return
        grace_s = float(self.config.global_resource_planner.runtime_post_rollout_stop_grace_s)
        if grace_s > 0:
            time.sleep(grace_s)

    def _sleep_before_rollout_stop(self) -> None:
        grace_s = float(self.config.global_resource_planner.runtime_post_rollout_stop_grace_s)
        if grace_s > 0:
            time.sleep(grace_s)

    def _terminate_external_pid(self, meta: ManagedRolloutProcess) -> None:
        from RL_Framework.infra.elastic.rollout_process import stop_adopted_rollout
        stop_adopted_rollout(
            meta, env=self._rollout_launch_env(meta),
            timeout=float(self.config.global_resource_planner.vllm_stop_timeout_s),
            control_dir=self.config.rollout_weight_sync_control_dir,
        )

    def _write_rollout_manifest(
        self,
        plan: GlobalResourcePlan,
        *,
        phase: str,
    ) -> None:
        path = self.config.global_resource_planner.runtime_rollout_manifest_path
        if not path:
            return
        payload = {
            "phase": phase,
            "run_id": self.runtime_run_id,
            "coord_id": self._active_runtime_coord_id,
            "updated_at": time.time(),
            "plan": plan.to_dict(),
            "instances": [
                {
                    "instance_id": inst.instance_id,
                    "tp": inst.tp,
                    "gpus": list(inst.gpus),
                    "host": inst.host or self.config.heterogeneous_rollout.vllm_host,
                    "port": int(inst.port or (self.config.heterogeneous_rollout.vllm_base_port + idx)),
                }
                for idx, inst in enumerate(self.config.heterogeneous_rollout.instances)
            ],
            "managed": [vars(meta) for meta in self._process_meta.values()],
        }
        manifest_path = Path(path)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        tmp_path.replace(manifest_path)

    def _build_vllm_command(self, inst: Any, port: int) -> str:
        planner_cfg = self.config.global_resource_planner
        template = planner_cfg.vllm_launch_command_template
        host = inst.host or self.config.heterogeneous_rollout.vllm_host
        max_model_len = self.config.heterogeneous_rollout.max_model_len or self.config.max_seq_length
        public_host = host if host != "0.0.0.0" else "127.0.0.1"
        module = os.environ.get("VLLM_SERVER_MODULE") or "RL_Framework.scripts.vllm_hot_reload_api_server"
        control = str(self.config.rollout_weight_sync_control_dir or
                      Path(self.config.log_dir) / "rollout_weight_sync")
        instance_id = str(inst.instance_id or f"tp{inst.tp}_{port}")
        devices = ",".join(str(gpu) for gpu in inst.gpus)
        sleep_flag = ("--enable-sleep-mode" if gradient_only_workers(self.config)
                      and (not planner_cfg.tp4_loan_target or instance_id == planner_cfg.tp4_loan_target) else "")
        values = dict(python=shlex.quote(sys.executable), instance_id=shlex.quote(instance_id),
            model_path=shlex.quote(self.config.model_path), initial_model=shlex.quote(self.config.model_path),
            host=shlex.quote(host), public_host=shlex.quote(public_host), port=port, tp=inst.tp,
            gpus=devices, devices=devices, device_visible_env="CUDA_VISIBLE_DEVICES",
            vllm_module=shlex.quote(module), max_model_len=max_model_len,
            gpu_memory_utilization=self.config.heterogeneous_rollout.gpu_memory_utilization,
            health_url=shlex.quote(f"http://{public_host}:{port}/health"),
            local_health_url=shlex.quote(f"http://127.0.0.1:{port}/health"),
            sleep_mode_flag=sleep_flag,
            control_dir=shlex.quote(control), log_path=shlex.quote(self._rollout_log_path(instance_id)))
        if template:
            # Keep explicit site templates, but placement remains the launch
            # helper's responsibility for default local commands.
            command = template.format(**values)
            if getattr(self.config, "grpo_objective", "legacy") == "decoupled":
                return shlex.join(["env", "LIBRA_CAPTURE_BEHAVIOR=1", "bash", "-c", command])
            return command
        if (len(inst.gpus) != int(inst.tp) or len(set(inst.gpus)) != len(inst.gpus)
                or any(int(gpu) < 0 for gpu in inst.gpus)):
            raise ValueError("Rollout TP workers must own distinct assigned node GPU IDs")
        server = [sys.executable, "-m", module, "--model", "__MODEL_PATH__",
            "--served-model-name", self.config.model_path, "--host", "0.0.0.0", "--port", str(port),
            "--tensor-parallel-size", str(inst.tp), "--max-model-len", str(max_model_len),
            "--dtype", "bfloat16", "--gpu-memory-utilization", str(values["gpu_memory_utilization"]),
            "--max-num-seqs", str(self.config.max_concurrent_rollouts), "--seed", str(self.config.seed),
            "--worker-extension-cls", "RL_Framework.vllm_hot_reload.InplaceReloadWorkerExtension",
            "--enforce-eager", "--trust-remote-code", "--disable-log-requests"]
        if sleep_flag:
            server.append(sleep_flag)
        backend = str(self.config.heterogeneous_rollout.scheduling.cmlfq_kv_backend)
        if backend == "cpu_offload":
            storage = os.environ.get("LIBRA_KV_STORAGE_PATH") or str(Path(control) / "kv-store")
            server += ["--kv-transfer-config", json.dumps(dict(
                kv_connector="LibraCPUOffloadConnector", kv_role="kv_both",
                kv_connector_module_path="RL_Framework.infra.scheduling.vllm_cpu_offload",
                kv_connector_extra_config=dict(storage_path=storage)), separators=(",", ":"))]
        supervisor = [sys.executable, "-m", "RL_Framework.scripts.restartable_vllm_server",
            "--instance-id", instance_id, "--control-dir", control,
            "--health-url", f"http://127.0.0.1:{port}/health", "--initial-model", self.config.model_path,
            "--ready-timeout", str(planner_cfg.vllm_ready_timeout_s),
            "--reload-method", "inplace", "--reload-strategy", "parallel", "--", *server]
        environment = ["env", "CUDA_VISIBLE_DEVICES=" + devices]
        if getattr(self.config, "grpo_objective", "legacy") == "decoupled":
            environment.append("LIBRA_CAPTURE_BEHAVIOR=1")
        return shlex.join([*environment, *supervisor])

    def close(self):
        """Fence late callbacks, then stop every resource already committed.

        This waits for launch/register critical sections, not arbitrary join
        Futures (which can be waiting on external snapshot/readiness work).
        A failed cleanup raises and retains ownership for a subsequent retry.
        """
        # Stop admitting new reservations even while an earlier launch commit
        # owns the gate. That commit must finish registration before we scan.
        self._closing.set()
        loan = getattr(self, "_in_step_loan", None)
        if loan is not None and loan.starter is not None:
            loan.starter.exception()
        with self._lifecycle_lock:
            if self._closed:
                return
            errors = []
            with self._pending_activation_lock:
                for request in self._pending_activations.values():
                    request["error"] = "EHP activation cancelled during cleanup"
                    request["event"].set()
                self._pending_activations.clear()
            with self._pending_hybrid_join_lock:
                for replica_id, handle in list(self._pending_hybrid_joins.items()):
                    self._track_retired_hybrid_join(replica_id, handle)
            if self.elastic_pool is not None:
                try:
                    self.elastic_pool.close()
                except Exception as exc:
                    errors.append(exc)
            with self._pending_hybrid_join_lock:
                self._pending_hybrid_joins.clear()
                self._pending_hybrid_join_started_at.clear()
            worker_ids = set(self._hybrid_worker_processes) | set(self._hybrid_worker_meta)
            for worker_id in sorted(worker_ids):
                try:
                    self._stop_hybrid_worker_process(worker_id)
                    self._snapshot_stop_pending.discard(worker_id)
                except Exception as exc:
                    errors.append(exc)
            try:
                self._stop_managed_rollout_processes()
            except Exception as exc:
                errors.append(exc)
            if self.gradient_server is not None:
                try:
                    self.gradient_server.close()
                    self.gradient_server = None
                except Exception as exc:
                    errors.append(exc)
            if errors:
                raise RuntimeError("runtime shutdown cleanup failed: " + "; ".join(map(str, errors))) from errors[0]
            self._closed = True

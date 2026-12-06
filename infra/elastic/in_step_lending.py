"""Hand reserved rollout services to same-revision Hybrid replicas."""

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import torch.distributed as dist

from .core_reconfiguration import _run_operation
from .rollout_lending import cancel_reserved_routes, lend_rollout
from .weight_refresh import ready_held_workers


def publication_owns_routes(trainer):
    if not getattr(trainer, "_stream_publication_active", False):
        return False
    publication = trainer._stream_publication
    receipt = getattr(trainer, "last_publication", None)
    return publication is None or not receipt or receipt.get("snapshot_id") != publication.snapshot


def reserve_in_step_routes(trainer, step, targets, routes, *, receipt=None):
    executor = trainer.runtime_elastic_executor
    scheduler = trainer.rollout_engine.scheduler
    from .rollout_lending import survivor_capacity
    cfg = trainer.config.global_resource_planner
    targets = frozenset(targets)
    capacity = survivor_capacity(trainer.config, set(routes) - targets)
    if not capacity or cfg.tp4_loan_target and targets != {cfg.tp4_loan_target}:
        return False

    def eligible():
        return (not publication_owns_routes(trainer) and executor._in_step_loan is None
                and executor._reserved_loan_routes is None and executor._lent_rollout is None
                and executor._rollout_loan_rollback is None)

    with trainer.dispatcher._reconfigure_lock:
        if not trainer.dispatcher.withdraw_loan_routes(
                scheduler, targets, routes, capacity, eligible, receipt=receipt):
            return False
        executor._reserved_loan_routes = frozenset(targets)
        return True


@dataclass
class StepLoan:
    step: int
    revision: int
    targets: tuple[str, ...]
    replicas: int = 1
    starter: Future | None = None
    joins: dict = field(default_factory=dict)

    def start(self, trainer):
        """The loader owns physical handoff and starts the Hybrid join on its node."""
        from .runtime_executor import RuntimeReconfigurationResult

        executor = trainer.runtime_elastic_executor
        from .rollout_lending import loan_replica_capacity
        width = executor._elastic_replica_size_gpus()
        result = RuntimeReconfigurationResult(applied=False, reason="waterlevel")

        def acquired(loan):
            supplied = min(self.replicas, loan_replica_capacity(loan["engines"], loan["engines"], width, 0))
            if supplied <= len(self.joins) or executor._closing.is_set():
                return
            executor._cluster_swap_training_slots = dict(loan["slots"])
            executor._reconfigure_training_pool(trainer.config.train_gpus, None, result,
                                                in_step_replicas=supplied)
            self.joins = dict(executor._pending_hybrid_joins)

        try:
            executor._ensure_elastic_pool()
            lend_rollout(executor, self.replicas * width, instance_ids=self.targets, on_acquired=acquired)
        finally:
            cancel_reserved_routes(executor)
        return self.joins

    def ready(self, executor):
        return tuple(ready_held_workers(executor, self.joins, self.revision)) if self.joins else ()


def _collect(value):
    if not dist.is_available() or not dist.is_initialized():
        return [value]
    results = [None] * dist.get_world_size()
    dist.all_gather_object(results, value)
    return results


def start_in_step_loan(trainer, step, targets, replicas=1):
    """All Core ranks capture the same revision before any Hybrid rank can use it."""
    from .native_nccl import in_step_sender

    executor = trainer.runtime_elastic_executor
    engine = trainer.train_engine
    revision = int(engine.optimizer_revision)
    reuse = _collect(trainer.is_main_process and revision in executor._snapshot_manifests)[0]
    if not reuse:
        try:
            lane = _run_operation(engine, {"operation": "capture", "target": {"state_kind": "weights"}})
        except Exception as exc:
            lane = {"error": f"{type(exc).__name__}: {exc}"}
        lanes = _collect(lane)
        if any("error" in row for row in lanes):
            if trainer.is_main_process:
                cancel_reserved_routes(executor)
            engine.release_elastic_state_snapshot(revision, weights_only=True)
            raise RuntimeError(f"Hybrid snapshot capture failed: {lanes}")

    loan = StepLoan(step, revision, tuple(targets), replicas)
    error = None
    if trainer.is_main_process:
        try:
            if not reuse:
                executor._store_core_manifest(lanes, revision, True)
            executor._in_step_loan = loan
            pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rollout-handoff")
            try:
                loan.starter = pool.submit(loan.start, trainer)
            finally:
                pool.shutdown(wait=False)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            executor._in_step_loan = None
            cancel_reserved_routes(executor)
            if not reuse and (manifest := executor._snapshot_manifests.pop(revision, None)):
                Path(manifest).unlink(missing_ok=True)
    error = _collect(error)[0]
    if error:
        if not reuse:
            engine.release_elastic_state_snapshot(revision, weights_only=True)
        raise RuntimeError(f"rollout handoff failed: {error}")
    trainer._batch_loan = loan
    engine._in_step_native_send = in_step_sender(trainer, loan)
    return True


def complete_in_step_publication(trainer):
    executor = getattr(trainer, "runtime_elastic_executor", None)
    if (executor is not None and executor._lent_rollout is None and executor._rollout_loan_rollback is None
            and not trainer._restored_rollouts_pending_publication):
        executor._in_step_loan = None
        executor._await_source_drains = None


def finish_in_step_loan(trainer, step, stats):
    """Join the initial install before POST selects the next revision or returns the GPUs."""
    loan = getattr(trainer, "_batch_loan", None)
    if loan is None or loan.step != step:
        return
    if send := getattr(trainer.train_engine, "_in_step_native_send", None):
        send(wait=True)
    error = None
    if trainer.is_main_process:
        try:
            joins = loan.starter.result()
            for handle in joins.values():
                handle.result()
            executor = trainer.runtime_elastic_executor
            if executor._rollout_loan_rollback:
                from .rollout_lending import _rollback_expansion
                _rollback_expansion(executor)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    pending = (tuple(trainer._restored_rollouts_pending_publication) if trainer.is_main_process else ())
    error, pending = _collect((error, pending))[0]
    if pending and not trainer.is_main_process:
        from .rollout_lifecycle import apply_availability
        trainer._restored_rollouts_pending_publication.update(pending)
        apply_availability(trainer, set(trainer._rollout_unavailable_ids).union(pending))
    if error:
        raise RuntimeError(f"Hybrid installation failed: {error}")
    trainer._batch_loan = None

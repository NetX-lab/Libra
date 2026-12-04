"""Coordinate in-step water-level loans and their step boundary."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from threading import Event, Thread
from time import monotonic

import torch.distributed as dist


def _broadcast(trainer, value):
    if dist.is_available() and dist.is_initialized():
        packet = [value]
        dist.broadcast_object_list(packet, src=0, group=getattr(trainer, "control", None))
        return packet[0]
    return value


def _verify_lanes(trainer, fn, error_context="in-step Hybrid assignment failed"):
    try:
        fn()
        error = ""
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    if dist.is_available() and dist.is_initialized():
        errors = [None] * dist.get_world_size()
        dist.all_gather_object(errors, error, group=getattr(trainer, "control", None))
        error = next((item for item in errors if item), "")
    if error:
        raise RuntimeError(f"{error_context}: {error}")


class WaterlevelLoan:
    """One decision per update, including during sampling and Core backward."""

    def __init__(self, trainer, step):
        self.trainer = trainer
        self.step = step
        cfg = trainer.config.global_resource_planner
        self.receipt = {"waterlevel_threshold": cfg.tp4_borrow_threshold}
        self.targets = ()
        self.replicas = 0
        self.candidate = None
        self.multi_source = len(getattr(trainer, "_rollout_source_ranks", (0,))) > 1
        self.stop_observer = Event()
        self.observer = None
        self.observer_error = None
        self.withdrawn = False
        self.started = False

    def _withdraw(self):
        from RL_Framework.infra.elastic.in_step_lending import publication_owns_routes, reserve_in_step_routes

        candidate = self.candidate
        if self.withdrawn or publication_owns_routes(self.trainer) or not candidate:
            return
        routes = self.trainer.rollout_engine.scheduler.routable_service_ids()
        if (set(routes) != candidate.routes or not candidate.still_owned(
                self.trainer.runtime_elastic_executor, getattr(self.trainer, "_waterlevel_reclaim_devices", ()))):
            return
        if reserve_in_step_routes(self.trainer, self.step, self.targets, routes, receipt=self.receipt):
            self.receipt["targets"] = list(self.targets)
            self.withdrawn = True
            self.trainer._trace_train_phase(self.step, "experiment_loan_withdrawn", **self.receipt)

    def prepare(self):
        from .in_step_lending import _collect
        from .rollout_lending import choose_waterlevel_candidate
        trainer = self.trainer
        executor = trainer.runtime_elastic_executor
        held = None
        if trainer.is_main_process and executor._lent_rollout:
            held = (executor._in_step_loan.step, [m.instance_id for m in executor._lent_rollout["engines"]])
        held = _broadcast(trainer, held)
        if held:
            step, self.targets = held
            self.receipt.update(held_from_step=step, targets=list(self.targets))
            self.started = True
            return

        def source_routes():
            if self.multi_source and not trainer._is_rollout_source():
                return None
            if not self.multi_source and not trainer.is_main_process:
                return None
            return set(trainer.rollout_engine.scheduler.routable_service_ids()).union(
                getattr(trainer, "_restored_rollouts_pending_publication", ()))

        routes = [value for value in _collect(source_routes()) if value is not None]
        if trainer.is_main_process:
            self.candidate = choose_waterlevel_candidate(executor, routes,
                                getattr(trainer, "_waterlevel_reclaim_devices", ()))
        self.candidate = _broadcast(trainer, self.candidate)
        if self.candidate:
            self.targets, self.replicas = self.candidate.targets, self.candidate.replicas

    def arm(self):
        trainer = self.trainer
        if not self.candidate:
            return
        if self.multi_source:
            if not hasattr(trainer, "_loan_sources_group"):
                trainer._loan_sources_group = dist.new_group(list(trainer._rollout_source_ranks), backend="gloo")
            if trainer._is_rollout_source():
                self._observe_sources()
        elif trainer.is_main_process:
            trainer.dispatcher.set_loan_observer(self._withdraw)

    def _observe_sources(self):
        """Wake the source transaction when the global deficit crosses the threshold."""
        from .in_step_lending import publication_owns_routes
        trainer = self.trainer
        store = dist.PrefixStore(f"waterlevel/{self.step}/sources/", dist.distributed_c10d._get_default_store())
        keys = [str(rank) for rank in trainer._rollout_source_ranks]
        previous = None

        def report():
            nonlocal previous
            unfinished = trainer.staleness_manager.current_batch_unfinished()
            if previous != unfinished:
                store.set(str(trainer.rank), str(unfinished))
                previous = unfinished

        trainer.dispatcher.set_loan_observer(report)
        group = trainer._loan_sources_group

        def drain(meta):
            scheduler = trainer.rollout_engine.scheduler
            indices = [h.index for h in scheduler._instances if h.instance_id == meta]
            timeout = trainer.config.global_resource_planner.runtime_drain_timeout_s
            try:
                scheduler.wait_for_generations(indices, timeout=timeout or None)
                detail = ""
            except Exception as exc:
                detail = f"{type(exc).__name__}: {exc}"
            store.set(f"drain/{meta}/{trainer.rank}", detail)

        def await_drains(name):
            failures = [message.decode() for message in
                        store.multi_get([f"drain/{name}/{rank}" for rank in keys]) if message]
            if failures:
                raise RuntimeError(f"source drain failed for {name}: {failures}")

        if trainer.is_main_process:
            trainer.runtime_elastic_executor._await_source_drains = await_drains

        def observe():
            try:
                while True:
                    action = [None]
                    if trainer.is_main_process:
                        while True:
                            if (not publication_owns_routes(trainer) and
                                    sum(int(n) for n in store.multi_get(keys)) <= self.receipt["waterlevel_threshold"]):
                                action[0] = "withdraw"
                                break
                            if self.stop_observer.wait(.02):
                                action[0] = "close"
                                break
                    dist.broadcast_object_list(action, src=0, group=group)
                    if action[0] == "close":
                        break
                    self._withdraw_shared(group)
                    if self.withdrawn:
                        with ThreadPoolExecutor(max_workers=len(self.targets), thread_name_prefix="source-drain") as pool:
                            list(pool.map(drain, self.targets))
                        break
                    if trainer.is_main_process:
                        self.stop_observer.wait(.02)
                        if self.stop_observer.is_set():
                            dist.broadcast_object_list(["close"], src=0, group=group)
                            break
            except Exception as exc:
                self.observer_error = exc
            finally:
                trainer.dispatcher.set_loan_observer(None)

        self.observer = Thread(target=observe, name="waterlevel-sources", daemon=True)
        self.observer.start()

    def boundary_due(self):
        if self.observer_error:
            raise self.observer_error
        return not self.started and self.withdrawn and not getattr(self.trainer, "_stream_publication_active", False)

    def _withdraw_shared(self, group):
        from .in_step_lending import publication_owns_routes
        trainer = self.trainer
        executor = trainer.runtime_elastic_executor
        candidate = self.candidate
        if self.withdrawn or not candidate:
            return
        dispatcher = trainer.dispatcher
        scheduler = trainer.rollout_engine.scheduler
        with ExitStack() as locks:
            # Hold the source reservation locks across the decision. Target
            # drains run after every source has released these locks.
            for lock in (dispatcher._reconfigure_lock, dispatcher._input_lock, dispatcher._result_lock, scheduler._lock):
                locks.enter_context(lock)
            state = dispatcher.loan_source_state(scheduler)
            states = [None] * dist.get_world_size(group)
            dist.all_gather_object(states, state, group=group)
            unfinished = sum(value["unfinished"] for value in states)
            proceed = None
            if trainer.is_main_process:
                proceed = (not publication_owns_routes(trainer) and not executor._in_step_loan
                           and not executor._rollout_loan_rollback and not executor._lent_rollout
                           and not executor._reserved_loan_routes
                           and candidate.still_owned(executor, getattr(trainer, "_waterlevel_reclaim_devices", ()))
                           and unfinished <= self.receipt["waterlevel_threshold"]
                           and set.union(*(s["routes"] for s in states)) == candidate.routes
                           and all(s["routes"].difference(self.targets) for s in states))
            result = [proceed]
            dist.broadcast_object_list(result, src=0, group=group)
            if not result[0]:
                return
            outstanding = sum(s["outstanding"] for s in states)
            running = sum(s["running"] for s in states)
            dispatcher.start_shared_loan(step=self.step, initial=(outstanding, running),
                                         initialize=trainer.is_main_process)
            scheduler.withdraw_instances([h.index for h in scheduler._instances if h.instance_id in self.targets])
            trainer.staleness_manager.loan_trajectory_limit = candidate.capacity
            if trainer.is_main_process:
                executor._reserved_loan_routes = frozenset(self.targets)
            # All sources install the same quota and stop new reservations
            # before any source unlocks its scheduler.
            dist.barrier(group=group)
            self.withdrawn = True
            self.receipt.update(current_batch_unfinished_trajectories=unfinished,
                                global_unfinished_trajectories=outstanding, targets=list(self.targets),
                                trajectory_limit=candidate.capacity, withdrawn_monotonic=monotonic())
            if trainer.is_main_process:
                trainer._trace_train_phase(self.step, "experiment_loan_withdrawn", **self.receipt)

    def progress(self):
        from RL_Framework.infra.elastic.in_step_lending import start_in_step_loan

        if (not self.started and not getattr(self.trainer, "_stream_publication_active", False)
                and _broadcast(self.trainer, self.withdrawn)):
            self.receipt["startup_monotonic"] = monotonic()
            if not start_in_step_loan(self.trainer, self.step, self.targets, self.replicas):
                raise RuntimeError("could not start the reserved rollout loan")
            self.started = True
        if send := getattr(self.trainer.train_engine, "_in_step_native_send", None):
            send(wait=False)

    def finish(self):
        # Removing the trigger and consuming its final decision form the last
        # safe Core boundary before Adam. A late decision may receive zero groups.
        if self.observer is not None:
            self.stop_observer.set()
            self.observer.join()
            if self.observer_error:
                raise self.observer_error
        elif self.trainer.is_main_process:
            self.trainer.dispatcher.set_loan_observer(None)
        self.progress()
        if send := getattr(self.trainer.train_engine, "_in_step_native_send", None):
            # A grant which crossed the water level during the last backward
            # still hands the physical GPUs to Hybrid at the captured revision.
            send(wait=True)


def finish_waterlevel_boundary(trainer, step, stats, *, reclaim_devices=(), reclaim_gpu_count=0):
    """Select the services to retain for the successor batch and return the rest before publication."""
    from RL_Framework.infra.cost_model.global_resource_planner import ElasticHybridSignal, GlobalResourcePlan, PlannerDecision
    from RL_Framework.infra.cost_model.model import RolloutClusterConfig, TrainParallelConfig

    receipt = stats["experiment_loan"]
    unfinished = receipt["next_batch_unfinished_trajectories"]
    executor = trainer.runtime_elastic_executor
    held = getattr(executor, "_lent_rollout", None)
    targets = sorted(meta.instance_id for meta in held["engines"]) if held else []
    threshold = trainer.config.global_resource_planner.tp4_retain_threshold
    from .rollout_lending import waterlevel_return_targets
    returned = set(targets)
    if (targets and not held.get("return_after_handoff_error") and step + 1 < trainer.config.total_steps
            and unfinished is not None and unfinished <= threshold):
        returned = waterlevel_return_targets(executor, reclaim_devices=reclaim_devices,
                                             reclaim_gpu_count=reclaim_gpu_count) if reclaim_devices or reclaim_gpu_count else set()
    retained = [target for target in targets if target not in returned]
    action = "none"
    if targets:
        action = ("partial_return" if retained else "return") if returned else "retain"
    receipt.update(post_action=action, retained_targets=retained, returned_targets=sorted(returned))
    trainer._trace_train_phase(step, "experiment_loan_post", post_action=action, targets=targets,
                               held_from_step=receipt.get("held_from_step"), waterlevel_threshold=threshold,
                               next_batch_unfinished_trajectories=unfinished)
    if not targets:
        return
    from .rollout_lending import devices
    groups = held["replica_devices"]
    remaining = devices(meta for meta in held["engines"] if meta.instance_id in retained)
    signal = ElasticHybridSignal(
        step=step, desired_workers=sum(group <= remaining for group in groups.values()),
        current_workers=len(groups), max_workers=len(groups), action="hold" if retained else "release",
        reason="tp4_waterlevel", train_rollout_ratio=0., rollout_pressure=0., ttl_steps=1,
        replica_size_gpus=executor._elastic_replica_size_gpus(),
        loan_instance_ids=retained, current_loan_instance_ids=targets,
    )
    # Peers use the physical layout to coordinate the membership-only transaction.
    config = trainer.config
    plan = GlobalResourcePlan(
        train_config=TrainParallelConfig(tp=config.train_tp_size, dp=config.train_dp_size, pp=config.train_pp_size,
                                         cp=config.train_cp_size, b_micro=config.micro_batch_size),
        rollout_config=RolloutClusterConfig(tp_list=list(config.heterogeneous_rollout.tp_list)),
        n_total_gpus=config.n_total_gpus, max_concurrent_rollouts=config.max_concurrent_rollouts,
        t_train=0., t_rollout=0., t_global=0., metadata={"source": "fixed_topology"},
    )
    decision = PlannerDecision(step=step, should_reconfigure=True, reason=signal.reason,
                               current_plan=plan, candidate_plan=plan, resource_should_reconfigure=False,
                               elastic_hybrid_signal=signal)
    result = executor.execute(decision, before_execute=trainer._publish_runtime_boundary_transaction)
    if not result.applied:
        raise RuntimeError(f"Could not {action} the water-level loan at step {step}")
    if returned:
        trainer._trace_train_phase(step, "experiment_loan_returned", targets=sorted(returned), return_monotonic=monotonic())

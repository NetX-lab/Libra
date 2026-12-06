"""Lend complete live rollout engines to EHP without applying a GRP layout."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass, replace
from itertools import combinations
import hashlib
import json
from pathlib import Path
import time
import urllib.error
import urllib.request
import uuid


def _loan_endpoint(meta):
    host = meta.host if meta.host and meta.host != '0.0.0.0' else '127.0.0.1'
    return f"http://{host}:{meta.port}"


def _loan_status(meta):
    with urllib.request.urlopen(_loan_endpoint(meta) + '/publication/status', timeout=130) as reply:
        return json.load(reply)


def _loan_service(meta, action, grant, timeout):
    request = urllib.request.Request(_loan_endpoint(meta) + '/libra/loan/' + action,
        data=json.dumps(dict(grant, timeout_seconds=timeout)).encode(), method='POST',
        headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=timeout + 5 if timeout > 0 else None) as reply:
        return json.load(reply)


def _confirm_hot_loan(meta, grant, reply, phase):
    if (reply.get('failed') or reply.get('closed') is not True or reply.get('loan_phase') != phase
            or any(reply.get(key) != grant[key] for key in ('server_instance_id', 'server_generation'))
            or sorted(worker['rank'] for worker in reply.get('loan_workers', ())) != list(range(meta.tp))):
        raise RuntimeError(f'All TP workers of {meta.instance_id} must confirm {phase}')


def _verified_hot_grant(meta, owner):
    status = _loan_status(meta)
    if (status.get('sleep_enabled') is not True or status.get('server_generation_verified') is not True
            or status.get('tp_size') != meta.tp or not status.get('server_instance_id')
            or type(status.get('server_generation')) is not int):
        raise RuntimeError(f'No verified level-2 sleep support for {meta.instance_id}')
    return dict(owner=owner, server_instance_id=status['server_instance_id'],
                server_generation=status['server_generation'])


def _set_unavailable(executor, instance_ids):
    scheduler = getattr(getattr(executor, "rollout_engine", None), "scheduler", None)
    if scheduler is None:
        return
    with getattr(scheduler, "_lock", nullcontext()):
        for handle in getattr(scheduler, "_instances", []):
            if handle.instance_id in instance_ids:
                handle.is_ready = False


def loan_replica_capacity(instances, selected, width, reserve):
    """Count host-local replicas after lending complete physical services."""
    all_physical = {(meta.host, int(gpu)) for meta in instances for gpu in meta.gpus}
    by_host = {}
    for meta in selected:
        by_host.setdefault(meta.host, set()).update(int(gpu) for gpu in meta.gpus)
    borrowed = {(host, gpu) for host, gpus in by_host.items() for gpu in gpus}
    if len(all_physical - borrowed) < reserve:
        return 0
    return sum(len(gpus) // width for gpus in by_host.values())


def devices(services):
    return {(meta.host, int(gpu)) for meta in services for gpu in meta.gpus}


def survivor_capacity(config, routes):
    """Return the measured capacity only if it can admit a complete GRPO group."""
    cfg = config.global_resource_planner
    routes = frozenset(routes)
    capacities = getattr(cfg, "trajectory_capacity_by_routes", {})
    capacity = capacities.get(",".join(sorted(routes)))
    if capacity is None and routes == set(getattr(cfg, "tp4_survivor_service_ids", ())):
        capacity = getattr(cfg, "tp4_survivor_capacity", 0)
    capacity = int(capacity or 0)
    return capacity if capacity >= config.n_samples else 0


@dataclass(frozen=True)
class WaterlevelCandidate:
    targets: tuple[str, ...]
    routes: frozenset[str]
    replicas: int
    capacity: int
    physical: frozenset
    owners: tuple

    def still_owned(self, executor, blocked):
        current = executor._process_meta
        return (not self.physical.intersection(blocked) and all(name in current for name in self.targets)
                and self.owners == tuple(_owner_key(current[name]) for name in self.targets))


def _owner_key(meta):
    return (meta.instance_id, meta.host, tuple(meta.gpus), meta.port,
            getattr(meta, "incarnation_id", ""), getattr(meta, "service_generation", None))


def choose_waterlevel_candidate(executor, source_routes, blocked_devices=()):
    """Select once against actual service ownership and each source's usable routes."""
    cfg = executor.config.global_resource_planner
    executor._adopt_existing_rollout_processes()
    owners = executor._process_meta
    routes = frozenset().union(*source_routes)
    width = executor._elastic_replica_size_gpus()
    reserve = cfg.elastic_hybrid_min_rollout_gpus
    limit = cfg.waterlevel_max_replicas
    explicit = cfg.tp4_loan_target
    names = sorted(routes.intersection(owners))
    all_services = list(owners.values())
    eligible = []
    for name in names:
        meta = owners[name]
        physical = devices([meta])
        if (explicit and name != explicit or len(physical) != meta.tp
                or physical.intersection(blocked_devices)
                or physical.intersection(devices(other for other in all_services if other is not meta))):
            continue
        eligible.append(meta)
    permitted = {meta.instance_id for meta in eligible}
    best = None
    best_score = None
    # Only combinations with matching measured capacity can be candidates.
    # Enumerating these directly avoids all subsets of a large TP1 pool.
    measured = {frozenset(key.split(",")) for key in cfg.trajectory_capacity_by_routes}
    if cfg.tp4_survivor_service_ids:
        measured.add(frozenset(cfg.tp4_survivor_service_ids))
    for survivors in measured:
        if not survivors < routes or not all(survivors.intersection(source) for source in source_routes):
            continue
        targets = tuple(sorted(routes - survivors))
        if not set(targets) <= permitted:
            continue
        selected = [owners[name] for name in targets]
        capacity = survivor_capacity(executor.config, survivors)
        replicas = min(limit, loan_replica_capacity(all_services, selected, width, reserve))
        if not capacity or not replicas or any(
                loan_replica_capacity(all_services, selected[:i] + selected[i+1:], width, reserve) >= replicas
                for i in range(len(selected))):
            continue
        physical = frozenset(devices(selected))
        score = (-replicas, len(physical), len(targets), targets)
        if best_score is None or score < best_score:
            best_score = score
            best = WaterlevelCandidate(targets, routes, replicas, capacity, physical,
                                      tuple(_owner_key(meta) for meta in selected))
    return best


def waterlevel_return_targets(executor, *, reclaim_devices=(), reclaim_gpu_count=0):
    """Close the return set over complete physical services and actual training replicas."""
    loan = executor._lent_rollout
    services = {meta.instance_id: devices([meta]) for meta in loan["engines"]}
    held = set(services)
    required = set(reclaim_devices).intersection(set.union(*services.values()))
    if not required and not reclaim_gpu_count:
        return set()
    replicas = [set(group) for group in loan["replica_devices"].values()]
    survivors = set(executor._process_meta) - held
    best, score = held, None
    for count in range(1, len(held)):
        for subset in combinations(sorted(held), count):
            released = set.union(*(services[name] for name in subset))
            if len(released) < reclaim_gpu_count or not required <= released:
                continue
            if any(group.intersection(released) and not group <= released for group in replicas):
                continue
            if not survivor_capacity(executor.config, survivors.union(subset)):
                continue
            ranking = (len(released), count, subset)
            if score is None or ranking < score:
                best, score = set(subset), ranking
    return best


def can_expand_loan(instances, current_ids, target_ids, width):
    """New services must be able to supply the extra full replicas."""
    current, target = set(current_ids), set(target_ids)
    if not current < target:
        return False
    old = [meta for meta in instances if meta.instance_id in current]
    added = [meta for meta in instances if meta.instance_id in target - current]
    chosen = old + added
    return (loan_replica_capacity(old, old, width, 0)
            + loan_replica_capacity(added, added, width, 0)
            >= loan_replica_capacity(chosen, chosen, width, 0))


def supports_local_lending(executor):
    hetero = getattr(executor.config, "heterogeneous_rollout", None)
    scheduling = getattr(hetero, "scheduling", None)
    scheduler = getattr(getattr(executor, "rollout_engine", None), "scheduler", None)
    trainer = getattr(executor, "trainer", None)
    sources = getattr(trainer, "_rollout_source_world_size",
                      getattr(executor.config, "train_dp_size", 1))
    ranks = getattr(trainer, "_rollout_source_ranks", (0,))
    return (getattr(trainer, "_bounded_rollout_production", True)
            and ((sources == 1 and tuple(ranks) == (0,)) or
                 callable(getattr(executor, "_await_source_drains", None)))
            and getattr(scheduling, "scheduler_type", None) == "cmlfq_cost"
            and getattr(scheduling, "cmlfq_kv_backend", None) == "recompute"
            and callable(getattr(scheduler, "withdraw_instances", None))
            and callable(getattr(scheduler, "wait_for_generations", None)))


def _choose_engines(executor, required, instance_ids=None):
    loan = getattr(executor, "_lent_rollout", None) or {}
    existing = loan.get("engines", [])
    old_ids = {meta.instance_id for meta in existing}
    live = {name: meta for name, meta in executor._process_meta.items() if name not in old_ids}
    instances = [*existing, *live.values()]
    width = executor._elastic_replica_size_gpus()
    reserve = max(0, int(executor.config.global_resource_planner.elastic_hybrid_min_rollout_gpus or 0))
    old_capacity = loan_replica_capacity(existing, existing, width, 0)

    def fits(added):
        total = loan_replica_capacity(instances, [*existing, *added], width, reserve)
        extra = loan_replica_capacity(added, added, width, 0)
        return min(total, old_capacity + extra) * width >= required

    if instance_ids is not None:
        added_ids = set(instance_ids) - old_ids
        if not added_ids.issubset(live):
            raise ValueError("rollout loan targets must have current physical owners")
        selected = tuple(live[name] for name in sorted(added_ids))
        if not fits(selected):
            raise ValueError("rollout loan targets cannot supply the requested complete replicas and reserve")
        return selected

    metas = tuple(live[name] for name in sorted(live))
    candidates = []
    for count in range(1, len(metas) + 1):
        for subset in combinations(metas, count):
            if fits(subset):
                physical = {(meta.host, int(gpu)) for meta in subset for gpu in meta.gpus}
                candidates.append((len(physical), count, subset))
    return min(candidates, key=lambda item: item[:2])[2] if candidates else ()


def _restart_engines(executor, saved):
    restored = saved["restored"]
    for meta in saved["engines"]:
        if meta.instance_id not in saved["stopped"]:
            continue
        started = next((item for item in restored if item.instance_id == meta.instance_id), None)
        proc = getattr(executor, "_processes", {}).get(meta.instance_id)
        if started is not None and proc is not None and proc.poll() is not None:
            if not executor._stop_rollout_process(meta.instance_id):
                raise RuntimeError(f"cannot confirm exit of restored rollout {meta.instance_id}")
            restored.remove(started)
            started = None
        if started is None:
            command = executor._command_for_instance_id(meta.instance_id, meta.port)
            target = replace(meta, command=command, pid=0, adopted=False)
            started = executor._start_one_rollout_process(target)
            # A readiness failure must not lose ownership of an already started
            # process or launch another process on its GPU when recovery retries.
            restored.append(started)
            started.incarnation_id = uuid.uuid4().hex
            started.service_generation = None
        executor._wait_rollout_process_start_ready(started)
    return list(restored)


def _recover_uncertain_sleep(executor, pending, meta):
    name = meta.instance_id
    grant = pending["hot_grants"][name]
    state = _loan_status(meta)
    if (state.get("failed") or state.get("tp_size") != meta.tp
            or any(state.get(key) != grant[key] for key in ("server_instance_id", "server_generation"))):
        raise RuntimeError(f"Cannot verify original rollout incarnation for {name}")
    if (name in pending["sleep_rejected"] and state.get("server_generation_verified") is True
            and state.get("closed") is False and state["loan_owner_digest"] is None and state["loan_phase"] is None):
        return
    phase = state.get("loan_phase")
    if state.get("loan_owner_digest") != hashlib.sha256(grant["owner"].encode()).hexdigest() or phase not in ("sleeping", "woken"):
        raise RuntimeError(f"Cannot verify the recorded sleep owner and phase for {name}")
    _confirm_hot_loan(meta, grant, state, phase)
    if phase == "woken":
        executor._rollout_return_grants[name] = grant
    else:
        _wake_services(executor, pending, {name})


def _rollback_expansion(executor):
    pending = executor._rollout_loan_rollback
    if pending is None:
        return
    if "hot_grants" in pending:
        affected = set(pending["uncertain"] + pending["stopped"])
        remaining, errors, restored = [], [], []
        for meta in pending["engines"]:
            if meta.instance_id in affected:
                try:
                    if meta.instance_id in pending["uncertain"]:
                        _recover_uncertain_sleep(executor, pending, meta)
                    else:
                        _wake_services(executor, pending, {meta.instance_id})
                except Exception as exc:
                    remaining.append(meta)
                    errors.append(exc)
                    continue
            restored.append(meta)
        _stage_return(executor.trainer, restored)
        pending["engines"] = remaining
        if errors:
            raise RuntimeError(f"unconfirmed rollout return: {[m.instance_id for m in remaining]}") from errors[0]
        executor._rollout_loan_rollback = None
        return
    # A failed stop may have signalled a process without proving its exit.
    # Resolve that same ownership before launching replacement CUDA workers.
    for identity in pending["uncertain"][:]:
        stopped = executor._stop_rollout_process(identity)
        if not stopped:
            raise RuntimeError(f"rollout stop did not confirm ownership: {identity}")
        pending["stopped"].append(identity)
        pending["uncertain"].remove(identity)
    restored = _restart_engines(executor, pending)
    if restored:
        executor._publish_current_rollout_weights(
            instance_ids=[meta.instance_id for meta in restored])
    scheduler = getattr(getattr(executor, "rollout_engine", None), "scheduler", None)
    # The subset publisher only installs weights. Routing is restored here,
    # after its current-revision ACK; untouched engines keep prior readiness.
    with getattr(scheduler, "_lock", nullcontext()):
        for handle in getattr(scheduler, "_instances", []):
            if handle.instance_id in pending["readiness"]:
                handle.is_ready = pending["readiness"][handle.instance_id]
    executor._rollout_loan_rollback = None
    if pending.get("paused_here") and any(handle.is_ready for handle in getattr(scheduler, "_instances", [])):
        executor.dispatcher.resume()


def _lend_hot_services(executor, selected, namespace, slots, pending, on_acquired):
    """Commit each service after every source and every TP worker acknowledges it."""
    scheduler = executor.rollout_engine.scheduler
    timeout = executor.config.global_resource_planner.runtime_drain_timeout_s
    generation = uuid.uuid4().hex
    saved = dict(engines=[], slots={}, stopped=[], restored=[], generation=generation,
                 physical_slots=namespace, hot_grants={}, replica_devices={})
    pending["hot_grants"] = {}
    pending["sleep_rejected"] = set()
    executor._rollout_loan_rollback = pending
    executor._reserved_loan_routes = None

    def sleep_service(meta):
        name = meta.instance_id
        peer_drain = getattr(executor, "_await_source_drains", None)
        if peer_drain:
            peer_drain(name)
        else:
            indices = [h.index for h in scheduler._instances if h.instance_id == name]
            scheduler.wait_for_generations(indices, timeout=timeout or None)
        grant = _verified_hot_grant(meta, generation)
        pending["hot_grants"][name] = grant
        pending["uncertain"].append(name)
        try:
            reply = _loan_service(meta, "sleep", grant, timeout)
        except (ConnectionRefusedError, urllib.error.URLError) as exc:
            # A refusal before HTTP dispatch or the server's explicit 409
            # cannot turn into a delayed sleep after a healthy status read.
            if (isinstance(getattr(exc, "reason", exc), ConnectionRefusedError)
                    or isinstance(exc, urllib.error.HTTPError) and exc.code == 409):
                pending["sleep_rejected"].add(name)
            raise
        _confirm_hot_loan(meta, grant, reply, "sleeping")
        return grant

    errors = []
    join_error = None
    with ThreadPoolExecutor(max_workers=len(selected), thread_name_prefix="rollout-handoff") as pool:
        futures = {pool.submit(sleep_service, meta): meta for meta in selected}
        for future in as_completed(futures):
            meta = futures[future]
            name = meta.instance_id
            try:
                grant = future.result()
            except Exception as exc:
                errors.append((name, exc))
                continue
            pending["uncertain"].remove(name)
            pending["engines"] = [m for m in pending["engines"] if m.instance_id != name]
            saved["engines"].append(meta)
            saved["stopped"].append(name)
            saved["hot_grants"][name] = grant
            for address in devices([meta]):
                wid = namespace[address]
                saved["slots"][wid] = slots[wid]
            executor._lent_rollout = saved
            if on_acquired is not None and join_error is None:
                try:
                    on_acquired(saved)
                except Exception as exc:
                    join_error = exc

    if errors:
        saved["return_after_handoff_error"] = True
        # Known transferred services stay owned even if an independent target
        # failed. A ready replica can finish its work before POST releases it.
        # With no training owner the entire failed handoff can be rolled back.
        if not saved["replica_devices"]:
            pending["engines"].extend(saved["engines"])
            pending["stopped"].extend(saved["stopped"])
            executor._lent_rollout = None
        try:
            _rollback_expansion(executor)
        except Exception:
            if on_acquired is None:
                raise
            # Uncertain devices remain isolated in the original record. POST
            # retries before selecting the publication targets.
        if on_acquired is None:
            raise RuntimeError(f"rollout handoff failed for {errors[0][0]}") from errors[0][1]
    else:
        executor._rollout_loan_rollback = None
    if join_error is not None:
        raise join_error
    return deepcopy(saved["slots"]) if executor._lent_rollout else {}


def lend_rollout(executor, required_gpu_count, *, instance_ids=None, on_acquired=None):
    """Grow the loan to a total GPU target without replacing active Hybrids.

    Only newly selected whole engines are stopped. Their physical slots become
    eligible for training together, after every new stop is acknowledged.
    """
    required = int(required_gpu_count)
    previous = getattr(executor, "_lent_rollout", None)
    existing = previous["engines"] if previous else []
    old_ids = {meta.instance_id for meta in existing}
    target_ids = set(instance_ids) if instance_ids is not None else None
    if target_ids is not None and not old_ids.issubset(target_ids):
        raise RuntimeError("a different physical rollout loan must be returned before switching")
    width = executor._elastic_replica_size_gpus()
    if required < 1 or (target_ids in (None, old_ids)
                        and loan_replica_capacity(existing, existing, width, 0) * width >= required):
        return deepcopy(previous["slots"]) if previous else {}
    if getattr(executor, "_rollout_loan_rollback", None):
        raise RuntimeError("an incomplete rollout loan expansion must be recovered before retry")
    cfg = executor.config.global_resource_planner
    hot = getattr(cfg, "tp4_waterlevel_enabled", False)
    if hot and (executor._reserved_loan_routes != target_ids
                or not supports_local_lending(executor)):
        raise RuntimeError("hot handoff requires ownership of the reserved rollout routes")
    executor._adopt_existing_rollout_processes()
    selected = _choose_engines(executor, required, target_ids)
    if not selected:
        return deepcopy(previous["slots"]) if previous else {}

    trainer = getattr(executor, "trainer", None)
    source_ranks = getattr(trainer, "_rollout_source_ranks", ())
    if any(rank != 0 for rank in source_ranks) and not hot:
        coord_id = executor._active_runtime_coord_id
        if not coord_id or executor._peer_drain_completed_coord_id != coord_id:
            raise RuntimeError("rollout loan requires peer source drain before stopping shared services")
    # Freeze the namespace against the complete physical rollout allocation at
    # the first loan. Removing an engine must not renumber later worker slots.
    namespace = previous["physical_slots"] if previous else {
        address: f"rollout{index}" for index, address in enumerate(sorted({
            (meta.host, int(gpu)) for meta in executor._process_meta.values() for gpu in meta.gpus}))}
    additional = {(meta.host, int(gpu)) for meta in selected for gpu in meta.gpus}
    slots = {namespace[address]: {"host": address[0], "gpus": [address[1]]}
             for address in sorted(additional)}
    scheduler = getattr(getattr(executor, "rollout_engine", None), "scheduler", None)
    selected_ids = {meta.instance_id for meta in selected}
    pending = {"engines": [deepcopy(meta) for meta in selected], "stopped": [],
               "uncertain": [], "restored": [],
               "readiness": {handle.instance_id: handle.is_ready
                             for handle in getattr(scheduler, "_instances", [])
                             if handle.instance_id in selected_ids}}
    if hot:
        return _lend_hot_services(executor, selected, namespace, slots, pending, on_acquired)
    executor._rollout_loan_rollback = pending
    dispatcher = getattr(executor, "dispatcher", None)
    timeout = float(executor.config.global_resource_planner.runtime_drain_timeout_s)
    local = supports_local_lending(executor) and len(selected) < len(executor._process_meta)
    paused_here = False
    try:
        if local:
            indices = [index for index, handle in enumerate(scheduler._instances)
                       if handle.instance_id in selected_ids]
            scheduler.withdraw_instances(indices)
            # Requests reserved before withdrawal may still need to enter HTTP.
            scheduler.wait_for_generations(indices, timeout=timeout if timeout > 0 else None)
        else:
            paused_here = dispatcher is not None and not dispatcher.is_paused()
            if paused_here:
                dispatcher.pause()
                pending["paused_here"] = True
            drain_timeout = timeout if timeout > 0 else float("inf")
            if dispatcher is not None:
                dispatcher.wait_until_idle(timeout=drain_timeout)
            engine = getattr(executor, "rollout_engine", None)
            if callable(getattr(engine, "wait_until_idle", None)):
                engine.wait_until_idle(timeout=drain_timeout)
            _set_unavailable(executor, selected_ids)
        for meta in selected:
            pending["uncertain"].append(meta.instance_id)
            if not executor._stop_rollout_process(meta.instance_id):
                raise RuntimeError(f"rollout stop did not confirm ownership: {meta.instance_id}")
            pending["stopped"].append(meta.instance_id)
            pending["uncertain"].remove(meta.instance_id)
        saved = previous if previous is not None else {
            "engines": [], "slots": {}, "stopped": [], "restored": [],
            "generation": uuid.uuid4().hex, "physical_slots": namespace}
        saved["engines"].extend(pending["engines"])
        saved["stopped"].extend(pending["stopped"])
        saved["slots"].update(slots)
        executor._lent_rollout = saved
        executor._rollout_loan_rollback = None
        return deepcopy(saved["slots"])
    except Exception as error:
        try:
            _rollback_expansion(executor)
        except Exception as rollback_error:
            raise RuntimeError(f"rollout loan rollback incomplete: {rollback_error}") from error
        raise
    finally:
        if (paused_here and dispatcher.is_paused()
                and getattr(executor, "_rollout_loan_rollback", None) is None):
            scheduler = getattr(getattr(executor, "rollout_engine", None), "scheduler", None)
            if any(handle.is_ready for handle in getattr(scheduler, "_instances", [])):
                dispatcher.resume()
            else:
                if trainer is not None:
                    trainer._paused_for_rollout_loan = True


def wait_hybrid_stopped(executor, worker_id, request_id=None):
    """Await the controller's proof that the recorded remote process exited."""
    directory = Path(executor._hybrid_worker_control_dir())
    timeout = float(executor.config.global_resource_planner.hybrid_worker_stop_timeout_s)
    deadline = time.monotonic() + timeout if timeout > 0 else float("inf")
    while True:
        done = directory / f".stop_{worker_id}.done"
        error = directory / f".stop_{worker_id}.error"
        if error.exists():
            record = json.loads(error.read_text())
            if request_id is None or record.get("request_id") == request_id:
                raise RuntimeError(f"hybrid stop failed: {record.get('error')}")
        if done.exists():
            record = json.loads(done.read_text())
            if ((request_id is None or record.get("request_id") == request_id)
                    and record.get("worker_id") == worker_id
                    and (record.get("exited") is True or record.get("parked") is True)):
                return record
        if time.monotonic() >= deadline:
            raise TimeoutError(f"hybrid exit not acknowledged: {worker_id}")
        time.sleep(.05)


def return_rollout(executor, instance_ids=None):
    """Restart borrowed allocations only after Hybrid stop acknowledgements.

    Returned engines remain unavailable until the caller publishes the current
    revision to the new service generation and explicitly reopens admission.
    """
    _rollback_expansion(executor)
    saved = executor._lent_rollout
    if not saved:
        return []
    selected = [meta for meta in saved["engines"] if instance_ids is None or meta.instance_id in instance_ids]
    released_ids = {meta.instance_id for meta in selected}
    physical = devices(selected)
    returned_slots = {wid for wid, slot in saved["slots"].items()
                      if (slot["host"], int(slot["gpus"][0])) in physical}
    for worker_id, meta in list(executor._hybrid_worker_meta.items()):
        if not any((meta.host, int(gpu)) in physical for gpu in meta.gpus):
            continue
        # The executor retains ownership until a matching remote exit ACK (or
        # a local process wait) completes. It also withdraws replica aliases.
        if worker_id in executor._hybrid_worker_meta:
            executor.wait_for_hybrid_training_tasks(worker_id)
            if "hot_grants" in saved and executor.config.global_resource_planner.tp4_loan_target:
                executor._stop_hybrid_worker_process(worker_id, park=True)
            else:
                executor._stop_hybrid_worker_process(worker_id)
    # A preceding pool release may already have withdrawn the local metadata.
    directory = Path(executor._hybrid_worker_control_dir())
    for worker_id in returned_slots:
        for suffix in ("json", "running"):
            pending = directory / f".stop_{worker_id}.{suffix}"
            try:
                request = json.loads(pending.read_text())
            except FileNotFoundError:
                continue
            wait_hybrid_stopped(executor, worker_id, request.get("request_id"))
    _set_unavailable(executor, released_ids)
    if "hot_grants" in saved:
        restored = _wake_services(executor, saved, released_ids)
    else:
        restored = _restart_engines(executor, saved)
    if released_ids == {meta.instance_id for meta in saved["engines"]}:
        executor._lent_rollout = None
    else:
        saved["engines"] = [meta for meta in saved["engines"] if meta.instance_id not in released_ids]
        saved["stopped"] = [name for name in saved["stopped"] if name not in released_ids]
        for name in released_ids:
            saved["hot_grants"].pop(name)
        for wid in returned_slots:
            saved["slots"].pop(wid)
        saved["replica_devices"] = {wid: group for wid, group in saved["replica_devices"].items()
                                   if not physical.intersection(group)}
    executor._cluster_swap_training_slots = deepcopy(saved["slots"]) if executor._lent_rollout else {}
    if getattr(executor, "trainer", None) is not None:
        _stage_return(executor.trainer, restored)
    return restored


def _stage_return(trainer, restored):
    from .rollout_lifecycle import apply_availability

    pending = set(getattr(trainer, "_restored_rollouts_pending_publication", ()))
    pending.update(meta.instance_id for meta in restored)
    trainer._restored_rollouts_pending_publication = pending
    apply_availability(trainer, set(getattr(trainer, "_rollout_unavailable_ids", ())) | pending)


def _wake_services(executor, record, targets):
    restored = []
    for meta in record["engines"]:
        name = meta.instance_id
        if name not in targets:
            continue
        grant = record["hot_grants"][name]
        if executor._rollout_return_grants.get(name) != grant:
            reply = _loan_service(meta, "wake", grant, executor.config.global_resource_planner.vllm_ready_timeout_s)
            _confirm_hot_loan(meta, grant, reply, "woken")
            executor._rollout_return_grants[name] = grant
        restored.append(executor._process_meta[name])
    return restored


def cancel_reserved_routes(executor):
    if executor._reserved_loan_routes:
        # Even services whose sleep was never requested remain closed until
        # the next publication confirms the current version on every target.
        _stage_return(executor.trainer, [executor._process_meta[name] for name in executor._reserved_loan_routes])
        executor._reserved_loan_routes = None

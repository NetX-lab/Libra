from threading import RLock
from time import monotonic, sleep
from types import SimpleNamespace

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp

from RL_Framework.infra.elastic import rollout_lending as loans
from RL_Framework.infra.elastic.in_step_training import WaterlevelLoan
from RL_Framework.infra.elastic.rollout_lifecycle import reopen_after_publication
from RL_Framework.infra.execution.batch_dispatcher import BatchTaskDispatcher


def make_executor():
    shapes = {"A": ("a", [0, 1, 2, 3]), "B": ("b", [0, 1]), "C": ("b", [2, 3]), "D": ("d", [0])}
    owners = {name: SimpleNamespace(instance_id=name, host=host, gpus=gpus, tp=len(gpus), port=8000)
              for name, (host, gpus) in shapes.items()}
    planner = SimpleNamespace(trajectory_capacity_by_routes={"D": 4, "A,D": 12, "B,C,D": 10},
                              tp4_survivor_service_ids=[], tp4_loan_target="", waterlevel_max_replicas=2,
                              elastic_hybrid_min_rollout_gpus=1, tp4_borrow_threshold=8, vllm_ready_timeout_s=2, runtime_drain_timeout_s=3)
    return SimpleNamespace(config=SimpleNamespace(global_resource_planner=planner, n_samples=4,
                               heterogeneous_rollout=SimpleNamespace(instances=list(owners.values()))),
                           _process_meta=owners, _elastic_replica_size_gpus=lambda: 4,
                           _adopt_existing_rollout_processes=lambda: None, _lent_rollout=None, _in_step_loan=None,
                           _reserved_loan_routes=None, _rollout_loan_rollback=None, _rollout_return_grants={})


def test_select_measured_complete_services_by_replicas_devices_and_service_count():
    executor = make_executor()
    cfg = executor.config.global_resource_planner
    routes = [set("ABCD"), set("ABCD")]
    choose = lambda: loans.choose_waterlevel_candidate(executor, routes)
    assert (choose().targets, choose().replicas, choose().capacity) == (("A", "B", "C"), 2, 4)
    cfg.waterlevel_max_replicas = 1
    assert choose().targets == ("A",)
    cfg.waterlevel_max_replicas = 2
    del cfg.trajectory_capacity_by_routes["D"]
    assert choose().targets == ("A",)
    assert loans.choose_waterlevel_candidate(executor, routes, {("a", 1)}).targets == ("B", "C")
    routes[1] = {"A"}
    assert choose().targets == ("B", "C")
    cfg.tp4_loan_target = "A"
    assert choose() is None


def test_loan_skips_survivors_that_cannot_admit_one_grpo_group():
    executor = make_executor()
    cfg = executor.config.global_resource_planner
    cfg.trajectory_capacity_by_routes = {"D": 3, "B,C,D": 4}
    routes = [set("ABCD")]

    candidate = loans.choose_waterlevel_candidate(executor, routes)
    assert (candidate.targets, candidate.capacity) == (("A",), 4)
    del cfg.trajectory_capacity_by_routes["B,C,D"]
    assert loans.choose_waterlevel_candidate(executor, routes) is None


def test_reclaim_returns_all_services_without_a_usable_partial_capacity():
    executor = make_executor()
    cfg = executor.config.global_resource_planner
    cfg.trajectory_capacity_by_routes = {"D": 4, "A,D": 3, "B,C,D": 4}
    first, second, third = [executor._process_meta[name] for name in "ABC"]
    executor._lent_rollout = dict(engines=[first, second, third], replica_devices={
        "h1": loans.devices([first]), "h2": loans.devices([second, third]),
    })

    assert loans.waterlevel_return_targets(executor, reclaim_gpu_count=4) == {"B", "C"}
    assert loans.waterlevel_return_targets(executor, reclaim_devices={("a", 0)}) == set("ABC")


@pytest.mark.parametrize(("minimum", "required", "restored"), [
    (4, set(), {"A"}), (0, {("b", 0)}, {"B", "C"}), (0, set(), set()),
    (9, set(), {"A", "B", "C"}),
])
def test_reclaim_complete_replica_and_preserve_other_owned_slots(tmp_path, monkeypatch, minimum, required, restored):
    executor = make_executor()
    metas = [executor._process_meta[name] for name in "ABC"]
    groups = {"h1": loans.devices(metas[:1]), "h2": loans.devices(metas[1:])}
    all_slots = {f"{h}-{g}": {"host": h, "gpus": [g]} for h, g in loans.devices(metas)}
    grants = {m.instance_id: dict(owner="test", server_generation=1, server_instance_id=m.host + m.instance_id)
              for m in metas}
    executor._lent_rollout = dict(engines=metas, stopped=list("ABC"), slots=dict(all_slots),
                                  hot_grants=grants, replica_devices=groups, generation="first")
    assert loans.waterlevel_return_targets(executor, reclaim_gpu_count=minimum, reclaim_devices=required) == restored
    if not restored or len(restored) == 3:
        return
    executor._hybrid_worker_meta = {key: SimpleNamespace(host=min(group)[0], gpus=[g for _, g in group])
                                    for key, group in groups.items()}
    stops = []
    executor.wait_for_hybrid_training_tasks = lambda key: stops.append(("wait", key))
    executor._stop_hybrid_worker_process = lambda key: stops.append(("stop", key))
    executor._hybrid_worker_control_dir = lambda: tmp_path
    planner = executor.config.global_resource_planner
    manager = SimpleNamespace(lock=RLock(), loan_trajectory_limit=4)
    executor.trainer = SimpleNamespace(config=executor.config, rollout_engine=None, runtime_elastic_executor=executor,
                                       staleness_manager=manager, _rollout_unavailable_ids=set("ABC"))
    monkeypatch.setattr(loans, "_loan_service", lambda meta, action, grant, timeout: dict(
        **grant, closed=True, loan_phase="woken", loan_workers=[{"rank": r} for r in range(meta.tp)]))
    assert {m.instance_id for m in loans.return_rollout(executor, restored)} == restored
    name = "h1" if "A" in restored else "h2"
    assert stops == [("wait", name), ("stop", name)]
    held = executor._lent_rollout
    assert held["generation"] == "first" and set(held["replica_devices"]) == set(groups) - {name}
    assert loans.devices(held["engines"]) == {(s["host"], s["gpus"][0]) for s in held["slots"].values()}
    assert executor.trainer._restored_rollouts_pending_publication == restored and manager.loan_trajectory_limit == 4
    reopen_after_publication(executor.trainer)
    assert manager.loan_trajectory_limit == loans.survivor_capacity(executor.config, {"D"}.union(restored))
    assert executor.trainer._rollout_unavailable_ids == set("ABC") - restored


def run_source(rank, rendezvous):
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=f"file://{rendezvous}")
    try:
        executor = make_executor()
        handles = [SimpleNamespace(index=i, instance_id=n, is_ready=True) for i, n in enumerate("ABCD")]
        def withdraw(indices):
            for index in indices:
                handles[index].is_ready = False
        scheduler = SimpleNamespace(_instances=handles, _lock=RLock(), withdraw_instances=withdraw,
            wait_for_generations=lambda indices, timeout: None,
            routable_service_ids=lambda: {h.instance_id for h in handles if h.is_ready})
        unfinished = [5]
        manager = SimpleNamespace(lock=RLock(), current_batch_unfinished=lambda: unfinished[0],
                                  get_stats=lambda: SimpleNamespace(running=0), loan_trajectory_limit=None)
        dispatcher = BatchTaskDispatcher(None, manager, None)
        trainer = SimpleNamespace(rank=rank, config=executor.config, runtime_elastic_executor=executor,
            dispatcher=dispatcher, staleness_manager=manager, rollout_engine=SimpleNamespace(scheduler=scheduler),
            _is_rollout_source=lambda: True, _rollout_source_ranks=(0, 1), is_main_process=rank == 0,
            _trace_train_phase=lambda *a, **k: None)
        loan = WaterlevelLoan(trainer, 0)
        loan.prepare()
        loan.arm()
        assert not loan.withdrawn
        dist.barrier()
        if rank == 1:
            unfinished[0] = 3
            dispatcher.check_loan_observer()
        deadline = monotonic() + 8
        while not loan.withdrawn and monotonic() < deadline:
            sleep(.01)
        assert loan.withdrawn and scheduler.routable_service_ids() == {"D"}
        assert loan.receipt["current_batch_unfinished_trajectories"] == 8
        assert manager.loan_trajectory_limit == 4
        assert dispatcher._reserve_shared("running", 2)
        dist.barrier()
        assert not dispatcher._reserve_shared("running", 1)
        dist.barrier()
        if rank == 1:
            dispatcher._shared_loan.add("running", -2)
        dist.barrier()
        if rank == 0:
            assert dispatcher._reserve_shared("running", 2)
        loan.observer.join(5)
        assert not loan.observer.is_alive()
    finally:
        dist.destroy_process_group()


def test_two_sources_withdraw_together_and_share_freed_credits(tmp_path):
    mp.start_processes(run_source, args=(str(tmp_path / "init"),), nprocs=2, start_method="spawn")


def test_handoff_delivers_first_replica_during_other_service_drain(monkeypatch):
    from threading import Event
    executor = make_executor()
    selected = [executor._process_meta[name] for name in "ABC"]
    complete_a = Event()
    observed = []

    def drain(name):
        if name == "C":
            assert complete_a.wait(3)
    executor._await_source_drains = drain
    executor.rollout_engine = SimpleNamespace(scheduler=None)
    executor.trainer = SimpleNamespace()
    monkeypatch.setattr(loans, "_verified_hot_grant", lambda meta, owner:
                        dict(owner=owner, server_instance_id=meta.instance_id, server_generation=3))
    monkeypatch.setattr(loans, "_loan_service", lambda meta, action, grant, timeout: dict(
        **grant, closed=True, loan_phase="sleeping", loan_workers=[{"rank": r} for r in range(meta.tp)]))
    namespace = {address: f"worker{i}" for i, address in enumerate(sorted(loans.devices(selected)))}
    slots = {key: {"host": host, "gpus": [gpu]} for (host, gpu), key in namespace.items()}
    def acquired(record):
        held = {meta.instance_id for meta in record["engines"]}
        replicas = loans.loan_replica_capacity(selected, record["engines"], 4, 0)
        observed.append((held, replicas))
        if "A" in held and "C" not in held:
            assert replicas == 1
            complete_a.set()
    pending = dict(engines=list(selected), stopped=[], uncertain=[])
    assert loans._lend_hot_services(executor, selected, namespace, slots, pending, acquired) == slots
    assert observed[-1] == (set("ABC"), 2)
    assert executor._rollout_loan_rollback is None


def test_unconfirmed_sleep_keeps_composite_replica_out_and_recovers_other_service(monkeypatch):
    executor = make_executor()
    selected = [executor._process_meta[name] for name in "BC"]
    executor._await_source_drains = lambda name: None
    executor.rollout_engine = SimpleNamespace(scheduler=None)
    executor.trainer = SimpleNamespace(rollout_engine=None)
    pending = dict(engines=list(selected), stopped=[], uncertain=[])
    monkeypatch.setattr(loans, "_verified_hot_grant", lambda meta, owner:
                        dict(owner=owner, server_instance_id=meta.instance_id, server_generation=2))
    recovered = []
    allow_wake = []
    def status(meta):
        grant = pending["hot_grants"][meta.instance_id]
        import hashlib
        return dict(grant, tp_size=meta.tp, loan_phase="sleeping",
                    loan_owner_digest=hashlib.sha256(grant["owner"].encode()).hexdigest(), closed=True,
                    loan_workers=[{"rank": rank} for rank in range(meta.tp)])
    monkeypatch.setattr(loans, "_loan_status", status)
    def service(meta, action, grant, timeout):
        if meta.instance_id == "C" and (action == "sleep" or not allow_wake):
            raise TimeoutError("unconfirmed worker on C")
        if action == "wake":
            recovered.append(meta.instance_id)
        return dict(**grant, closed=True, loan_phase="woken" if action == "wake" else "sleeping",
                    loan_workers=[{"rank": r} for r in range(meta.tp)])
    monkeypatch.setattr(loans, "_loan_service", service)
    namespace = {address: f"worker{i}" for i, address in enumerate(sorted(loans.devices(selected)))}
    slots = {key: {"host": host, "gpus": [gpu]} for (host, gpu), key in namespace.items()}
    capacities = []
    loans._lend_hot_services(executor, selected, namespace, slots, pending,
                             lambda record: capacities.append(loans.loan_replica_capacity(selected, record["engines"], 4, 0)))
    assert capacities == [0] and recovered == ["B"] and executor._lent_rollout is None
    assert executor.trainer._restored_rollouts_pending_publication == {"B"}
    assert [m.instance_id for m in executor._rollout_loan_rollback["engines"]] == ["C"]
    allow_wake.append(True)
    loans._rollback_expansion(executor)
    assert recovered == ["B", "C"] and executor._rollout_loan_rollback is None
    assert executor.trainer._restored_rollouts_pending_publication == {"B", "C"}


@pytest.mark.parametrize("state_change", ["none", "generation", "other_owner", "ambiguous_timeout"])
def test_rollback_of_sleep_post_rejected_before_delivery(monkeypatch, state_change):
    import urllib.error
    from RL_Framework.scripts.serving_protocol import ServingState

    executor = make_executor()
    meta = executor._process_meta["A"]
    state = ServingState(meta.tp, sleep_enabled=True)
    executor.trainer = SimpleNamespace(rollout_engine=None)
    executor.rollout_engine = SimpleNamespace(scheduler=None)
    executor._await_source_drains = lambda name: None
    monkeypatch.setattr(loans, "_loan_status", lambda _: state.status())
    actions = []
    def service(_, action, grant, timeout):
        actions.append(action)
        if state_change == "generation":
            state.server_generation += 1
        elif state_change == "other_owner":
            state.closed, state.loan_owner, state.loan_phase = True, "another", "sleeping"
        elif state_change == "ambiguous_timeout":
            raise TimeoutError("no reply to the POST")
        raise urllib.error.URLError(ConnectionRefusedError("POST connection was refused"))
    monkeypatch.setattr(loans, "_loan_service", service)
    pending = dict(engines=[meta], stopped=[], uncertain=[])
    loans._lend_hot_services(executor, [meta], {}, {}, pending, lambda record: pytest.fail("no handoff"))
    assert actions == ["sleep"] and executor._rollout_return_grants == {}
    if state_change == "none":
        assert executor._rollout_loan_rollback is None
        assert executor.trainer._restored_rollouts_pending_publication == {"A"}
    else:
        assert executor._rollout_loan_rollback["engines"] == [meta]
        assert not executor.trainer._restored_rollouts_pending_publication


@pytest.mark.parametrize(("unfinished", "step", "reclaim", "expected"), [
    (8, 0, (), ("A", "B", "C")),
    (8, 0, (("b", 2),), ("A",)),
    (9, 0, (("b", 2),), ()),
    (8, 1, (("b", 2),), ()),
])
def test_post_uses_successor_deficit_and_actual_two_replica_ownership(unfinished, step, reclaim, expected):
    from RL_Framework.infra.elastic.in_step_training import finish_waterlevel_boundary
    executor = make_executor()
    metas = [executor._process_meta[name] for name in "ABC"]
    executor._lent_rollout = dict(engines=metas, replica_devices={"h1": loans.devices(metas[:1]),
                                                                  "h2": loans.devices(metas[1:])})
    signals = []
    def execute(decision, **_):
        signals.append(decision.elastic_hybrid_signal)
        return SimpleNamespace(applied=True)
    executor.execute = execute
    config = executor.config
    config.total_steps = 2
    config.global_resource_planner.tp4_retain_threshold = 8
    config.train_tp_size, config.train_dp_size = 4, 2
    config.train_cp_size = config.train_pp_size = config.micro_batch_size = 1
    config.n_total_gpus, config.max_concurrent_rollouts = 17, 16
    config.heterogeneous_rollout.tp_list = [meta.tp for meta in executor._process_meta.values()]
    trainer = SimpleNamespace(config=config, runtime_elastic_executor=executor,
                              _trace_train_phase=lambda *a, **k: None, _publish_runtime_boundary_transaction=None)
    receipt = dict(next_batch_unfinished_trajectories=unfinished)
    finish_waterlevel_boundary(trainer, step, {"experiment_loan": receipt}, reclaim_devices=reclaim)
    assert tuple(signals[0].loan_instance_ids) == expected
    assert signals[0].desired_replicas == (2 if len(expected) == 3 else len(expected))


def test_equal_gpu_and_service_counts_choose_stable_service_order():
    executor = make_executor()
    owners = executor._process_meta
    owners["E"] = SimpleNamespace(instance_id="E", host="e", gpus=list(range(4)), tp=4, port=8000)
    cfg = executor.config.global_resource_planner
    cfg.waterlevel_max_replicas = 1
    cfg.trajectory_capacity_by_routes = {"B,C,D,E": 10, "A,B,C,D": 10}
    executor._process_meta = dict(reversed(list(owners.items())))
    assert loans.choose_waterlevel_candidate(executor, [set(owners)]).targets == ("A",)

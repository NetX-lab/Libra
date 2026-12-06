"""Streamed GRPO update, admission and TP4 ownership boundaries."""

from types import SimpleNamespace

import pytest
from RL_Framework.infra.sync.staleness import StalenessManager
from RL_Framework.trainer.async_rl_trainer import AsyncRLTrainer


def test_incremental_release_keeps_the_last_slot_for_the_older_group():
    manager = StalenessManager(SimpleNamespace(get_version=lambda: 0), 8, 2, 1)
    manager.configure_groups(1)
    for index in range(4):
        assert manager.reserve_group(str(index), [index]) == 0
    for index in (0, 1, 2):
        manager.on_member_completed(str(index), index, 0)
    assert manager.select_ready_groups(0) == ["0", "1"]
    manager.retire_batch({"0", "1"}, 1)
    manager.on_publication(1)

    assert manager.reserve_group("4", [4]) == 1
    manager.on_member_completed("4", 4, 1)
    assert manager.select_ready_groups(1) == ["2"]
    assert manager.select_ready_groups(1) == []
    manager.on_member_completed("3", 3, 0)
    assert manager.select_ready_groups(1) == ["3"]
    manager.retire_batch({"2", "3"}, 2)


def test_current_waterlevel_counts_open_slots_and_claimed_groups_at_each_revision():
    manager = StalenessManager(SimpleNamespace(get_version=lambda: 0), 8, 4, 1)
    manager.configure_groups(2)
    manager.reserve_group("a", [0, 1])
    manager.on_member_completed("a", 0, 0)
    assert manager.current_batch_unfinished() == 3  # Includes the unreserved second slot.
    for group, first in (("b", 2), ("c", 4), ("d", 6)):
        manager.reserve_group(group, [first, first + 1])
    manager.on_member_completed("d", 6, 0)
    assert manager.current_batch_unfinished() == 3  # Partial prefetch for a later batch.
    manager.on_member_completed("c", 4, 0)
    manager.on_member_completed("c", 5, 0)
    assert manager.current_batch_unfinished() == 1  # Ready c can legally claim b's slot.
    assert manager.select_ready_groups(0) == ["c"]
    assert manager.current_batch_unfinished() == 1
    manager.on_member_completed("a", 1, 0)
    assert manager.select_ready_groups(0) == ["a"]
    assert manager.current_batch_unfinished() == 0
    manager.retire_batch({"a", "c"}, 1)
    assert manager.current_batch_unfinished() == 3  # The next update owns b and d.
    manager.on_publication(1)
    manager.reserve_group("e", [8, 9])
    for i in (8, 9):
        manager.on_member_completed("e", i, 1)
    assert manager.current_batch_unfinished() == 3  # e cannot displace either group due now.


def _waterlevel_scheduler():
    from threading import RLock

    handles = [SimpleNamespace(index=i, instance_id=f"rollout-{i}", is_ready=True) for i in range(7)]

    def withdraw(indices):
        for i in indices:
            handles[i].is_ready = False

    return SimpleNamespace(_lock=RLock(), _instances=handles, withdraw_instances=withdraw,
                           routable_service_ids=lambda: tuple(h.instance_id for h in handles if h.is_ready))


def test_current_waterlevel_at_arm_after_publication_can_withdraw_with_prefetch_over_80():
    from threading import Event
    from RL_Framework.infra.elastic.in_step_training import WaterlevelLoan
    from RL_Framework.infra.execution.batch_dispatcher import BatchTaskDispatcher, TaskInput
    from RL_Framework.infra.execution.async_runner import TaskResult

    manager = StalenessManager(SimpleNamespace(get_version=lambda: 5), 96, 96, 1)
    submitted = []
    runner = SimpleNamespace(paused=Event(), submit=lambda fn, task_id: submitted.append(task_id))
    dispatcher = BatchTaskDispatcher(runner, manager, lambda _: None)
    sched = _waterlevel_scheduler()
    cfg = SimpleNamespace(n_samples=4, global_resource_planner=SimpleNamespace(
        tp4_borrow_threshold=80, tp4_loan_target="rollout-0", tp4_survivor_capacity=80,
        tp4_survivor_service_ids=list(sched.routable_service_ids()[1:])))
    executor = SimpleNamespace(config=cfg, dispatcher=dispatcher, rollout_engine=SimpleNamespace(scheduler=sched),
                               _in_step_loan=None, _reserved_loan_routes=None, _lent_rollout=None,
                               _rollout_loan_rollback=None)
    trainer = SimpleNamespace(config=cfg, is_main_process=True, runtime_elastic_executor=executor,
                              dispatcher=dispatcher, rollout_engine=executor.rollout_engine,
                              train_engine=SimpleNamespace(optimizer_revision=5), _stream_publication_active=True, _stream_publication=None,
                              _trace_train_phase=lambda *args, **kwargs: None)
    dispatcher.start_production(iter(TaskInput(i, {}, group_id=str(i // 4), rollout_index=i % 4)
                                    for i in range(116)), 4)
    with dispatcher._input_cv:
        for _ in range(28):
            dispatcher._admit_group()

    def complete(i):
        dispatcher._accept_group_result(TaskResult({"grpo_group_id": str(i // 4), "sample_revision": 5},
                                                   i, 0., 1.))

    def submit(i):
        assert dispatcher._pending_inputs.popleft().task_id == i
        manager.on_member_submitted(str(i // 4), i)

    for i in range(96):
        submit(i)
    for i in range(16):
        complete(i)
    for i in range(96, 111):
        submit(i)
    candidate = dispatcher._get_next_task_for_submission()
    loan = WaterlevelLoan(trainer, 5)
    cfg.global_resource_planner.elastic_hybrid_min_rollout_gpus = 1
    cfg.global_resource_planner.waterlevel_max_replicas = 1
    cfg.global_resource_planner.trajectory_capacity_by_routes = {}
    executor._process_meta = {h.instance_id: SimpleNamespace(instance_id=h.instance_id, host=h.instance_id,
        port=8080, gpus=list(range(4 if h.index == 0 else 1)), tp=4 if h.index == 0 else 1) for h in sched._instances}
    executor._adopt_existing_rollout_processes = lambda: None
    executor._elastic_replica_size_gpus = lambda: 4
    loan.prepare()
    loan.arm()
    assert len(sched.routable_service_ids()) == 7
    trainer._stream_publication_active = False
    dispatcher.check_loan_observer()
    assert sched.routable_service_ids() == tuple(f"rollout-{i}" for i in range(1, 7))
    assert (loan.receipt["current_batch_unfinished_trajectories"],
            loan.receipt["global_unfinished_trajectories"]) == (80, 96)
    assert len(dispatcher._active_task_ids) == 112
    with dispatcher._input_cv:
        dispatcher._admit_group()
    assert len(dispatcher._active_task_ids) == 112

    # Submission was selected just before route withdrawal. It must wait
    # alongside the queued work until fewer than 80 are running.
    def candidate_at_withdrawal():
        dispatcher._shutdown_event.set()
        return candidate
    dispatcher._get_next_task_for_submission = candidate_at_withdrawal
    dispatcher._commit_loop()
    assert submitted == [] and dispatcher._pending_inputs[0].task_id == 111
    assert manager.get_stats().running == 95 and manager.get_capacity() == 0
    for i in range(16, 31):
        complete(i)
    assert manager.get_capacity() == 0
    complete(31)
    assert manager.get_capacity() == 1


def test_current_waterlevel_can_start_below_80_without_a_previous_crossing():
    from RL_Framework.infra.execution.batch_dispatcher import BatchTaskDispatcher, TaskInput
    from RL_Framework.infra.execution.async_runner import TaskResult

    manager = StalenessManager(SimpleNamespace(get_version=lambda: 0), 96, 96, 1)
    dispatcher = BatchTaskDispatcher(None, manager, None)
    dispatcher.start_production(iter(TaskInput(i, {}, group_id=str(i // 4), rollout_index=i % 4)
                                     for i in range(20)), 4)
    with dispatcher._input_cv:
        for _ in range(5):
            dispatcher._admit_group()
    for i in range(20):
        dispatcher._accept_group_result(TaskResult({"grpo_group_id": str(i // 4), "sample_revision": 0}, i, 0., 1.))
    sched = _waterlevel_scheduler()
    routes = sched.routable_service_ids()
    receipt = dict(waterlevel_threshold=80)
    assert dispatcher.withdraw_loan_routes(sched, {"rollout-0"}, routes, 80,
                                           lambda: True, receipt=receipt)
    assert receipt["current_batch_unfinished_trajectories"] == 76


def test_streamed_core_runs_before_installation_and_waits_before_adam(monkeypatch):
    import torch
    from RL_Framework.infra.elastic.in_step_training import WaterlevelLoan

    monkeypatch.setattr(WaterlevelLoan, "prepare", lambda _: None)
    monkeypatch.setattr(WaterlevelLoan, "arm", lambda _: None)

    trainer = object.__new__(AsyncRLTrainer)
    trainer.is_main_process = True
    trainer.runtime_elastic_executor = SimpleNamespace(_lent_rollout=None)
    trainer.rollout_engine = None
    trainer.config = SimpleNamespace(batch_size=4, n_samples=2, global_resource_planner=SimpleNamespace(
        tp4_borrow_threshold=0, tp4_loan_target="rollout-0"))
    trainer._stream_publication_active = True
    events = []

    def group(group_id):
        return [dict(grpo_group_id=group_id, grpo_rollout_index=i, task_id=(group_id, i),
                     rewards=torch.tensor([float(i)]), input_ids=torch.ones((1, 4), dtype=torch.long))
                for i in range(2)]

    staged = iter([group("early"), group("late")])
    trainer.dispatcher = SimpleNamespace(start_production=lambda *_: None, set_loan_observer=lambda *_: None,
        collect_ready_groups=lambda *_a, **_k: next(staged))
    poll = iter([None, ("send", None), None, ("installed", None)])
    trainer._poll_stream_publication = lambda: next(poll, None)
    trainer._trace_train_phase = lambda *_a, **_k: None

    def apply(event):
        events.append(event[0])
        if event[0] == "installed":
            trainer._stream_publication_active = False

    trainer._apply_stream_publication = apply

    def update(groups, *, global_sample_count):
        assert global_sample_count == 4
        for rows in groups:
            events.append(rows[0]["grpo_group_id"])
            assert all(row["advantages"].numel() == 1 for row in rows)
        assert not trainer._stream_publication_active
        events.append("adam")
        return {}, 0.

    trainer.train_engine = SimpleNamespace(
        optimizer_revision=1,
        align_distributed_trajectories=lambda rows, **_: rows,
        set_elastic_training_step=lambda *_: None,
        set_elastic_batch_partition=lambda *_: None,
        grpo_update_grouped=update,
    )
    _, _, batch, _, _ = trainer._run_streamed_core_update(1, iter(()), [])
    assert len(batch) == 4
    assert events == ["early", "send", "late", "installed", "adam"]


@pytest.mark.parametrize("held,step,unfinished,action", [
    (True, 3, 80, "retain"), (True, 4, 81, "return"), (True, 9, None, "return"),
    (False, 3, 70, "none"),
])
def test_current_waterlevel_post_only_retains_an_existing_loan(held, step, unfinished, action):
    from RL_Framework.trainer.async_rl_trainer import AsyncRLTrainer

    trainer = AsyncRLTrainer.__new__(AsyncRLTrainer)
    trainer.config = SimpleNamespace(
        total_steps=10, global_resource_planner=SimpleNamespace(tp4_waterlevel_enabled=True, tp4_retain_threshold=80),
        train_tp_size=4, train_pp_size=1, train_dp_size=1, train_cp_size=1, micro_batch_size=1,
        n_total_gpus=16, max_concurrent_rollouts=96,
        heterogeneous_rollout=SimpleNamespace(tp_list=[4, 2, 2, 1, 1, 1, 1]),
    )
    trainer._runtime_boundary_protocol = None
    trainer._runtime_reconfiguration_boundary = lambda *_: None
    trainer._trace_train_phase = lambda *args, **kwargs: None
    commands = []
    def execute(decision, **options):
        commands.append(decision.elastic_hybrid_signal)
        return SimpleNamespace(applied=True)
    trainer.runtime_elastic_executor = SimpleNamespace(

        _lent_rollout={"engines": [SimpleNamespace(instance_id="rollout-0", host="node-a", gpus=range(4))],
                       "replica_devices": {"hybrid": {("node-a", gpu) for gpu in range(4)}}} if held else None,
        _elastic_replica_size_gpus=lambda: 4, execute=execute,
    )
    stats = {"experiment_loan": {"next_batch_unfinished_trajectories": unfinished}}
    trainer._run_global_resource_planner_at_boundary(step, [], stats)
    assert stats["experiment_loan"]["post_action"] == action
    if held:
        signal, = commands
        assert signal.desired_replicas == (1 if action == "retain" else 0)
        assert signal.loan_instance_ids == (["rollout-0"] if action == "retain" else [])
    else:
        assert commands == []

def test_current_waterlevel_retained_step_uses_held_replica_without_new_withdrawal():
    from RL_Framework.infra.elastic.in_step_training import WaterlevelLoan

    executor = SimpleNamespace(_lent_rollout={"engines": [SimpleNamespace(instance_id="rollout-0")]},
                               _in_step_loan=SimpleNamespace(step=0))
    observations = []
    trainer = SimpleNamespace(is_main_process=True, runtime_elastic_executor=executor,
                              config=SimpleNamespace(global_resource_planner=SimpleNamespace(
                                  tp4_borrow_threshold=80, tp4_loan_target="rollout-0")),
                              train_engine=SimpleNamespace(), dispatcher=SimpleNamespace(
                                  set_loan_observer=observations.append))
    loan = WaterlevelLoan(trainer, 1)
    loan.prepare()
    loan.arm()
    loan.progress()
    loan.finish()
    assert loan.receipt["held_from_step"] == 0
    assert loan.receipt["targets"] == ["rollout-0"]
    assert observations == [None]


def test_ready_hybrid_claims_each_unstarted_group_once_and_closes_after_registration(monkeypatch, tmp_path):
    from threading import Event
    from RL_Framework.infra.elastic import weight_refresh
    from RL_Framework.infra.elastic.streamed_groups import held_core_groups

    worker_id = "hybrid-0"
    monkeypatch.setattr(weight_refresh, "ready_held_workers", lambda *_: [worker_id])
    first_grant = Event()
    closed_after = []
    assigned = []
    partitions = []
    registered = []

    class Channel:
        task_path = tmp_path / "hybrid.pt"

        def requested(self, sequence):
            return True

        def reply(self, sequence, rows):
            if rows is None:
                closed_after.append((tuple(registered), tuple(partitions)))
            else:
                assigned.append(rows[0])

    channel = Channel()

    def dispatch(step, *, claim_groups):
        assigned.extend(trainer._pending_hybrid_training_batches[worker_id])
        first_grant.set()
        return {worker_id: channel}

    batch = []
    evidence = {}
    engine = SimpleNamespace(optimizer_revision=0, elastic_gradient_domain=SimpleNamespace(
        active_hybrid_ids_for_core=lambda _: (worker_id,)),
        set_elastic_batch_partition=lambda core, total, workers: partitions.append((core, total, workers)),
        set_elastic_training_step=lambda step, workers: registered.extend(workers))
    trainer = SimpleNamespace(train_engine=engine, config=SimpleNamespace(batch_size=4, n_samples=1),
                              is_main_process=True, runtime_elastic_executor=SimpleNamespace(),
                              _poll_stream_publication=lambda: None,
                              _trace_train_phase=lambda *a, **kw: None,
                              _refresh_nonblocking_elastic_membership=lambda: None,
                              _dispatch_hybrid_training_batches=dispatch)

    def fill(remaining):
        if not batch:
            batch.extend("abcd")
            remaining.update({key: [key] for key in batch})
        return True

    loan = SimpleNamespace(started=True, receipt={"held_from_step": 0}, finish=lambda: None, boundary_due=lambda: False)
    owned = held_core_groups(trainer, 0, batch, [worker_id], fill, loan, evidence)
    core = next(owned)
    assert first_grant.wait(2)
    core.extend(row for group in owned for row in group)
    assert core[0] == "a" and assigned
    assert sorted(core + assigned) == sorted(batch)
    assert evidence == {"core_group_ids": core, "core_group_ids_by_replica": {"dp0": core},
                        "hybrid_group_ids": {worker_id: assigned}}
    assert closed_after == [((worker_id,), ((len(core), 4, {worker_id: len(assigned)}),))]


def _start_with_failed_dispatcher(rank, store):
    import torch.distributed as dist
    from datetime import timedelta
    from unittest.mock import patch
    from RL_Framework.infra.elastic.in_step_training import WaterlevelLoan

    dist.init_process_group("gloo", init_method=store.as_uri(), world_size=2, rank=rank,
                            timeout=timedelta(seconds=15))
    try:
        def start(*_):
            raise OSError("previous rollout failed")

        trainer = AsyncRLTrainer.__new__(AsyncRLTrainer)
        trainer.is_main_process = rank == 0
        trainer.config = SimpleNamespace(batch_size=96, n_samples=4, global_resource_planner=SimpleNamespace(
            tp4_borrow_threshold=80, tp4_loan_target="rollout-0"))
        trainer.train_engine = SimpleNamespace(optimizer_revision=1)
        trainer.dispatcher = SimpleNamespace(start_production=start) if rank == 0 else None
        with patch.object(WaterlevelLoan, "prepare", lambda _: None), pytest.raises(
                RuntimeError, match="Streamed update 1 could not start: OSError: previous rollout failed"):
            trainer._run_streamed_core_update(1, iter(()), [])
    finally:
        dist.destroy_process_group()


def test_dispatcher_error_at_next_update_reaches_all_core_ranks(tmp_path):
    import torch.multiprocessing as mp

    mp.start_processes(_start_with_failed_dispatcher, args=(tmp_path / "store",), nprocs=2, start_method="spawn")


def _independent_claims(rank, directory):
    import time
    from datetime import timedelta
    from RL_Framework.infra.elastic.streamed_groups import held_core_groups
    import torch.distributed as dist

    from RL_Framework.tests.gloo_lifecycle import gloo_process_group

    with gloo_process_group(init_method=(directory / "stores").as_uri(), world_size=4, rank=rank,
                            timeout=timedelta(seconds=15)):
        from RL_Framework.engine.megatron_core_train_engine import MegatronCoreTrainEngine
        dp = rank // 2
        groups = [dist.new_group([i, i + 1]) for i in (0, 2)]
        engine = MegatronCoreTrainEngine.__new__(MegatronCoreTrainEngine)
        engine.train_tp_size = 2
        engine.rank = rank
        engine._parallel_state = lambda: SimpleNamespace(
            get_tensor_model_parallel_src_rank=lambda: 2*dp,
            get_tensor_model_parallel_group=lambda: groups[dp])
        config = SimpleNamespace(batch_size=10, n_samples=1)
        hybrid_workers = ("h1", "h2")
        domain = SimpleNamespace(active_hybrid_ids_for_core=lambda dp: hybrid_workers if dp == "dp1" else ())
        local = {}
        engine.get_data_parallel_rank = lambda: dp
        engine.get_data_parallel_world_size = lambda: 2
        engine.is_batch_source = lambda: rank % 2 == 0
        engine.optimizer_revision = 0
        engine.elastic_gradient_domain = domain
        engine.set_elastic_batch_partition = lambda *partition: local.update(partition=partition)
        engine.set_elastic_training_step = lambda step, workers: local.update(workers=workers)
        trainer = SimpleNamespace(is_main_process=rank == 0, train_engine=engine, config=config,
            _trace_train_phase=lambda *a, **kw: None, _poll_stream_publication=lambda: None,
            _refresh_nonblocking_elastic_membership=lambda: None)

        # No Hybrid is eligible until DP0 owns its first group. A single
        # source then supplies both Hybrids while DP0 is still computing it.
        trainer.runtime_elastic_executor = SimpleNamespace(ready_in_step_hybrids=lambda _: (
            hybrid_workers if (directory / "busy").exists() else ()))
        grants = {}
        closed = {}
        class Channel:
            def __init__(self, worker):
                self.worker = worker
                self.task_path = directory / worker
            def requested(self, seq):
                # H1 asks for its second group, then works on it while DP1
                # finishes its first. Keep the mock from draining the batch
                # before DP1 has had an opportunity to ask again.
                return self.worker == "h1" and (seq == 1 or (directory / "dp1-repeat").exists())
            def reply(self, seq, group):
                if group is None:
                    closed[self.worker] = seq
                else:
                    grants[self.worker].extend(group)
                    (directory / "repeat").touch()

        def dispatch(step, *, claim_groups):
            worker, rows = next(iter(trainer._pending_hybrid_training_batches.items()))
            grants[worker] = list(rows)
            return {worker: Channel(worker)}
        trainer._dispatch_hybrid_training_batches = dispatch
        batch, evidence, assigned = [], {}, []
        def fill(pending):
            if not batch:
                ids = ["src0:0", "src1:0"]
            elif len(batch) == 2 and (directory / "busy").exists():
                ids = [f"src0:{i}" for i in range(1, 5)]
            elif len(batch) == 6 and (directory / "repeat").exists():
                ids = [f"src1:{i}" for i in range(1, 5)]
            else:
                return
            batch.extend(ids)
            pending.update((key, [key]) for key in ids)

        dist.barrier()
        loan = SimpleNamespace(started=True, replicas=2, receipt={}, finish=lambda: None, boundary_due=lambda: False)
        for rows in held_core_groups(trainer, 0, batch, (), fill, loan, evidence):
            assigned.extend(rows)
            if len(assigned) == 1 and rank == 0:
                (directory / "busy").touch()
                until = time.monotonic() + 6
                while not all((directory / key).exists() for key in ("repeat", "dp1-repeat")):
                    assert time.monotonic() < until
                    time.sleep(.01)
            elif len(assigned) > 1 and rank == 2:
                (directory / "dp1-repeat").touch()
        all_assignments = [None] * 4
        dist.all_gather_object(all_assignments, assigned)
        assert local["partition"][:2] == (len(assigned), 10)
        assert set(local["workers"]) == (set(hybrid_workers) if dp else set())
        if rank == 0:
            assert all_assignments[0] == all_assignments[1] and all_assignments[2] == all_assignments[3]
            all_assignments = all_assignments[::2]
            for i, ids in enumerate(all_assignments):
                assert ids == evidence["core_group_ids_by_replica"][f"dp{i}"]
            assert evidence["hybrid_group_ids"] == grants
            assert all(count == len(grants[worker]) for worker, count in closed.items())
            all_ids = all_assignments[0] + all_assignments[1] + grants["h1"] + grants["h2"]
            assert sorted(all_ids) == sorted(set(batch)) and len(all_ids) == 10
            assert len(grants["h1"]) >= 2 and len(grants["h2"]) == 1


def test_busy_core_does_not_block_other_core_or_two_hybrids(tmp_path):
    import torch.multiprocessing as mp
    mp.start_processes(_independent_claims, args=(tmp_path,), nprocs=4, start_method="spawn")


def _claim_error_while_peer_busy(rank, directory):
    from datetime import timedelta
    import os
    import time
    import torch.distributed as dist
    from RL_Framework.infra.elastic.streamed_groups import held_core_groups

    os.environ["ROLLOUT_RANK_READY_TIMEOUT"] = "4"
    dist.init_process_group("gloo", init_method=(directory / "store").as_uri(), rank=rank, world_size=2,
                            timeout=timedelta(seconds=10))
    try:
        engine = SimpleNamespace(is_batch_source=lambda: True, get_data_parallel_rank=lambda: rank,
                                 get_data_parallel_world_size=lambda: 2)
        trainer = SimpleNamespace(train_engine=engine, is_main_process=rank == 0,
            config=SimpleNamespace(batch_size=3, n_samples=1), runtime_elastic_executor=None,
            _trace_train_phase=lambda *a, **kw: None, _poll_stream_publication=lambda: None)
        loan = SimpleNamespace(started=False, boundary_due=lambda: False)
        batch = []

        def fill(pending):
            if not batch:
                batch.extend(["first", "second"])
                pending.update((group, [group]) for group in batch)
            elif (directory / "busy").exists():
                raise RuntimeError("source failed during peer backward")

        def wait_for(name):
            deadline = time.monotonic() + 5
            while not (directory / name).exists():
                assert time.monotonic() < deadline
                time.sleep(.01)

        dist.barrier()
        with pytest.raises(RuntimeError, match="source failed during peer backward"):
            for _ in held_core_groups(trainer, 0, batch, (), fill, loan, {}):
                if rank:
                    (directory / "busy").touch()
                    wait_for("main-exited")
                else:
                    wait_for("busy")
        if not rank:
            (directory / "main-exited").touch()
    finally:
        dist.destroy_process_group()


def test_busy_core_receives_terminal_error_after_main_exits(tmp_path):
    import torch.multiprocessing as mp
    mp.start_processes(_claim_error_while_peer_busy, args=(tmp_path,), nprocs=2, start_method="spawn")

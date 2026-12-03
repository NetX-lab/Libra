"""Exercise the physical loan and restoration with the shipped seven-service placement."""
from pathlib import Path
from threading import RLock
from types import SimpleNamespace

import pytest

from RL_Framework.config import load_config
from RL_Framework.infra.elastic import rollout_lending
from RL_Framework.infra.elastic.in_step_lending import reserve_in_step_routes
from RL_Framework.infra.elastic.rollout_lifecycle import reopen_after_publication
from RL_Framework.infra.elastic.runtime_executor import RuntimeElasticExecutor
from RL_Framework.infra.execution.batch_dispatcher import BatchTaskDispatcher
from RL_Framework.infra.scheduling.cmlfq_cost_scheduler import CMLFQCostScheduler
from RL_Framework.scripts.run_r2e_qwen3_14b_16gpu import bind_placement


@pytest.mark.parametrize("final_update", [False, True])
def test_tp4_route_drains_then_requires_owned_wake_and_publication(tmp_path, monkeypatch, final_update):
    preset = Path(__file__).resolve().parents[1] / "configs/r2e_qwen3_14b_16gpu_tp4_waterlevel.yaml"
    config = load_config(str(preset))
    config, _ = bind_placement(config, ["core", "tp4", "tp2", "tp1"], tmp_path / "model", tmp_path)
    cfg = config.global_resource_planner
    target = cfg.tp4_loan_target
    scheduler = CMLFQCostScheduler(buckets=config.heterogeneous_rollout.scheduling.cmlfq_buckets)
    rollout = SimpleNamespace(scheduler=scheduler)
    manager = SimpleNamespace(lock=RLock(), current_batch_unfinished=lambda: 80, loan_trajectory_limit=None)
    dispatcher = BatchTaskDispatcher(None, manager, None)
    executor = RuntimeElasticExecutor(config=config, planner=None, rollout_engine=rollout, dispatcher=dispatcher)
    trainer = SimpleNamespace(config=config, runtime_elastic_executor=executor, rollout_engine=rollout,
                              dispatcher=dispatcher, staleness_manager=manager, _restored_rollouts_pending_publication=set())
    executor.trainer = trainer
    for idx, meta in enumerate(executor._desired_rollout_processes(None)):
        executor._process_meta[meta.instance_id] = meta
        scheduler.register_instance(idx, meta.instance_id, meta.tp)
        assert ("--enable-sleep-mode" in meta.command) == (meta.instance_id == target)
    meta = executor._process_meta[target]
    initial = scheduler.routable_service_ids()
    receipt = {"waterlevel_threshold": 80}
    scheduler.set_instances_available([1], False)
    assert not reserve_in_step_routes(trainer, 1, (target,), scheduler.routable_service_ids(), receipt=receipt)
    scheduler.set_instances_available([1], True)
    assert reserve_in_step_routes(trainer, 1, (target,), initial, receipt=receipt)
    executor._in_step_loan = SimpleNamespace(step=1)
    assert set(scheduler.routable_service_ids()) == set(cfg.tp4_survivor_service_ids)
    assert manager.loan_trajectory_limit == cfg.tp4_survivor_capacity

    events = []
    monkeypatch.setattr(rollout_lending, "_loan_status", lambda _: dict(sleep_enabled=True,
                        server_generation_verified=True, tp_size=4, server_instance_id="physical", server_generation=5))
    monkeypatch.setattr(scheduler, "wait_for_generations", lambda indices, timeout: events.append(("drain", indices)))
    wake_ranks = [0, 1, 2]

    def service(instance, action, grant, timeout):
        assert instance.instance_id == target and grant["server_instance_id"] == "physical"
        events.append((action, grant["owner"]))
        return dict(**grant, closed=True, loan_phase="sleeping" if action == "sleep" else "woken",
                    loan_workers=[dict(rank=r) for r in (range(4) if action == "sleep" else wake_ranks)])

    monkeypatch.setattr(rollout_lending, "_loan_service", service)
    slots = rollout_lending.lend_rollout(executor, 4, instance_ids=[target])
    assert {tuple(slot["gpus"]) for slot in slots.values()} == {(0,), (1,), (2,), (3,)}
    assert all(slot["host"] == "tp4" for slot in slots.values())
    assert events[0] == ("drain", [0]) and events[1][0] == "sleep"
    grant = executor._lent_rollout["hot_grants"][target]
    with pytest.raises(RuntimeError, match="confirm woken"):
        rollout_lending.return_rollout(executor)
    assert executor._lent_rollout and target not in scheduler.routable_service_ids()
    if final_update:
        trainer.dispatcher = executor.dispatcher = None
    wake_ranks.append(3)
    assert rollout_lending.return_rollout(executor) == [meta]
    assert events[2:] == [("wake", grant["owner"])] * 2
    assert executor._rollout_return_grants == {target: grant}
    assert target not in scheduler.routable_service_ids()
    reopen_after_publication(trainer)
    assert scheduler.routable_service_ids() == initial
    assert manager.loan_trajectory_limit is None and executor._rollout_return_grants == {}

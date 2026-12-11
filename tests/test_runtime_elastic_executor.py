import json
from pathlib import Path
import shlex
import sys
from threading import Event
from types import SimpleNamespace

import pytest

from RL_Framework.config import AsyncRLConfig, HeterogeneousInstanceConfig
from RL_Framework.infra.execution.batch_dispatcher import BatchTaskDispatcher, TaskInput
from RL_Framework.infra.cost_model.global_resource_planner import (
    ElasticHybridSignal,
    GlobalResourcePlanner,
)
from RL_Framework.infra.elastic.runtime_executor import (
    ManagedRolloutProcess,
    RuntimeElasticExecutor,
)
from RL_Framework.infra.sync.staleness import StalenessManager

try:
    from RL_Framework.infra.elastic.hybrid_pool import (
        ElasticHybridPool,
        JoinState,
        ReplicaRole,
    )
except ModuleNotFoundError:
    ElasticHybridPool = None
    JoinState = None
    ReplicaRole = None


class FakeDispatcher:
    def __init__(self):
        self.events = []

    def pause(self):
        self.events.append("pause")

    def wait_until_idle(self, timeout=3600.0):
        self.events.append(f"drain:{timeout}")

    def resume(self):
        self.events.append("resume")


class FakeRolloutEngine:
    def __init__(self):
        self.calls = []

    def reconfigure_from_plan(self, plan, config):
        self.calls.append((plan.rollout_tp_list, config.rollout_gpus))


def _config() -> AsyncRLConfig:
    cfg = AsyncRLConfig(
        model_path="/tmp/fake-model",
        train_gpus=2,
        rollout_gpus=2,
        train_tp_size=1,
        train_pp_size=1,
        train_dp_size=2,
        micro_batch_size=1,
        batch_size=8,
        n_total_gpus=4,
        max_seq_length=4096,
    )
    cfg.global_resource_planner.enabled = True
    cfg.global_resource_planner.train_backend = "analytic"
    cfg.global_resource_planner.rollout_backend = "analytic"
    cfg.global_resource_planner.plan_interval = 1
    cfg.global_resource_planner.warmup_steps = 0
    cfg.global_resource_planner.min_history_size = 4
    cfg.global_resource_planner.min_gain_ratio = 0.0
    cfg.global_resource_planner.reconfiguration_cost_s = 0.0
    cfg.global_resource_planner.allowed_train_tp = [1, 2]
    cfg.global_resource_planner.allowed_train_pp = [1]
    cfg.global_resource_planner.allowed_rollout_tp = [1, 2, 4]
    cfg.global_resource_planner.micro_batch_sizes = [1]
    return cfg


def _decision(cfg: AsyncRLConfig):
    planner = GlobalResourcePlanner.from_config(cfg)
    decision = planner.plan_if_needed(
        step=0,
        config=cfg,
        batch=[
            {"input_len": 128, "output_len": 4096},
            {"input_len": 128, "output_len": 4096},
            {"input_len": 128, "output_len": 4096},
            {"input_len": 128, "output_len": 4096},
        ],
    )
    assert decision.candidate_plan is not None
    decision.should_reconfigure = True
    return planner, decision


@pytest.mark.parametrize('slots', [
    {},
    {'rollout0': {'host': 'a', 'gpus': [0]}},
    {'rollout0': {'host': 'a', 'gpus': [0]}, 'rollout1': {'host': 'b', 'gpus': [1]}},
    {'rollout0': {'host': 'a', 'gpus': [0]}, 'rollout1': {'host': 'a', 'gpus': [0]}},
])
@pytest.mark.parametrize('existing_replica', [False, True])
def test_real_hybrid_join_requires_safely_lent_complete_single_host_slots(
    monkeypatch, slots, existing_replica,
):
    from types import SimpleNamespace
    from unittest.mock import Mock

    cfg = _config()
    cfg.train_gpus, cfg.rollout_gpus = 4, 6
    cfg.train_tp_size, cfg.train_dp_size = 2, 2
    cfg.global_resource_planner.hybrid_worker_launch_enabled = True
    executor = RuntimeElasticExecutor(config=cfg, planner=GlobalResourcePlanner.from_config(cfg))
    core = {f'dp{i}': SimpleNamespace(role='core_training') for i in range(2)}
    candidates = {f'rollout{i}': SimpleNamespace(role='hybrid_rollout') for i in range(4)}
    active = ([SimpleNamespace(worker_id='old0', role='hybrid_training'),
               SimpleNamespace(worker_id='old1', role='hybrid_training')]
              if existing_replica else [])
    active_before = [(worker.worker_id, worker.role) for worker in active]
    replicas = {'existing': active} if active else {}
    join = Mock(side_effect=AssertionError('unsafe physical allocation reached join'))
    executor.elastic_pool = SimpleNamespace(
        snapshot=lambda: {**core, **candidates}, replica_snapshot=lambda: replicas,
        join_replica=join,
    )
    executor._cluster_swap_training_slots = slots
    monkeypatch.setattr(executor, '_desired_hybrid_workers', lambda *_: 4 if active else 2)
    capture = Mock(side_effect=AssertionError('unsafe physical allocation reached capture'))
    monkeypatch.setattr(executor, '_capture_core_snapshot', capture)

    actions = executor._reconfigure_training_pool(4, None, SimpleNamespace())

    assert actions == ['join_replica_capacity_shortfall:1']
    capture.assert_not_called()
    join.assert_not_called()
    assert [(worker.worker_id, worker.role) for worker in replicas.get('existing', [])] == active_before
    assert not executor._pending_hybrid_joins


def test_real_hybrid_join_groups_confirmed_slots_by_host_before_capture(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest.mock import Mock

    cfg = _config()
    cfg.train_gpus, cfg.rollout_gpus = 4, 4
    cfg.train_tp_size, cfg.train_dp_size = 2, 2
    cfg.global_resource_planner.hybrid_worker_launch_enabled = True
    executor = RuntimeElasticExecutor(config=cfg, planner=GlobalResourcePlanner.from_config(cfg))
    core = {f'dp{i}': SimpleNamespace(role='core_training') for i in range(2)}
    candidates = {f'rollout{i}': SimpleNamespace(role='hybrid_rollout') for i in range(4)}
    join = Mock(return_value=SimpleNamespace(generation=1))
    executor.elastic_pool = SimpleNamespace(
        snapshot=lambda: {**core, **candidates}, replica_snapshot=lambda: {}, join_replica=join,
        activation_guard=lambda *_: nullcontext(),
    )
    executor._cluster_swap_training_slots = {
        f'rollout{i}': {'host': 'a' if i % 2 == 0 else 'b', 'gpus': [i // 2]}
        for i in range(4)
    }
    monkeypatch.setattr(executor, '_desired_hybrid_workers', lambda *_: 2)
    capture = Mock()
    monkeypatch.setattr(executor, '_capture_core_snapshot', capture)

    actions = executor._reconfigure_training_pool(4, None, SimpleNamespace())

    capture.assert_called_once()
    assert join.call_args.args[1] == ('rollout0', 'rollout2')
    assert any(action.startswith('join_replica_submitted:') for action in actions)
    assert not any('shortfall' in action for action in actions)


def test_runtime_executor_applies_rollout_reconfiguration():
    cfg = _config()
    planner, decision = _decision(cfg)
    dispatcher = FakeDispatcher()
    engine = FakeRolloutEngine()
    executor = RuntimeElasticExecutor(
        config=cfg,
        planner=planner,
        rollout_engine=engine,
        dispatcher=dispatcher,
    )

    result = executor.execute(decision)

    assert result.applied
    assert dispatcher.events == ["pause", "drain:3600.0", "resume"]
    assert "apply_config" in result.actions
    assert "reconfigure_rollout_engine" in result.actions
    assert engine.calls == [(decision.candidate_plan.rollout_tp_list, cfg.rollout_gpus)]
    assert cfg.heterogeneous_rollout.instances


def test_runtime_executor_preserves_external_rollout_config_when_disabled():
    cfg = _config()
    cfg.heterogeneous_rollout.instances = [
        HeterogeneousInstanceConfig(
            instance_id="external0",
            tp=1,
            gpus=[0],
            host="192.0.2.20",
            port=8000,
        ),
        HeterogeneousInstanceConfig(
            instance_id="external1",
            tp=1,
            gpus=[1],
            host="192.0.2.22",
            port=8000,
        ),
    ]
    cfg.global_resource_planner.apply_to_runtime = False
    cfg.global_resource_planner.runtime_manage_rollout_processes = False
    cfg.global_resource_planner.runtime_reconfigure_training = True
    cfg.global_resource_planner.runtime_training_pool_plan_only = True
    original_instances = [vars(instance).copy() for instance in cfg.heterogeneous_rollout.instances]
    planner, decision = _decision(cfg)
    engine = FakeRolloutEngine()
    executor = RuntimeElasticExecutor(
        config=cfg,
        planner=planner,
        rollout_engine=engine,
    )

    result = executor.execute(decision)

    assert result.applied
    assert "preserve_external_rollout_config" in result.actions
    assert "apply_config" not in result.actions
    assert "reconfigure_rollout_engine" not in result.actions
    assert engine.calls == []
    assert [vars(instance).copy() for instance in cfg.heterogeneous_rollout.instances] == original_instances


def test_runtime_executor_requests_training_join_when_enabled():
    if ElasticHybridPool is None:
        pytest.skip("torch is not installed in this local environment")

    cfg = _config()
    planner, decision = _decision(cfg)
    decision.candidate_plan.train_config.dp = 3
    decision.candidate_plan.rollout_config.tp_list = [1]
    cfg.global_resource_planner.runtime_reconfigure_training = True
    cfg.global_resource_planner.runtime_training_pool_plan_only = False
    pool = ElasticHybridPool(
        core_train_workers=["core0"],
        core_rollout_workers=["rollout0", "rollout1"],
        zero_sync_steps=0,
    )
    executor = RuntimeElasticExecutor(
        config=cfg,
        planner=planner,
        elastic_pool=pool,
    )

    result = executor.execute(decision)

    assert any(action.startswith("join_training:") for action in result.training_actions)
    assert cfg.train_gpus == 2
    assert cfg.train_dp_size == 2
    pool.close()


def test_runtime_executor_uses_training_pool_target_without_core_resize():
    if ElasticHybridPool is None:
        pytest.skip("torch is not installed in this local environment")

    cfg = _config()
    planner, decision = _decision(cfg)
    cfg.global_resource_planner.runtime_reconfigure_training = True
    cfg.global_resource_planner.runtime_training_pool_target_gpus = 4
    cfg.global_resource_planner.runtime_training_pool_plan_only = False
    pool = ElasticHybridPool(
        core_train_workers=["core0"],
        core_rollout_workers=["rollout0", "rollout1", "rollout2"],
        zero_sync_steps=0,
    )
    executor = RuntimeElasticExecutor(
        config=cfg,
        planner=planner,
        elastic_pool=pool,
    )

    result = executor.execute(decision)

    assert len(
        [
            action
            for action in result.training_actions
            if action.startswith("join_training:")
        ]
    ) == 2
    assert cfg.train_gpus == 2
    assert cfg.train_dp_size == 2
    pool.close()


def test_runtime_executor_applies_grp_signal_with_non_blocking_join():
    if ElasticHybridPool is None:
        pytest.skip("torch is not installed in this local environment")

    cfg = _config()
    cfg.global_resource_planner.runtime_reconfigure_training = True
    cfg.global_resource_planner.runtime_training_pool_plan_only = False
    cfg.global_resource_planner.elastic_hybrid_require_planner_signal = True
    cfg.global_resource_planner.elastic_hybrid_max_workers = 1
    planner, decision = _decision(cfg)
    decision.elastic_hybrid_signal = ElasticHybridSignal(
        step=0,
        desired_workers=1,
        current_workers=0,
        max_workers=1,
        action="join",
        reason="training_bottleneck",
        train_rollout_ratio=2.0,
        rollout_pressure=0.1,
        ttl_steps=10,
    )
    fetch_started = Event()
    release_fetch = Event()
    fetch_finished = Event()

    def slow_fetch(*_args):
        fetch_started.set()
        release_fetch.wait(timeout=5.0)
        fetch_finished.set()
        return 1

    pool = ElasticHybridPool(
        core_train_workers=["core0"],
        core_rollout_workers=["rollout0"],
        snapshot_fetcher=slow_fetch,
        zero_sync_steps=0,
    )
    executor = RuntimeElasticExecutor(
        config=cfg,
        planner=planner,
        elastic_pool=pool,
    )

    try:
        result = executor.execute(decision)
        assert fetch_started.wait(timeout=5.0)
        assert not fetch_finished.is_set(), "execute must return while the snapshot is still loading"
        assert any(
            action.startswith("join_training_submitted:rollout0")
            for action in result.training_actions
        )
        assert executor.hybrid_runtime_state()["joining_hybrid_workers"] == 1
    finally:
        release_fetch.set()
        pool.close()


def test_peer_state_does_not_activate_a_joining_hybrid_replica():
    if ElasticHybridPool is None:
        pytest.skip("torch is not installed in this local environment")

    cfg = _config()
    cfg.global_resource_planner.runtime_reconfigure_training = True
    cfg.global_resource_planner.runtime_training_pool_plan_only = False
    cfg.global_resource_planner.runtime_training_pool_target_gpus = 3
    planner, decision = _decision(cfg)
    pool = ElasticHybridPool(
        core_train_workers=["dp0", "dp1"],
        core_rollout_workers=["rollout0"],
        zero_sync_steps=1,
    )
    pool.gradient_domain.request_join("rollout0", "dp0")
    executor = RuntimeElasticExecutor(
        config=cfg,
        planner=planner,
        elastic_pool=pool,
    )

    joining = executor._peer_training_reconfiguration_state(
        decision.candidate_plan
    )
    assert joining["hybrid_targets"] == {"rollout0": "dp0"}
    assert joining["active_hybrid_ids"] == []
    assert joining["activate_hybrids"] is False

    pool.gradient_domain.mark_active("rollout0")
    active = executor._peer_training_reconfiguration_state(
        decision.candidate_plan
    )
    assert active["active_hybrid_ids"] == ["rollout0"]
    assert active["activate_hybrids"] is True
    pool.close()


def test_runtime_executor_release_signal_cancels_pending_join_immediately():
    if ElasticHybridPool is None:
        pytest.skip("torch is not installed in this local environment")

    cfg = _config()
    cfg.global_resource_planner.runtime_reconfigure_training = True
    cfg.global_resource_planner.runtime_training_pool_plan_only = False
    cfg.global_resource_planner.elastic_hybrid_require_planner_signal = True
    cfg.global_resource_planner.elastic_hybrid_max_workers = 1
    planner, join_decision = _decision(cfg)
    join_decision.elastic_hybrid_signal = ElasticHybridSignal(
        step=1,
        desired_workers=1,
        current_workers=0,
        max_workers=1,
        action="join",
        reason="training_bottleneck",
        train_rollout_ratio=2.0,
        rollout_pressure=0.1,
        ttl_steps=10,
    )
    release_fetch = __import__("threading").Event()
    pool = ElasticHybridPool(
        core_train_workers=["core0"],
        core_rollout_workers=["rollout0"],
        snapshot_fetcher=lambda *_args: release_fetch.wait(timeout=2.0) or 1,
        zero_sync_steps=0,
    )
    executor = RuntimeElasticExecutor(
        config=cfg,
        planner=planner,
        elastic_pool=pool,
    )
    executor.execute(join_decision)

    release_signal = ElasticHybridSignal(
        step=2,
        desired_workers=0,
        current_workers=1,
        max_workers=1,
        action="release",
        reason="protect_rollout_capacity",
        train_rollout_ratio=0.5,
        rollout_pressure=1.0,
        ttl_steps=10,
        joining_workers=1,
    )
    executor.accept_planner_signal(release_signal)

    assert executor.hybrid_runtime_state()["pending_hybrid_joins"] == 0
    worker = pool.snapshot()["rollout0"]
    assert worker.role == ReplicaRole.HYBRID_ROLLOUT
    assert worker.join_state == JoinState.CANCELLED
    release_fetch.set()
    pool.close()


def test_runtime_executor_does_not_rejoin_hybrids_after_target_is_reached():
    if ElasticHybridPool is None:
        pytest.skip("torch is not installed in this local environment")

    cfg = _config()
    planner, decision = _decision(cfg)
    cfg.global_resource_planner.runtime_reconfigure_training = True
    cfg.global_resource_planner.runtime_training_pool_target_gpus = 3
    cfg.global_resource_planner.runtime_training_pool_plan_only = False
    pool = ElasticHybridPool(
        require_state_ack=False,  # Pure scheduling-state simulation; no worker/backend.
        core_train_workers=["core0"],
        core_rollout_workers=["rollout0", "rollout1"],
        zero_sync_steps=0,
    )
    executor = RuntimeElasticExecutor(
        config=cfg,
        planner=planner,
        elastic_pool=pool,
    )

    first = executor.execute(decision)
    second = executor.execute(decision)
    active_hybrids = [
        worker
        for worker in pool.snapshot().values()
        if getattr(worker.role, "value", worker.role)
        in {"hybrid_training", "hybrid_joining"}
    ]

    assert any(action.startswith("join_training:") for action in first.training_actions)
    assert not any(action.startswith("join_training:") for action in second.training_actions)
    assert any(
        action.startswith("training_gpus_unchanged:3:active_hybrids=1")
        for action in second.training_actions
    )
    assert len(active_hybrids) == 1
    pool.close()


def test_retain_two_tp4_hybrids_reports_twelve_training_gpus():
    cfg = _config()
    cfg.train_gpus, cfg.train_tp_size, cfg.train_dp_size = 4, 4, 1
    cfg.rollout_gpus, cfg.n_total_gpus = 12, 16
    core = SimpleNamespace(role="core_training")
    replicas = {
        name: [SimpleNamespace(role="hybrid_training") for _ in range(4)]
        for name in ("hybrid0", "hybrid1")
    }
    pool = SimpleNamespace(snapshot=lambda: {"dp0": core}, replica_snapshot=lambda: replicas)
    executor = RuntimeElasticExecutor(config=cfg, planner=GlobalResourcePlanner.from_config(cfg))
    executor.elastic_pool = pool

    actions = executor._reconfigure_training_pool(4, None, SimpleNamespace(), in_step_replicas=2)

    assert actions == [
        "training_gpus_unchanged:12:active_hybrid_replicas=2",
        "training_gpus_unchanged:12:active_hybrids=2",
    ]


def test_runtime_executor_auto_creates_pool_and_attaches_train_engine():
    if ElasticHybridPool is None:
        pytest.skip("torch is not installed in this local environment")

    class FakeTrainEngine:
        current_version = 7

        def __init__(self):
            self.snapshots = []
            self.domain = None

        def get_elastic_core_replica_ids(self):
            return ["dp0"]

        def capture_elastic_state_snapshot(self, worker_id, target_core_id):
            self.snapshots.append((worker_id, target_core_id))
            return self.current_version

        def set_elastic_gradient_domain(self, domain):
            self.domain = domain

    cfg = _config()
    planner, decision = _decision(cfg)
    decision.candidate_plan.train_config.dp = 3
    decision.candidate_plan.rollout_config.tp_list = [1]
    cfg.global_resource_planner.runtime_reconfigure_training = True
    cfg.global_resource_planner.runtime_training_pool_plan_only = False
    train_engine = FakeTrainEngine()
    executor = RuntimeElasticExecutor(
        config=cfg,
        planner=planner,
        train_engine=train_engine,
    )

    result = executor.execute(decision)
    handles = [
        worker for worker in executor.elastic_pool.snapshot().values()
        if getattr(worker.role, "value", worker.role) == "hybrid_joining"
    ]

    assert result.applied
    assert train_engine.domain is executor.elastic_pool.gradient_domain
    assert any(action.startswith("join_training:") for action in result.training_actions)
    assert handles or train_engine.snapshots
    executor.close()


def test_runtime_executor_creates_decoupled_elastic_domain_by_default():
    if ElasticHybridPool is None:
        pytest.skip("torch is not installed in this local environment")

    class FakeTrainEngine:
        current_version = 7

        def __init__(self):
            self.domain = None
            self.core_group_requested = False

        def get_elastic_core_replica_ids(self):
            return ["dp0"]

        def get_elastic_core_process_group(self):
            self.core_group_requested = True
            return "core-dp"

        def capture_elastic_state_snapshot(self, worker_id, target_core_id):
            del worker_id, target_core_id
            return self.current_version

        def set_elastic_gradient_domain(self, domain):
            self.domain = domain

    cfg = _config()
    planner, decision = _decision(cfg)
    decision.candidate_plan.train_config.dp = 3
    decision.candidate_plan.rollout_config.tp_list = [1]
    cfg.global_resource_planner.runtime_reconfigure_training = True
    cfg.global_resource_planner.runtime_training_pool_plan_only = False
    train_engine = FakeTrainEngine()
    executor = RuntimeElasticExecutor(
        config=cfg,
        planner=planner,
        train_engine=train_engine,
    )

    result = executor.execute(decision)

    assert result.applied
    assert train_engine.domain is executor.elastic_pool.gradient_domain
    assert train_engine.domain.decoupled_communication_domains
    assert train_engine.domain.process_group is None
    assert train_engine.core_group_requested
    assert train_engine.domain.communication_state()["has_core_process_group"]
    executor.close()


def test_runtime_executor_training_pool_plan_only_does_not_attach_domain():
    class FakeTrainEngine:
        current_version = 7

        def __init__(self):
            self.domain = None

        def get_elastic_core_replica_ids(self):
            return ["dp0", "dp1"]

        def set_elastic_gradient_domain(self, domain):
            self.domain = domain

    cfg = _config()
    planner, decision = _decision(cfg)
    cfg.global_resource_planner.runtime_reconfigure_training = True
    cfg.global_resource_planner.runtime_training_pool_plan_only = True
    cfg.global_resource_planner.runtime_training_pool_target_gpus = 4
    train_engine = FakeTrainEngine()
    executor = RuntimeElasticExecutor(
        config=cfg,
        planner=planner,
        train_engine=train_engine,
    )

    result = executor.execute(decision)

    assert result.applied
    assert "training_pool_plan_only" in result.training_actions
    assert any(
        action.startswith("plan_join_training:")
        for action in result.training_actions
    )
    assert executor.elastic_pool is None
    assert train_engine.domain is None


def test_runtime_executor_adopts_prewarmed_training_worker_before_pause(tmp_path, monkeypatch):
    from unittest.mock import Mock

    # Exercise ownership/ordering without leaving a real shell/sleep process.
    process = Mock(pid=12345)
    process.poll.return_value = None
    process.terminate.side_effect = lambda: setattr(process.poll, "return_value", 0)
    monkeypatch.setattr(
        "RL_Framework.infra.elastic.runtime_executor.subprocess.Popen",
        lambda *args, **kwargs: process,
    )
    if ElasticHybridPool is None:
        pytest.skip("torch is not installed in this local environment")

    class FakeTrainEngine:
        current_version = 3
        optimizer_revision = 3

        def get_elastic_lane_state(self):
            return {"data_parallel_rank": 0, "tensor_parallel_rank": 0,
                    "pipeline_parallel_rank": 0, "context_parallel_rank": 0}

        def __init__(self):
            self.snapshots = []
            self.domain = None

        def get_elastic_core_replica_ids(self):
            return ["dp0"]

        def capture_elastic_state_snapshot(self, worker_id, target_core_id):
            self.snapshots.append((worker_id, target_core_id))
            return self.current_version

        def get_elastic_state_snapshot_path(self, version):
            return f"ehp://fake-state:12345/revision-{version}"

        def set_elastic_gradient_domain(self, domain):
            self.domain = domain

    class OrderedDispatcher(FakeDispatcher):
        def __init__(self, events):
            super().__init__()
            self.shared_events = events

        def pause(self):
            self.shared_events.append("pause")
            super().pause()

    class FakeRuntimeExecutor(RuntimeElasticExecutor):
        def __init__(self, events, **kwargs):
            super().__init__(**kwargs)
            self.events = events

        def _capture_core_snapshot(self):
            # This test isolates prewarm ordering; simulate the collective
            # capture of every configured core DP lane without real workers.
            import json
            path = tmp_path / "capture.json"
            path.write_text(json.dumps({"format": "libra-ehp-lanes-v1", "optimizer_revision": 3,
                                        "snapshot_id": "simulated-collective",
                                        "lanes": {f"dp{i}": {"0": f"ehp://fake/dp{i}"}
                                                  for i in range(self.config.train_dp_size)}}))
            self._snapshot_manifests[3] = str(path)
            return str(path)

        def _ensure_gradient_server(self):
            class Endpoint:
                host = "127.0.0.1"
                port = 12345
                authkey = "auth"

            class Server:
                endpoint = Endpoint()

                def close(self):
                    pass

            self.gradient_server = Server()

        def _launch_prewarmed_hybrid_worker(
            self,
            *,
            worker_id,
            target_core_id,
            command,
            snapshot_path,
        ):
            self.events.append(f"prewarm:{worker_id}")
            meta = super()._launch_prewarmed_hybrid_worker(
                worker_id=worker_id,
                target_core_id=target_core_id,
                command=command,
                snapshot_path=snapshot_path,
            )
            return meta

        def _is_hybrid_worker_running(self, worker_id):
            return worker_id in self._hybrid_worker_meta

    cfg = _config()
    cfg.global_resource_planner.hybrid_worker_task_dir = str(tmp_path / "tasks")
    cfg.global_resource_planner.runtime_reconfigure_training = True
    cfg.global_resource_planner.runtime_training_pool_plan_only = False
    cfg.global_resource_planner.runtime_training_pool_target_gpus = 4
    cfg.global_resource_planner.hybrid_worker_launch_enabled = True
    cfg.global_resource_planner.hybrid_training_prewarm_enabled = True
    cfg.global_resource_planner.hybrid_worker_command_template = "sleep 3600"
    planner, decision = _decision(cfg)
    events = []
    train_engine = FakeTrainEngine()
    executor = FakeRuntimeExecutor(
        events,
        config=cfg,
        planner=planner,
        train_engine=train_engine,
        dispatcher=OrderedDispatcher(events),
    )
    # The fake prewarm process does not execute a physical rollout stop. Model
    # the confirmed loan explicitly instead of relying on an unowned fallback.
    monkeypatch.setattr(
        'RL_Framework.infra.elastic.rollout_lending.lend_rollout',
        lambda *_: {'rollout0': {'host': '', 'gpus': [0]}},
    )

    result = executor.execute(decision)

    assert result.applied
    assert events.index("prewarm:rollout0") < events.index("pause")
    assert any(
        action.startswith("prewarm_hybrid_worker:rollout0->")
        for action in result.training_actions
    )
    assert any(
        action.startswith("join_training_submitted:rollout0->")
        for action in result.training_actions
    )
    assert not any(
        action.startswith("launch_hybrid_worker_after_join:")
        for action in result.training_actions
    )
    executor.close()


def test_runtime_executor_cluster_swap_gives_rollout_gpu_to_training():
    if ElasticHybridPool is None:
        pytest.skip("torch is not installed in this local environment")

    class SwapRuntimeExecutor(RuntimeElasticExecutor):
        def __init__(self, events, **kwargs):
            super().__init__(**kwargs)
            self.events = events

        def _stop_rollout_process(self, instance_id):
            self.events.append(f"stop_rollout:{instance_id}")
            meta = self._process_meta.pop(instance_id)
            return [meta]

        def _start_one_rollout_process(self, meta):
            self.events.append(f"start_rollout:{meta.instance_id}")
            started = ManagedRolloutProcess(
                instance_id=meta.instance_id,
                command=meta.command,
                pid=100 + len(self.events),
                gpus=list(meta.gpus),
                port=meta.port,
                host=meta.host,
                tp=meta.tp,
            )
            self._process_meta[started.instance_id] = started
            return started

        def _reconfigure_training_pool(self, current_train_gpus, plan, result):
            self.events.append("training_pool")
            return super()._reconfigure_training_pool(
                current_train_gpus,
                plan,
                result,
            )

    cfg = _config()
    cfg.global_resource_planner.runtime_manage_rollout_processes = True
    cfg.global_resource_planner.runtime_reconfigure_training = True
    cfg.global_resource_planner.runtime_training_pool_plan_only = False
    cfg.global_resource_planner.runtime_cluster_swap_enabled = True
    cfg.global_resource_planner.runtime_training_pool_target_gpus = 3
    cfg.global_resource_planner.hybrid_worker_launch_enabled = False
    planner, decision = _decision(cfg)
    decision.candidate_plan.train_config.dp = 3
    decision.candidate_plan.rollout_config.tp_list = [1]
    pool = ElasticHybridPool(
        core_train_workers=["core0"],
        core_rollout_workers=["rollout0", "rollout1"],
        zero_sync_steps=0,
    )
    events = []
    executor = SwapRuntimeExecutor(
        events,
        config=cfg,
        planner=planner,
        elastic_pool=pool,
        rollout_engine=FakeRolloutEngine(),
    )
    executor._process_meta["old0"] = ManagedRolloutProcess(
        instance_id="old0",
        command="old0",
        pid=-1,
        gpus=[2],
        port=cfg.heterogeneous_rollout.vllm_base_port,
        host="127.0.0.1",
        tp=1,
        adopted=True,
    )
    executor._process_meta["old1"] = ManagedRolloutProcess(
        instance_id="old1",
        command="old1",
        pid=-1,
        gpus=[3],
        port=cfg.heterogeneous_rollout.vllm_base_port + 1,
        host="127.0.0.1",
        tp=1,
        adopted=True,
    )

    result = executor.execute(decision)

    assert result.applied
    assert "reconfigure_rollout_processes:cluster_swap" in result.actions
    assert events.index("stop_rollout:old0") < events.index("training_pool")
    assert any(
        action.startswith("join_training:rollout")
        for action in result.training_actions
    )
    pool.close()


def test_runtime_executor_cluster_swap_returns_training_gpu_to_rollout():
    if ElasticHybridPool is None:
        pytest.skip("torch is not installed in this local environment")

    class SwapRuntimeExecutor(RuntimeElasticExecutor):
        def __init__(self, events, **kwargs):
            super().__init__(**kwargs)
            self.events = events

        def _start_one_rollout_process(self, meta):
            self.events.append(f"start_rollout:{meta.instance_id}")
            started = ManagedRolloutProcess(
                instance_id=meta.instance_id,
                command=meta.command,
                pid=100 + len(self.events),
                gpus=list(meta.gpus),
                port=meta.port,
                host=meta.host,
                tp=meta.tp,
            )
            self._process_meta[started.instance_id] = started
            return started

        def _reconfigure_training_pool(self, current_train_gpus, plan, result):
            self.events.append("training_pool")
            return super()._reconfigure_training_pool(
                current_train_gpus,
                plan,
                result,
            )

    cfg = _config()
    cfg.train_gpus = 4
    cfg.rollout_gpus = 0
    cfg.train_dp_size = 4
    cfg.n_total_gpus = 4
    cfg.global_resource_planner.runtime_manage_rollout_processes = True
    cfg.global_resource_planner.runtime_reconfigure_training = True
    cfg.global_resource_planner.runtime_training_pool_plan_only = False
    cfg.global_resource_planner.runtime_cluster_swap_enabled = True
    cfg.global_resource_planner.runtime_training_pool_target_gpus = 2
    planner, decision = _decision(cfg)
    decision.candidate_plan.train_config.dp = 2
    decision.candidate_plan.rollout_config.tp_list = [1, 1]
    pool = ElasticHybridPool(
        require_state_ack=False,  # Pure scheduling-state simulation; no worker/backend.
        core_train_workers=["core0", "core1"],
        core_rollout_workers=["rollout0", "rollout1"],
        zero_sync_steps=0,
    )
    pool.join_training("rollout0", "core0").result(timeout=1)
    pool.join_training("rollout1", "core0").result(timeout=1)
    events = []
    executor = SwapRuntimeExecutor(
        events,
        config=cfg,
        planner=planner,
        elastic_pool=pool,
        rollout_engine=FakeRolloutEngine(),
    )

    result = executor.execute(decision)

    assert result.applied
    assert events.index("training_pool") < events.index("start_rollout:grp_tp1_0")
    assert any(
        action.startswith("release_to_rollout:rollout")
        for action in result.training_actions
    )
    assert "reconfigure_rollout_processes:cluster_swap" in result.actions
    pool.close()


def test_cluster_swap_adopts_same_physical_rollout_and_filters_training_slots():
    class SwapRuntimeExecutor(RuntimeElasticExecutor):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.started = []
            self.stopped = []

        def _stop_rollout_process(self, instance_id):
            self.stopped.append(instance_id)
            meta = self._process_meta.pop(instance_id)
            return [meta]

        def _start_one_rollout_process(self, meta):
            self.started.append(meta.instance_id)
            started = ManagedRolloutProcess(
                instance_id=meta.instance_id,
                command=meta.command,
                pid=100 + len(self.started),
                gpus=list(meta.gpus),
                port=meta.port,
                host=meta.host,
                tp=meta.tp,
            )
            self._process_meta[started.instance_id] = started
            return started

        def _wait_rollout_process_start_ready(self, meta):
            return None

        def _reconfigure_rollout_engine(self, plan, *, wait_ready):
            self._rollout_engine_reconfigured = True

    cfg = _config()
    cfg.train_gpus = 8
    cfg.rollout_gpus = 8
    cfg.global_resource_planner.runtime_training_pool_target_gpus = 10
    cfg.heterogeneous_rollout.vllm_base_port = 8000
    cfg.heterogeneous_rollout.instances = [
        HeterogeneousInstanceConfig(
            instance_id="grp_tp4_0",
            tp=4,
            gpus=[0, 1, 2, 3],
            host="gn023",
            port=8000,
        ),
        HeterogeneousInstanceConfig(
            instance_id="grp_tp2_1",
            tp=2,
            gpus=[0, 1],
            host="gn024",
            port=8001,
        ),
    ]
    planner, decision = _decision(cfg)
    executor = SwapRuntimeExecutor(config=cfg, planner=planner)
    executor._process_meta["initial_override_tp4_0"] = ManagedRolloutProcess(
        instance_id="initial_override_tp4_0",
        command="old-keep",
        pid=-1,
        gpus=[0, 1, 2, 3],
        port=8000,
        host="gn023",
        tp=4,
        adopted=True,
    )
    executor._process_meta["initial_override_tp4_1"] = ManagedRolloutProcess(
        instance_id="initial_override_tp4_1",
        command="old-split",
        pid=-1,
        gpus=[0, 1, 2, 3],
        port=8001,
        host="gn024",
        tp=4,
        adopted=True,
    )

    stopped, started = executor._cluster_swap_reconfigure_rollout_processes(
        decision.candidate_plan
    )
    assigned = executor._assign_cluster_swap_training_slots(
        stopped,
        current_train_gpus=8,
        plan=decision.candidate_plan,
    )

    assert "initial_override_tp4_0" not in executor.stopped
    assert "grp_tp4_0" in executor._process_meta
    assert executor._process_meta["grp_tp4_0"].pid == -1
    assert [meta.instance_id for meta in stopped] == ["initial_override_tp4_1"]
    assert executor.started == ["grp_tp2_1"]
    assert assigned == {
        "rollout0": {"host": "gn024", "gpus": [2]},
        "rollout1": {"host": "gn024", "gpus": [3]},
    }


def test_runtime_executor_diff_reconfigures_only_changed_rollout_instances():
    class FakeRuntimeExecutor(RuntimeElasticExecutor):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.started = []
            self.stopped = []

        def _start_one_rollout_process(self, meta):
            self.started.append(meta.instance_id)
            started = ManagedRolloutProcess(
                instance_id=meta.instance_id,
                command=meta.command,
                pid=100 + len(self.started),
                gpus=list(meta.gpus),
                port=meta.port,
                host=meta.host,
                tp=meta.tp,
            )
            old = self._process_meta.get(meta.instance_id)
            if old is not None and not self._same_rollout_process(old, meta):
                old_list = getattr(self, "_blue_green_old_processes", [])
                old_list.append((old, self._processes.get(meta.instance_id)))
                self._blue_green_old_processes = old_list
            self._process_meta[started.instance_id] = started
            return started

        def _stop_rollout_process(self, instance_id):
            self.stopped.append(instance_id)
            meta = self._process_meta.pop(instance_id)
            return [meta]

        def _stop_process_meta(self, meta, proc):
            del proc
            self.stopped.append(meta.instance_id)
            return [meta]

    cfg = _config()
    cfg.global_resource_planner.runtime_manage_rollout_processes = True
    cfg.global_resource_planner.runtime_rollout_reconfigure_strategy = "diff"
    planner, decision = _decision(cfg)
    planner.apply_plan_to_config(decision.candidate_plan, cfg)
    cfg.heterogeneous_rollout.instances[0].instance_id = "keep"
    cfg.heterogeneous_rollout.instances[0].gpus = [2]
    cfg.heterogeneous_rollout.instances[0].tp = 1
    if len(cfg.heterogeneous_rollout.instances) == 1:
        cfg.heterogeneous_rollout.instances.append(
            type(cfg.heterogeneous_rollout.instances[0])(
                instance_id="replace",
                tp=1,
                gpus=[3],
                host="127.0.0.1",
            )
        )
    cfg.heterogeneous_rollout.instances[1].instance_id = "replace"
    cfg.heterogeneous_rollout.instances[1].gpus = [3]
    cfg.heterogeneous_rollout.instances[1].tp = 1

    executor = FakeRuntimeExecutor(config=cfg, planner=planner)
    executor._process_meta["keep"] = ManagedRolloutProcess(
        instance_id="keep",
        command="old",
        pid=11,
        gpus=[2],
        port=cfg.heterogeneous_rollout.vllm_base_port,
        host="127.0.0.1",
        tp=1,
    )
    executor._process_meta["replace"] = ManagedRolloutProcess(
        instance_id="replace",
        command="old",
        pid=12,
        gpus=[9],
        port=cfg.heterogeneous_rollout.vllm_base_port + 1,
        host="127.0.0.1",
        tp=1,
    )

    stopped, started = executor._reconfigure_rollout_processes(
        decision.candidate_plan
    )

    assert [m.instance_id for m in stopped] == ["replace"]
    assert [m.instance_id for m in started] == ["replace"]
    assert executor.started == ["replace"]
    assert executor.stopped == ["replace"]
    assert "keep" in executor._process_meta


def test_runtime_executor_can_disable_dynamic_reconfiguration():
    cfg = _config()
    cfg.global_resource_planner.runtime_dynamic_reconfiguration_enabled = False
    planner, decision = _decision(cfg)
    dispatcher = FakeDispatcher()
    engine = FakeRolloutEngine()
    executor = RuntimeElasticExecutor(
        config=cfg,
        planner=planner,
        rollout_engine=engine,
        dispatcher=dispatcher,
    )

    result = executor.execute(decision)

    assert not result.applied
    assert result.reason == "runtime_dynamic_reconfiguration_disabled"
    assert dispatcher.events == []
    assert engine.calls == []


def test_runtime_executor_blue_green_uses_spare_port_before_cutover():
    class ReadyRolloutEngine(FakeRolloutEngine):
        def wait_for_ready(self, timeout=300.0):
            self.calls.append(("ready", timeout))

    class FakeRuntimeExecutor(RuntimeElasticExecutor):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.started = []
            self.stopped = []

        def _start_one_rollout_process(self, meta):
            self.started.append((meta.instance_id, meta.port, list(meta.gpus), meta.tp))
            started = ManagedRolloutProcess(
                instance_id=meta.instance_id,
                command=meta.command,
                pid=100 + len(self.started),
                gpus=list(meta.gpus),
                port=meta.port,
                host=meta.host,
                tp=meta.tp,
            )
            old = self._process_meta.get(meta.instance_id)
            if old is not None and not self._same_rollout_process(old, meta):
                old_list = getattr(self, "_blue_green_old_processes", [])
                old_list.append((old, self._processes.get(meta.instance_id)))
                self._blue_green_old_processes = old_list
            self._process_meta[started.instance_id] = started
            return started

        def _stop_process_meta(self, meta, proc):
            del proc
            self.stopped.append((meta.instance_id, meta.port))
            return [meta]

    cfg = _config()
    cfg.global_resource_planner.runtime_manage_rollout_processes = True
    cfg.global_resource_planner.runtime_rollout_reconfigure_strategy = "blue_green"
    cfg.global_resource_planner.vllm_ready_timeout_s = 12.0
    planner, decision = _decision(cfg)
    planner.apply_plan_to_config(decision.candidate_plan, cfg)
    cfg.heterogeneous_rollout.instances[0].instance_id = "replace"
    cfg.heterogeneous_rollout.instances[0].tp = 2
    cfg.heterogeneous_rollout.instances[0].gpus = [2, 3]
    cfg.heterogeneous_rollout.instances[0].port = cfg.heterogeneous_rollout.vllm_base_port
    cfg.heterogeneous_rollout.instances = [cfg.heterogeneous_rollout.instances[0]]

    engine = ReadyRolloutEngine()
    executor = FakeRuntimeExecutor(config=cfg, planner=planner, rollout_engine=engine)
    executor._process_meta["replace"] = ManagedRolloutProcess(
        instance_id="replace",
        command="old",
        pid=11,
        gpus=[2],
        port=cfg.heterogeneous_rollout.vllm_base_port,
        host="127.0.0.1",
        tp=1,
    )

    stopped, started = executor._reconfigure_rollout_processes(decision.candidate_plan)

    assert started[0].port == cfg.heterogeneous_rollout.vllm_base_port + 1
    assert cfg.heterogeneous_rollout.instances[0].port == started[0].port
    assert engine.calls[0][0] == decision.candidate_plan.rollout_tp_list
    assert ("ready", 12.0) in engine.calls
    assert stopped[0].instance_id == "replace"
    assert executor.stopped == [("replace", cfg.heterogeneous_rollout.vllm_base_port)]


def test_runtime_executor_prewarms_rollout_before_dispatcher_pause():
    class ReadyRolloutEngine(FakeRolloutEngine):
        def wait_for_ready(self, timeout=300.0):
            self.calls.append(("ready", timeout))

    class OrderedDispatcher(FakeDispatcher):
        def __init__(self, events):
            super().__init__()
            self.shared_events = events

        def pause(self):
            self.shared_events.append("pause")
            super().pause()

        def wait_until_idle(self, timeout=3600.0):
            self.shared_events.append("drain")
            super().wait_until_idle(timeout=timeout)

        def resume(self):
            self.shared_events.append("resume")
            super().resume()

    class FakeRuntimeExecutor(RuntimeElasticExecutor):
        def __init__(self, events, **kwargs):
            super().__init__(**kwargs)
            self.events = events

        def _start_one_rollout_process(self, meta):
            self.events.append(f"start:{meta.instance_id}:{meta.port}")
            started = ManagedRolloutProcess(
                instance_id=meta.instance_id,
                command=meta.command,
                pid=100 + len(self.events),
                gpus=list(meta.gpus),
                port=meta.port,
                host=meta.host,
                tp=meta.tp,
            )
            old = self._process_meta.get(meta.instance_id)
            if old is not None and not self._same_rollout_process(old, meta):
                old_list = getattr(self, "_blue_green_old_processes", [])
                old_list.append((old, self._processes.get(meta.instance_id)))
                self._blue_green_old_processes = old_list
            self._process_meta[started.instance_id] = started
            return started

        def _wait_rollout_process_start_ready(self, meta):
            self.events.append(f"ready:{meta.instance_id}:{meta.port}")

        def _stop_rollout_process(self, instance_id):
            self.events.append(f"stop:{instance_id}")
            return super()._stop_rollout_process(instance_id)

        def _terminate_external_pid(self, meta):
            self.events.append(f"terminate:{meta.instance_id}")

        def _run_external_stop(self, meta):
            self.events.append(f"external_stop:{meta.instance_id}")

    cfg = _config()
    cfg.global_resource_planner.vllm_stop_command_template = "test-owned-stop {instance_id}"
    cfg.global_resource_planner.runtime_manage_rollout_processes = True
    cfg.global_resource_planner.runtime_rollout_reconfigure_strategy = "prewarm"
    cfg.global_resource_planner.runtime_wait_rollout_process_start_ready = True
    cfg.global_resource_planner.runtime_post_rollout_stop_grace_s = 0.0
    cfg.heterogeneous_rollout.available_gpus = [0, 1, 2, 3]
    planner, decision = _decision(cfg)
    events = []
    dispatcher = OrderedDispatcher(events)
    engine = ReadyRolloutEngine()
    executor = FakeRuntimeExecutor(
        events,
        config=cfg,
        planner=planner,
        rollout_engine=engine,
        dispatcher=dispatcher,
    )
    executor._process_meta["old"] = ManagedRolloutProcess(
        instance_id="old",
        command="old",
        pid=-1,
        gpus=[0],
        port=cfg.heterogeneous_rollout.vllm_base_port,
        host="127.0.0.1",
        tp=1,
        adopted=True,
    )

    result = executor.execute(decision)

    assert result.applied
    first_start = next(i for i, event in enumerate(events) if event.startswith("start:"))
    pause_index = events.index("pause")
    assert first_start < pause_index
    assert any(action == "prewarm_rollout_processes" for action in result.actions)
    assert any(
        action == "reconfigure_rollout_processes:prewarm"
        for action in result.actions
    )
    assert any(event == "stop:old" for event in events)
    assert engine.calls[0][0] == decision.candidate_plan.rollout_tp_list


def test_runtime_executor_prewarm_falls_back_when_no_spare_capacity():
    class OrderedDispatcher(FakeDispatcher):
        def __init__(self, events):
            super().__init__()
            self.shared_events = events

        def pause(self):
            self.shared_events.append("pause")
            super().pause()

    class FakeRuntimeExecutor(RuntimeElasticExecutor):
        def __init__(self, events, **kwargs):
            super().__init__(**kwargs)
            self.events = events

        def _start_one_rollout_process(self, meta):
            self.events.append(f"start:{meta.instance_id}:{meta.port}")
            started = ManagedRolloutProcess(
                instance_id=meta.instance_id,
                command=meta.command,
                pid=100 + len(self.events),
                gpus=list(meta.gpus),
                port=meta.port,
                host=meta.host,
                tp=meta.tp,
            )
            self._process_meta[started.instance_id] = started
            return started

        def _wait_rollout_process_start_ready(self, meta):
            self.events.append(f"ready:{meta.instance_id}:{meta.port}")

        def _terminate_external_pid(self, meta):
            self.events.append(f"terminate:{meta.instance_id}")

        def _run_external_stop(self, meta):
            self.events.append(f"external_stop:{meta.instance_id}")

    cfg = _config()
    cfg.global_resource_planner.vllm_stop_command_template = "test-owned-stop {instance_id}"
    cfg.global_resource_planner.runtime_manage_rollout_processes = True
    cfg.global_resource_planner.runtime_rollout_reconfigure_strategy = "prewarm"
    cfg.global_resource_planner.runtime_prewarm_no_spare_fallback_strategy = "restart_all"
    cfg.global_resource_planner.runtime_post_rollout_stop_grace_s = 0.0
    planner, decision = _decision(cfg)
    events = []
    executor = FakeRuntimeExecutor(
        events,
        config=cfg,
        planner=planner,
        rollout_engine=FakeRolloutEngine(),
        dispatcher=OrderedDispatcher(events),
    )
    executor._process_meta["old0"] = ManagedRolloutProcess(
        instance_id="old0",
        command="old0",
        pid=-1,
        gpus=[0],
        port=cfg.heterogeneous_rollout.vllm_base_port,
        host="127.0.0.1",
        tp=1,
        adopted=True,
    )
    executor._process_meta["old1"] = ManagedRolloutProcess(
        instance_id="old1",
        command="old1",
        pid=-1,
        gpus=[1],
        port=cfg.heterogeneous_rollout.vllm_base_port + 1,
        host="127.0.0.1",
        tp=1,
        adopted=True,
    )

    result = executor.execute(decision)

    assert result.applied
    assert any(
        action.startswith("prewarm_unavailable:no_spare_gpu_capacity:")
        for action in result.actions
    )
    assert "reconfigure_rollout_processes:restart_all" in result.actions
    assert "reconfigure_rollout_processes:prewarm" not in result.actions
    assert events.index("pause") < next(
        idx for idx, event in enumerate(events) if event.startswith("start:")
    )


def test_global_resource_planner_can_force_training_pool_resize(monkeypatch):
    cfg = _config()
    cfg.n_total_gpus = 6
    cfg.train_gpus = 2
    cfg.rollout_gpus = 2
    cfg.train_tp_size = 1
    cfg.train_pp_size = 1
    cfg.train_dp_size = 2
    cfg.global_resource_planner.reconfiguration_cost_s = 0.0
    monkeypatch.setenv("GRP_FORCE_TRAIN_GPUS", "4")
    planner = GlobalResourcePlanner.from_config(cfg)

    decision = planner.plan_if_needed(
        step=0,
        config=cfg,
        batch=[
            {"input_len": 128, "output_len": 512},
            {"input_len": 128, "output_len": 512},
            {"input_len": 128, "output_len": 512},
            {"input_len": 128, "output_len": 512},
        ],
    )

    assert decision.should_reconfigure
    assert decision.reason == "forced_reconfigure"
    assert decision.candidate_plan.train_gpus == 4
    assert decision.candidate_plan.train_config.dp == 4


def test_runtime_executor_writes_rollout_manifest(tmp_path):
    cfg = _config()
    cfg.global_resource_planner.runtime_rollout_manifest_path = str(
        tmp_path / "rollout_manifest.json"
    )
    planner, decision = _decision(cfg)
    executor = RuntimeElasticExecutor(config=cfg, planner=planner)

    planner.apply_plan_to_config(decision.candidate_plan, cfg)
    executor._write_rollout_manifest(decision.candidate_plan, phase="planned")

    payload = json.loads((tmp_path / "rollout_manifest.json").read_text())
    assert payload["phase"] == "planned"
    assert payload["plan"]["rollout"]["tp_list"] == decision.candidate_plan.rollout_tp_list
    assert payload["instances"]


def test_runtime_executor_waits_for_megatron_batch_source_peers(monkeypatch):
    cfg = _config()
    cfg.train_backend = "megatron_core"
    cfg.train_gpus = 8
    cfg.train_tp_size = 4
    cfg.train_pp_size = 1
    cfg.train_cp_size = 1
    cfg.train_dp_size = 2
    planner, _ = _decision(cfg)
    executor = RuntimeElasticExecutor(config=cfg, planner=planner)

    monkeypatch.setenv("WORLD_SIZE", "8")

    assert executor._expected_peer_ready_ranks() == [4]


def test_runtime_executor_can_wait_for_all_peers(monkeypatch):
    cfg = _config()
    cfg.global_resource_planner.runtime_coordinate_batch_source_only = False
    planner, _ = _decision(cfg)
    executor = RuntimeElasticExecutor(config=cfg, planner=planner)

    monkeypatch.setenv("WORLD_SIZE", "4")

    assert executor._expected_peer_ready_ranks() == [1, 2, 3]


def test_runtime_executor_scrubs_training_env_for_rollout(monkeypatch):
    cfg = _config()
    planner, _ = _decision(cfg)
    executor = RuntimeElasticExecutor(config=cfg, planner=planner)
    meta = ManagedRolloutProcess(
        instance_id="rollout",
        command="true",
        pid=0,
        gpus=[0, 1],
        port=8000,
        host="127.0.0.1",
        tp=2,
    )

    monkeypatch.setenv("RANK", "3")
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_RANK", "3")
    monkeypatch.setenv("MASTER_ADDR", "gn022")
    monkeypatch.setenv("MASTER_PORT", "29500")
    monkeypatch.setenv("TORCHELASTIC_RUN_ID", "train")

    env = executor._rollout_launch_env(meta)

    for key in [
        "RANK",
        "WORLD_SIZE",
        "LOCAL_RANK",
        "MASTER_ADDR",
        "MASTER_PORT",
        "TORCHELASTIC_RUN_ID",
    ]:
        assert key not in env
    assert env["PLANNED_CUDA_VISIBLE_DEVICES"] == "0,1"
    assert env["RL_FRAMEWORK_ROLE"] == "runtime_rollout"


def test_dispatcher_reset_after_reconfigure_clears_old_rollout_state():
    class VersionProvider:
        def get_version(self):
            return 0

    class FakeRunner:
        def __init__(self):
            import queue
            import threading

            self.input_queue = queue.Queue()
            self.output_queue = queue.Queue()
            self.max_queue_size = 8
            self.paused = threading.Event()

        def pause(self):
            self.paused.set()

        def resume(self):
            self.paused.clear()

        def get_queue_sizes(self):
            return self.input_queue.qsize(), self.output_queue.qsize()

    staleness = StalenessManager(
        VersionProvider(),
        max_concurrent_rollouts=4,
        consumer_batch_size=2,
        max_staleness=2,
    )
    dispatcher = BatchTaskDispatcher(
        FakeRunner(),
        staleness,
        task_factory=lambda _: (lambda: None),
    )
    dispatcher.submit_task_input(TaskInput(task_id=1, data={}))
    staleness.on_rollout_submitted()
    staleness.on_rollout_accepted()
    with dispatcher._result_cv:
        dispatcher._pending_results[1] = object()

    dispatcher.reset_after_reconfigure()

    assert dispatcher.get_runtime_metrics()["pending_inputs"] == 0
    assert dispatcher.get_runtime_metrics()["pending_results"] == 0
    assert dispatcher.get_runtime_metrics()["active_tasks"] == 0
    stats = staleness.get_stats()
    assert stats.enqueued == 0
    assert stats.running == 0
    assert stats.accepted == 0


@pytest.mark.parametrize('mode, replica_gpus', [
    ('megatron_core', 1),
    ('megatron_core', 2),
    ('transport', 2),
])
def test_hybrid_worker_command_launches_mcore_in_own_process_group(mode, replica_gpus):
    cfg = _config()
    cfg.global_resource_planner.hybrid_worker_mode = mode
    cfg.global_resource_planner.hybrid_worker_python = '/gpu env/bin/python'
    executor = RuntimeElasticExecutor(config=cfg, planner=GlobalResourcePlanner.from_config(cfg))
    executor.gradient_server = SimpleNamespace(
        endpoint=SimpleNamespace(host='127.0.0.1', port=12345, authkey='auth'),
        close=lambda: None,
    )
    try:
        argv = shlex.split(executor._build_hybrid_worker_command(
            worker_id='hybrid0', target_core_id='dp0', snapshot_path='/snapshot',
            gpus=list(range(2, 2 + replica_gpus)), replica_id='hybrid-replica',
            replica_world_size=replica_gpus,
        ))
    finally:
        executor.close()

    assert argv[0] == 'CUDA_VISIBLE_DEVICES=' + ','.join(str(gpu) for gpu in range(2, 2 + replica_gpus))
    assert argv[1] == '/gpu env/bin/python'
    if mode == 'megatron_core':
        assert argv[2:6] == [
            '-m', 'torch.distributed.run', '--standalone', f'--nproc_per_node={replica_gpus}',
        ]
        script_index = 6
    else:
        script_index = 2
    assert argv[script_index].endswith('/scripts/elastic_hybrid_worker.py')
    assert argv[argv.index('--worker-mode') + 1] == mode
    assert argv[argv.index('--replica-world-size') + 1] == str(replica_gpus)
    assert not any(arg.startswith(('RANK=', 'WORLD_SIZE=', 'MASTER_ADDR=', 'MASTER_PORT=')) for arg in argv)



@pytest.mark.parametrize("transport_backend", [None, "tcp"])
@pytest.mark.parametrize("public_host, local_ranks, expected_host", [
    ("", "1", "train-b"),
    ("train-a", "1", "train-b"),
    ("train-alias", "2", "train-alias"),
])
def test_hybrid_worker_command_reads_published_lane_endpoint(tmp_path, monkeypatch, public_host, local_ranks, expected_host, transport_backend):
    from RL_Framework.infra.elastic.gradient_ipc import GradientEndpoint
    from RL_Framework.scripts import elastic_hybrid_worker as worker
    from RL_Framework.trainer import async_rl_trainer as trainer_module

    monkeypatch.setenv('SLURMD_NODENAME', 'train-b')
    monkeypatch.setenv('LOCAL_WORLD_SIZE', local_ranks)
    cfg = _config()
    task_root = tmp_path / 'worker task space'
    published_root = task_root
    cfg.global_resource_planner.elastic_hybrid_planning_enabled = True
    cfg.global_resource_planner.hybrid_worker_task_dir = str(task_root)
    cfg.global_resource_planner.gradient_server_public_host = public_host
    if transport_backend is not None:
        cfg.global_resource_planner.gradient_transport_backend = transport_backend
    lane = dict(data_parallel_rank=1, tensor_parallel_rank=0,
        pipeline_parallel_rank=0, context_parallel_rank=0)
    engine = SimpleNamespace(
        world_size=2,
        configure_elastic_training=lambda *args, **kwargs: None,
        get_elastic_core_replica_ids=lambda: ['dp1'],
        get_elastic_lane_state=lambda: lane,
        enqueue_hybrid_gradient_payload=lambda payload: None,
    )
    endpoint = GradientEndpoint('core-host', 12345, 'lane-auth')
    monkeypatch.setattr(trainer_module, 'ElasticGradientServer',
        lambda **kwargs: SimpleNamespace(endpoint=endpoint, start=lambda: endpoint, close=lambda: None))
    monkeypatch.setattr(trainer_module, 'NativeRDMAGradientServer',
        lambda **kwargs: SimpleNamespace(endpoint=endpoint, start=lambda: endpoint, close=lambda: None))
    executor = RuntimeElasticExecutor(config=cfg, planner=GlobalResourcePlanner.from_config(cfg))
    producer = object.__new__(trainer_module.AsyncRLTrainer)
    producer.config, producer.train_engine = cfg, engine
    producer.rank, producer.is_main_process = 3, True
    producer.runtime_elastic_executor = executor
    producer._elastic_membership_epochs = {}
    try:
        producer._init_nonblocking_elastic_core()
        receipt = published_root / 'core_endpoints' / 'rank_3.json'
        assert receipt.is_file()
        (receipt.parent / 'rank_0.json').write_text(json.dumps(
            dict(lane, data_parallel_rank=0, host='train-a', port=23456)))
        argv = shlex.split(executor._build_hybrid_worker_command(
            worker_id='hybrid0', target_core_id='dp1', snapshot_path='/snapshot', gpus=[2],
        ))
        script_index = next(i for i, arg in enumerate(argv) if arg.endswith('/elastic_hybrid_worker.py'))
        monkeypatch.setattr(sys, 'argv', argv[script_index:])
        args = worker.parse_args()
        resolved = worker._endpoint_for_lane(args, engine)
        assert resolved == json.loads(receipt.read_text())
        assert (resolved['host'], resolved['port'], resolved['authkey']) == (expected_host, 12345, 'lane-auth')
        assert Path(args.gradient_endpoint_dir) == receipt.parent
        receipt.unlink()
        with pytest.raises(RuntimeError, match='no core gradient endpoint matches'):
            worker._endpoint_for_lane(args, engine)
    finally:
        executor.close()


@pytest.mark.parametrize("explicit_coord_id", [None, "explicit-transaction"])
def test_peer_rank_state_keeps_the_selected_transaction_id(tmp_path, explicit_coord_id):
    cfg = _config()
    cfg.global_resource_planner.runtime_reconfiguration_coord_dir = str(tmp_path)
    planner, decision = _decision(cfg)
    executor = RuntimeElasticExecutor(config=cfg, planner=planner)
    executor._active_runtime_coord_id = "active-transaction"
    executor._lent_rollout = {"engines": [SimpleNamespace(instance_id="loan-a")]}
    path = executor._write_peer_rank_reconfiguration_state(
        decision.candidate_plan, phase="request", coord_id=explicit_coord_id)
    record = json.loads(path.read_text())
    assert record["coord_id"] == (explicit_coord_id or "active-transaction")
    assert record["unavailable_rollout_ids"] == ["loan-a"]


def test_membership_return_keeps_restored_route_pending_without_dispatcher_drain_or_publish(monkeypatch):
    from RL_Framework.infra.elastic import rollout_lending
    events = []
    handle = SimpleNamespace(instance_id="returned", is_ready=False)
    trainer = SimpleNamespace(rollout_engine=SimpleNamespace(
        scheduler=SimpleNamespace(_instances=[handle])), _rollout_unavailable_ids={"returned"},
        _bounded_rollout_production=True,
        _resume_rollout_pipeline=lambda: events.append("resume"))
    cfg = SimpleNamespace(runtime_reconfigure_training=True, runtime_training_pool_plan_only=False)
    executor = SimpleNamespace(config=SimpleNamespace(global_resource_planner=cfg),
        dispatcher=SimpleNamespace(is_paused=lambda: False,
            pause=lambda: events.append("pause"), wait_until_idle=lambda **kw: events.append("drain")),
        trainer=trainer, _hybrid_worker_launch_enabled=True, _lent_rollout={"engines": [handle]},
        _active_elastic_signal={}, _ensure_elastic_pool=lambda: None,
        _desired_hybrid_workers=lambda *args: 0,
        _reconfigure_training_pool=lambda *args: [], _finish_pending_activations=lambda: None,
        _release_unused_core_snapshots_at_boundary=lambda: None,
        _write_peer_rank_reconfiguration_state=lambda *args, **kw: events.append("applied"),
        _publish_current_rollout_weights=lambda: events.append("publish"))
    def restore(owner):
        owner._lent_rollout = None
        trainer._restored_rollouts_pending_publication = {"returned"}
        return [handle]
    monkeypatch.setattr(rollout_lending, "return_rollout", restore)
    result = SimpleNamespace(training_actions=[], actions=[], started_processes=[], applied=False)
    prepared = SimpleNamespace(candidate_plan=object(), result=result, current_train_gpus=2)
    assert RuntimeElasticExecutor._execute_membership_only(executor, prepared).applied
    assert events == ["applied"]
    assert not handle.is_ready
    assert trainer._restored_rollouts_pending_publication == {"returned"}


def test_expired_signal_keeps_current_intent_until_post_recheck():
    state = SimpleNamespace(config=SimpleNamespace(global_resource_planner=SimpleNamespace()),
        _active_elastic_signal={"desired_replicas": 1, "expires_step": 2},
        planner=SimpleNamespace(latest_runtime_metrics=SimpleNamespace(step=8)),
        _elastic_replica_size_gpus=lambda: 2, _elastic_replica_capacity=lambda: 2)
    assert RuntimeElasticExecutor._desired_hybrid_workers(state, 2) == 2


def test_membership_coordinates_core_commands_without_draining_rollout(tmp_path, monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "0")
    cfg = _config()
    cfg.global_resource_planner.runtime_reconfiguration_coord_dir = str(tmp_path)
    cfg.global_resource_planner.runtime_coordinate_reconfiguration_ranks = True
    cfg.global_resource_planner.runtime_drain_before_reconfigure = False
    planner, decision = _decision(cfg)
    decision.resource_should_reconfigure = False
    executor = RuntimeElasticExecutor(config=cfg, planner=planner)
    prepared = executor.prepare_transaction(decision)
    assert prepared.drain_required
    assert not prepared.drain_before_reconfigure and not prepared.should_pause_dispatcher
    executor.publish_peer_rank_drain_request(prepared)
    request = json.loads((tmp_path / "request.json").read_text())
    assert request["resource_reconfiguration"] is False

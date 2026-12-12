"""Unit and multi-rank integration tests for Tier-2 Core Pool reconstruction in Pipeline Slack Windows (§4.4, §7.4)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import threading
import time
from types import SimpleNamespace

import pytest

from RL_Framework.config import AsyncRLConfig, HeterogeneousInstanceConfig
from RL_Framework.infra.cost_model.global_resource_planner import (
    CoreRuntimeCapabilities,
    GlobalResourcePlan,
    GlobalResourcePlanner,
    PlannerDecision,
)
from RL_Framework.infra.cost_model.model import RolloutClusterConfig, TrainParallelConfig
from RL_Framework.infra.elastic.pipeline_slack import (
    PipelineSlackDetector,
    Tier2SlackRebuildController,
)
from RL_Framework.infra.elastic.runtime_boundary import RuntimeBoundaryProtocol
from RL_Framework.infra.elastic.runtime_executor import RuntimeElasticExecutor
from RL_Framework.infra.execution.async_runner import AsyncTaskRunner
from RL_Framework.infra.execution.batch_dispatcher import BatchTaskDispatcher
from RL_Framework.infra.sync.staleness import StalenessManager
from RL_Framework.trainer.async_rl_trainer import AsyncRLTrainer


class _RebuildableCoreEngineStub:
    """In-memory Core training engine stub supporting collective ``rebuild_core_parallelism``."""

    train_backend = "megatron_core"
    supports_pipeline_parallelism = False
    supports_cp_ep_rebuild = True

    def __init__(self, *, rank: int, world_size: int, tp: int = 1, dp: int | None = None):
        self.rank = rank
        self.world_size = world_size
        self.train_tp_size = tp
        self.train_pp_size = 1
        self.train_cp_size = 1
        self.train_ep_size = 1
        self.train_dp_size = (world_size // tp) if dp is None else dp
        self.micro_batch_size = 1
        self.current_version = 3
        self.optimizer_revision = 3
        self.rebuild_calls: list[dict] = []

    def get_version(self) -> int:
        return self.current_version

    def set_version(self, version: int) -> None:
        self.current_version = int(version)

    def get_data_parallel_world_size(self) -> int:
        return self.train_dp_size

    def get_data_parallel_rank(self) -> int:
        return self.rank // max(1, self.train_tp_size)

    def is_batch_source(self) -> bool:
        return (self.rank % max(1, self.train_tp_size)) == 0

    def get_parallel_state(self) -> dict:
        return {
            "backend": self.train_backend,
            "train_tp": self.train_tp_size,
            "train_pp": self.train_pp_size,
            "train_cp": self.train_cp_size,
            "train_ep": self.train_ep_size,
            "train_dp": self.train_dp_size,
        }

    def get_elastic_lane_state(self) -> dict:
        return {
            "global_rank": self.rank,
            "data_parallel_rank": self.get_data_parallel_rank(),
            "tensor_parallel_rank": self.rank % max(1, self.train_tp_size),
            "pipeline_parallel_rank": 0,
            "context_parallel_rank": 0,
        }

    def rebuild_core_parallelism(
        self,
        *,
        train_tp_size: int,
        train_pp_size: int = 1,
        train_cp_size: int = 1,
        train_ep_size: int = 1,
        micro_batch_size: int | None = None,
        rebuild_checkpoint_dir: str | None = None,
    ) -> dict:
        self.train_tp_size = int(train_tp_size)
        self.train_pp_size = int(train_pp_size)
        self.train_cp_size = int(train_cp_size)
        self.train_ep_size = int(train_ep_size)
        self.train_dp_size = self.world_size // (
            self.train_tp_size * self.train_pp_size * self.train_cp_size
        )
        if micro_batch_size is not None:
            self.micro_batch_size = int(micro_batch_size)
        rec = {
            "rank": self.rank,
            "tp": self.train_tp_size,
            "pp": self.train_pp_size,
            "cp": self.train_cp_size,
            "ep": self.train_ep_size,
            "dp": self.train_dp_size,
            "b_micro": self.micro_batch_size,
            "rebuild_checkpoint_dir": rebuild_checkpoint_dir,
        }
        self.rebuild_calls.append(rec)
        return {
            "rebuilt": True,
            "optimizer_revision": self.optimizer_revision,
            "version": self.current_version,
            "parallel_state": self.get_parallel_state(),
        }


def test_pipeline_slack_detector_bounded_group_reservations():
    detector = PipelineSlackDetector(
        min_slack_window_s=2.0,
        slack_absorption_ratio=0.5,
        estimated_rebuild_cost_s=8.0,
    )
    current_plan = SimpleNamespace(t_rollout=32.0)

    # Case 1: All 4 required GRPO groups (16 trajectories) are already ready -> NO slack window.
    ready_dispatcher = SimpleNamespace(
        staleness_manager=SimpleNamespace(
            group_reservations_enabled=True,
            consumer_batch_size=16,
            max_staleness=1,
        ),
        get_runtime_metrics=lambda: {
            "optimizer_revision": 5,
            "staleness_running": 0,
            "pending_inputs": 0,
            "runner_input_queue": 0,
            "group_reservations": [
                {"group_id": f"g{i}", "ready": True, "members_ready": 4, "members_total": 4, "sample_revision": 5}
                for i in range(4)
            ],
        },
    )
    obs_ready = detector.observe(
        step=5,
        boundary_point="post",
        dispatcher=ready_dispatcher,
        required_samples=16,
        n_samples_per_group=4,
        current_plan=current_plan,
    )
    assert not obs_ready.awaiting_rollout_batch
    assert not obs_ready.in_slack_window
    assert obs_ready.deficit_samples == 0
    assert obs_ready.trigger_reason == "batch_already_ready_no_slack"

    # Case 2: Only 1 of 4 groups is ready; 3 groups still running long-tail tool calls -> Slack Window!
    stalled_dispatcher = SimpleNamespace(
        staleness_manager=SimpleNamespace(
            group_reservations_enabled=True,
            consumer_batch_size=16,
            max_staleness=1,
        ),
        get_runtime_metrics=lambda: {
            "optimizer_revision": 5,
            "staleness_running": 10,
            "pending_inputs": 0,
            "runner_input_queue": 0,
            "group_reservations": [
                {"group_id": "g0", "ready": True, "members_ready": 4, "members_total": 4, "sample_revision": 5},
                {"group_id": "g1", "ready": False, "members_ready": 2, "members_total": 4, "sample_revision": 5},
                {"group_id": "g2", "ready": False, "members_ready": 0, "members_total": 4, "sample_revision": 5},
                {"group_id": "g3", "ready": False, "members_ready": 0, "members_total": 4, "sample_revision": 5},
            ],
        },
    )
    obs_slack = detector.observe(
        step=6,
        boundary_point="pre",
        dispatcher=stalled_dispatcher,
        required_samples=16,
        n_samples_per_group=4,
        current_plan=current_plan,
    )
    assert obs_slack.awaiting_rollout_batch
    assert obs_slack.deficit_samples == 12
    assert obs_slack.in_slack_window
    assert obs_slack.estimated_slack_s >= 20.0
    assert obs_slack.trigger_reason == "proactive_ce_slack_window"


def test_pipeline_slack_detector_live_stall_probe_distinguishes_fast_arrival_vs_stall():
    detector = PipelineSlackDetector(
        min_slack_window_s=5.0,
        slack_absorption_ratio=0.5,
        estimated_rebuild_cost_s=10.0,
        live_stall_threshold_s=0.08,
    )
    ready_items: list[dict] = []
    dispatcher = SimpleNamespace(
        staleness_manager=SimpleNamespace(
            group_reservations_enabled=False,
            consumer_batch_size=4,
        ),
        get_runtime_metrics=lambda: {
            "staleness_running": 2,
            "pending_results": len(ready_items),
            "pending_inputs": 0,
            "runner_input_queue": 0,
        },
        peek_ready_data=lambda: list(ready_items),
    )

    # Subcase A: Batch arrives after 20 ms (< 80 ms threshold) -> no slack stall triggered!
    def _deliver_quickly():
        time.sleep(0.02)
        for idx in range(4):
            ready_items.append({"grpo_group_id": "g0", "grpo_rollout_index": idx})

    t = threading.Thread(target=_deliver_quickly, daemon=True)
    t.start()
    obs_fast = detector.probe_live_stall(
        probe_timeout_s=0.20,
        poll_interval_s=0.01,
        step=2,
        boundary_point="pre",
        dispatcher=dispatcher,
        required_samples=4,
        n_samples_per_group=4,
        current_plan=SimpleNamespace(t_rollout=1.0),  # Proactive CE slack (1.0s) < 5.0s
    )
    t.join(timeout=1.0)
    assert not obs_fast.in_slack_window
    assert obs_fast.trigger_reason == "batch_arrived_during_probe_no_slack"

    # Subcase B: Rollout remains stalled past 80 ms -> empirical live stall slack window confirmed!
    ready_items.clear()
    obs_stalled = detector.probe_live_stall(
        probe_timeout_s=0.14,
        poll_interval_s=0.01,
        step=3,
        boundary_point="pre",
        dispatcher=dispatcher,
        required_samples=4,
        n_samples_per_group=4,
        current_plan=SimpleNamespace(t_rollout=1.0),
    )
    assert obs_stalled.in_slack_window
    assert obs_stalled.live_stall_elapsed_s >= 0.08
    assert obs_stalled.trigger_reason == "empirical_live_stall_slack_window"


def test_planner_two_tier_persistence_absorbs_transient_spike_then_triggers_tier2_rebuild():
    cfg = AsyncRLConfig(
        model_path="/tmp/fake-model",
        train_gpus=4,
        rollout_gpus=4,
        n_total_gpus=8,
        train_tp_size=1,
        train_pp_size=1,
        train_dp_size=4,
        micro_batch_size=1,
        batch_size=4,
        n_samples=1,
        max_seq_length=32768,
    )
    cfg.model_arch.num_params = 14e9
    cfg.model_arch.d_model = 5120
    cfg.model_arch.n_layers = 40
    cfg.model_arch.n_heads = 40
    cfg.model_arch.n_kv_heads = 8
    cfg.hardware.mem_capacity = 80e9
    cfg.heterogeneous_rollout.enabled = True
    cfg.heterogeneous_rollout.instances = [
        HeterogeneousInstanceConfig(instance_id="r0", tp=1, gpus=[0], host="node1", port=8000),
        HeterogeneousInstanceConfig(instance_id="r1", tp=1, gpus=[1], host="node1", port=8001),
        HeterogeneousInstanceConfig(instance_id="r2", tp=1, gpus=[2], host="node1", port=8002),
        HeterogeneousInstanceConfig(instance_id="r3", tp=1, gpus=[3], host="node1", port=8003),
    ]
    p_cfg = cfg.global_resource_planner
    p_cfg.enabled = True
    p_cfg.elastic_hybrid_planning_enabled = True
    p_cfg.tier2_core_rebuild_enabled = True
    p_cfg.tier2_persistence_steps = 2
    p_cfg.plan_interval = 1
    p_cfg.warmup_steps = 0
    p_cfg.replan_cooldown_steps = 0
    p_cfg.min_history_size = 4
    p_cfg.min_gain_ratio = 0.05
    p_cfg.reconfiguration_cost_s = 0.0
    p_cfg.allowed_train_tp = [1, 2, 4]
    p_cfg.allowed_train_pp = [1]
    p_cfg.allowed_rollout_tp = [1, 2, 4]
    p_cfg.micro_batch_sizes = [1]

    planner = GlobalResourcePlanner.from_config(cfg)
    engine = _RebuildableCoreEngineStub(rank=0, world_size=4, tp=1, dp=4)
    planner.runtime_capabilities = CoreRuntimeCapabilities.from_engine(engine, planner_cfg=p_cfg)
    assert planner.runtime_capabilities.supports_tier2_core_rebuild

    long_batch = [{"input_len": 2048, "output_len": 20480, "sequence_length": 22528} for _ in range(4)]

    # First drift observation (step 1): streak == 1 < 2 -> absorbed by Tier 1, no Tier-2 Core rebuild yet!
    d1 = planner.plan_if_needed(step=1, config=cfg, batch=long_batch)
    assert d1.resource_should_reconfigure is False
    assert d1.candidate_plan.metadata["tier2_persistence"]["streak"] == 1

    # Second consecutive drift observation (step 2): streak == 2 >= 2 -> persistent shift triggers Tier-2!
    d2 = planner.plan_if_needed(step=2, config=cfg, batch=long_batch)
    assert d2.resource_should_reconfigure is True
    assert d2.should_reconfigure is True
    assert d2.reason == "tier2_persistent_shift_reconfigure"
    assert (
        d2.candidate_plan.train_config.tp != 1
        or d2.candidate_plan.rollout_tp_list != [1, 1, 1, 1]
    )


def test_trainer_defers_tier2_core_rebuild_until_natural_pipeline_slack_window(tmp_path, monkeypatch):
    """Multi-rank boundary test: Tier-2 Core rebuild defers while batches are ready, then runs in slack window."""
    monkeypatch.setenv("WORLD_SIZE", "2")
    coord_dir = tmp_path / "coord"

    def _make_rank_trainer(rank: int) -> AsyncRLTrainer:
        cfg = AsyncRLConfig(
            model_path="/tmp/fake-model",
            log_dir=str(tmp_path / f"logs_r{rank}"),
            train_gpus=2,
            rollout_gpus=2,
            n_total_gpus=4,
            train_tp_size=1,
            train_pp_size=1,
            train_dp_size=2,
            micro_batch_size=1,
            batch_size=4,
            n_samples=2,
            total_steps=5,
            max_concurrent_rollouts=8,
            max_head_offpolicyness=1,
        )
        cfg.heterogeneous_rollout.enabled = True
        cfg.heterogeneous_rollout.instances = [
            HeterogeneousInstanceConfig(instance_id="r0", tp=2, gpus=[0, 1], host="node1", port=8000),
        ]
        p_cfg = cfg.global_resource_planner
        p_cfg.enabled = True
        p_cfg.runtime_coordinate_reconfiguration_ranks = True
        p_cfg.runtime_reconfiguration_coord_dir = str(coord_dir)
        p_cfg.tier2_core_rebuild_enabled = True
        p_cfg.tier2_defer_to_slack_window = True
        p_cfg.tier2_min_slack_window_s = 3.0
        p_cfg.tier2_slack_absorption_ratio = 0.5
        p_cfg.tier2_estimated_rebuild_cost_s = 4.0
        p_cfg.tier2_live_stall_probe_s = 0.05
        p_cfg.tier2_live_stall_threshold_s = 0.03
        p_cfg.tier2_max_defer_steps = 10

        trainer = AsyncRLTrainer(cfg)
        trainer.rank = rank
        trainer.world_size = 2
        trainer.is_main_process = rank == 0
        trainer.train_engine = _RebuildableCoreEngineStub(rank=rank, world_size=2, tp=1, dp=2)
        trainer._rollout_source_ranks = (0,)
        trainer._rollout_source_world_size = 1
        trainer._rollout_source_rank = 0 if rank == 0 else None
        trainer._runtime_boundary_protocol = RuntimeBoundaryProtocol(
            coord_dir, rank=rank, world_size=2, timeout=10.0
        )
        return trainer

    leader = _make_rank_trainer(0)
    follower = _make_rank_trainer(1)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f0 = pool.submit(leader._runtime_boundary_protocol.join)
        f1 = pool.submit(follower._runtime_boundary_protocol.join)
        f0.result(timeout=5)
        f1.result(timeout=5)

    # Attach real BatchTaskDispatcher + StalenessManager on leader (rollout source).
    leader.staleness_manager = StalenessManager(
        version_provider=leader.train_engine,
        max_concurrent_rollouts=8,
        consumer_batch_size=4,
        max_staleness=1,
    )
    leader.staleness_manager.configure_groups(2)
    leader.async_runner = AsyncTaskRunner(max_queue_size=16)
    leader.async_runner.initialize()
    leader.dispatcher = BatchTaskDispatcher(
        async_runner=leader.async_runner,
        staleness_manager=leader.staleness_manager,
        task_factory=lambda item: (lambda: item),
    )
    leader.dispatcher.initialize()

    planner = GlobalResourcePlanner.from_config(leader.config)
    planner.runtime_capabilities = CoreRuntimeCapabilities.from_engine(
        leader.train_engine,
        planner_cfg=leader.config.global_resource_planner,
    )
    leader.global_resource_planner = planner
    leader.runtime_elastic_executor = RuntimeElasticExecutor(
        config=leader.config,
        planner=planner,
        train_engine=leader.train_engine,
        rollout_engine=SimpleNamespace(),
        dispatcher=leader.dispatcher,
    )
    leader.runtime_elastic_executor.trainer = leader
    leader.runtime_elastic_executor.runtime_run_id = leader._runtime_boundary_protocol.run_id

    try:
        current_plan = GlobalResourcePlan(
            train_config=TrainParallelConfig(tp=1, ep=1, pp=1, dp=2, b_micro=1),
            rollout_config=RolloutClusterConfig(tp_list=[2]),
            t_train=18.0,
            t_rollout=24.0,
            t_global=24.0,
            n_total_gpus=4,
            max_concurrent_rollouts=8,
        )
        candidate_plan = GlobalResourcePlan(
            train_config=TrainParallelConfig(tp=2, ep=1, pp=1, dp=1, b_micro=1),
            rollout_config=RolloutClusterConfig(tp_list=[2]),
            t_train=10.0,
            t_rollout=24.0,
            t_global=24.0,
            n_total_gpus=4,
            max_concurrent_rollouts=8,
            expected_gain_s=6.0,
            expected_gain_ratio=0.25,
            reconfiguration_cost_s=4.0,
        )
        planner._active_plan = current_plan

        # Pre-populate 2 complete ready GRPO groups (4 samples == batch_size) -> NO slack window!
        leader.staleness_manager.reserve_group("g0", [101, 102])
        leader.staleness_manager.on_member_completed("g0", 101, 3)
        leader.staleness_manager.on_member_completed("g0", 102, 3)
        leader.staleness_manager.reserve_group("g1", [103, 104])
        leader.staleness_manager.on_member_completed("g1", 103, 3)
        leader.staleness_manager.on_member_completed("g1", 104, 3)

        tier2_decision = PlannerDecision(
            step=1,
            should_reconfigure=True,
            reason="tier2_persistent_shift_reconfigure",
            current_plan=current_plan,
            candidate_plan=candidate_plan,
            resource_should_reconfigure=True,
        )

        # --- Step 1 POST boundary: full batch is already ready -> MUST DEFER! ---
        step1_stats: dict = {"rollout_time": 24.0, "train_time": 18.0}
        monkeypatch.setattr(
            leader,
            "_run_global_resource_planner",
            lambda s, b, st: leader._apply_global_resource_planner_decision(s, tier2_decision, st),
        )
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_lead = pool.submit(leader._run_global_resource_planner_at_boundary, 1, [], step1_stats)
            f_foll = pool.submit(follower._runtime_reconfiguration_boundary, 1, "post")
            f_lead.result(timeout=5)
            f_foll.result(timeout=5)

        assert step1_stats["global_resource_planner_runtime"]["deferred"] is True
        assert leader.runtime_elastic_executor.tier2_slack_controller.has_pending
        assert leader.train_engine.rebuild_calls == []
        assert follower.train_engine.rebuild_calls == []
        assert leader.config.train_tp_size == 1

        # --- Step 2 PRE boundary: full batch is STILL ready -> STILL DEFERRED, zero stall! ---
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_lead = pool.submit(leader._run_tier2_slack_rebuild_at_pre_boundary, 2)
            f_foll = pool.submit(follower._runtime_reconfiguration_boundary, 2, "pre")
            f_lead.result(timeout=5)
            f_foll.result(timeout=5)

        assert leader.runtime_elastic_executor.tier2_slack_controller.has_pending
        assert leader.train_engine.rebuild_calls == []
        assert follower.train_engine.rebuild_calls == []

        # --- Simulate Step 2 consuming the ready batch, then Step 3 arriving while rollout is lagging ---
        selected = leader.staleness_manager.select_groups(2, 3)
        assert selected == ["g0", "g1"]
        leader.staleness_manager.retire_batch({"g0", "g1"}, 4)
        leader.train_engine.optimizer_revision = 4
        follower.train_engine.optimizer_revision = 4
        leader.staleness_manager.on_publication(4)
        # Only 1 incomplete group in flight for Step 3 -> 0 ready samples out of 4 needed (Slack Window = 24s!)
        leader.staleness_manager.reserve_group("g2", [201, 202])
        leader.staleness_manager.on_member_submitted("g2", 201)
        leader.staleness_manager.on_member_submitted("g2", 202)

        pause_calls = []
        orig_pause = leader.dispatcher.pause
        monkeypatch.setattr(leader.dispatcher, "pause", lambda: pause_calls.append(1) or orig_pause())
        monkeypatch.setenv("RANK", "0")

        # --- Step 3 PRE boundary: Natural Pipeline Slack Window detected -> PROMOTES & REBUILDS BOTH RANKS! ---
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_lead = pool.submit(leader._run_tier2_slack_rebuild_at_pre_boundary, 3)
            f_foll = pool.submit(follower._runtime_reconfiguration_boundary, 3, "pre")
            pre3_stats = f_lead.result(timeout=10)
            f_foll.result(timeout=10)

        assert not leader.runtime_elastic_executor.tier2_slack_controller.has_pending
        assert len(leader.train_engine.rebuild_calls) == 1
        assert len(follower.train_engine.rebuild_calls) == 1
        assert leader.train_engine.train_tp_size == 2 and leader.train_engine.train_dp_size == 1
        assert follower.train_engine.train_tp_size == 2 and follower.train_engine.train_dp_size == 1
        assert leader.config.train_tp_size == 2 and leader.config.train_dp_size == 1
        assert follower.config.train_tp_size == 2 and follower.config.train_dp_size == 1
        # Pure Core parallelism rebuild MUST NOT pause ongoing rollout generation in the slack window!
        assert pause_calls == []
        runtime_out = pre3_stats["global_resource_planner_runtime"]
        assert runtime_out["applied"] is True
        assert "tier2_core_pool_rebuild" in runtime_out["actions"]
        assert runtime_out["slack_accounting"]["estimated_slack_s"] >= 20.0
        assert runtime_out["slack_accounting"]["exposed_overhead_s"] == 0.0
    finally:
        leader.dispatcher.destroy()
        leader.runtime_elastic_executor.close()


def test_tier2_slack_controller_max_defer_steps_prevents_starvation():
    controller = Tier2SlackRebuildController()
    detector = PipelineSlackDetector(min_slack_window_s=5.0)
    ready_dispatcher = SimpleNamespace(
        staleness_manager=SimpleNamespace(
            group_reservations_enabled=False,
            consumer_batch_size=4,
        ),
        get_runtime_metrics=lambda: {"pending_results": 4, "staleness_running": 0},
        peek_ready_data=lambda: [{"grpo_group_id": "g0", "grpo_rollout_index": i} for i in range(4)],
    )
    cfg = AsyncRLConfig(model_path="/tmp/fake", train_gpus=2, rollout_gpus=2, train_tp_size=1, train_dp_size=2)
    cand = GlobalResourcePlan(
        train_config=TrainParallelConfig(tp=2, ep=1, pp=1, dp=1, b_micro=1),
        rollout_config=RolloutClusterConfig(tp_list=[2]),
        t_train=5.0,
        t_rollout=5.0,
        t_global=5.0,
        n_total_gpus=4,
        max_concurrent_rollouts=4,
    )
    decision = PlannerDecision(
        step=10,
        should_reconfigure=True,
        reason="reconfigure",
        current_plan=cand,
        candidate_plan=cand,
        resource_should_reconfigure=True,
    )
    obs10 = detector.observe(step=10, boundary_point="post", dispatcher=ready_dispatcher, required_samples=4, n_samples_per_group=4)
    should_defer, _ = controller.evaluate_post_boundary(
        step=10,
        decision=decision,
        current_config=cfg,
        observation=obs10,
        defer_enabled=True,
        max_defer_steps=2,
    )
    assert should_defer and controller.has_pending

    # Step 11 PRE (waited 1 step < max_defer_steps=2): still deferred
    d11, _, _ = controller.poll_pre_boundary_promotion(
        step=11,
        detector=detector,
        probe_timeout_s=0.0,
        max_defer_steps=2,
        dispatcher=ready_dispatcher,
        required_samples=4,
        n_samples_per_group=4,
    )
    assert d11 is None and controller.has_pending

    # Step 12 PRE (waited 2 steps >= max_defer_steps=2): promoted deterministically!
    d12, _, _ = controller.poll_pre_boundary_promotion(
        step=12,
        detector=detector,
        probe_timeout_s=0.0,
        max_defer_steps=2,
        dispatcher=ready_dispatcher,
        required_samples=4,
        n_samples_per_group=4,
    )
    assert d12 is not None
    assert not controller.has_pending
    assert "max_defer_steps_reached" in d12.reason

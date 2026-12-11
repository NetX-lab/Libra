"""Tests for Non-Blocking Joining per-step overlapped async snapshots & load-balanced P2P RDMA state recovery."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from RL_Framework.config import AsyncRLConfig
from RL_Framework.infra.cost_model.global_resource_planner import GlobalResourcePlanner
from RL_Framework.infra.elastic.decoupled_ring_transport import LibIbverbsRuntime
from RL_Framework.infra.elastic.runtime_executor import RuntimeElasticExecutor
from RL_Framework.infra.elastic.state_transfer import (
    AsyncSnapshotManager,
    DonorLoadBalancer,
    LiveStateServer,
    assign_load_balanced_donor_lanes,
    get_last_receive_stats,
    query_donor_load,
    receive_live_state,
    receive_live_state_load_balanced,
)


def _sample_state(revision: int) -> dict:
    torch.manual_seed(100 + revision)
    return {
        "format_version": 1,
        "snapshot_id": f"snap-{revision}",
        "optimizer_revision": revision,
        "version": revision,
        "model": [
            {
                "proj.weight": torch.randn(64, 128, dtype=torch.bfloat16),
                "proj.bias": torch.randn(64, dtype=torch.float32),
            }
        ],
        "optimizer": {
            "state": {
                0: {
                    "exp_avg": torch.randn(64, 128, dtype=torch.float32),
                    "exp_avg_sq": torch.rand(64, 128, dtype=torch.float32),
                }
            }
        },
    }


def test_async_snapshot_overlaps_and_serves_inflight_future_with_bounded_retention():
    server = LiveStateServer(host="127.0.0.1", advertised_host="127.0.0.1", transport="tcp")
    mgr = AsyncSnapshotManager(server, max_retained=2, pin_memory=False)
    try:
        # Step 1: capture revision 1 asynchronously and fetch immediately
        state_v1 = _sample_state(1)
        uri_v1 = mgr.capture_step_async(1, lambda: state_v1)
        assert uri_v1.startswith("ehp://127.0.0.1:")
        recovered_v1 = receive_live_state(uri_v1, transport="tcp")
        assert recovered_v1["optimizer_revision"] == 1
        assert torch.equal(
            recovered_v1["model"][0]["proj.weight"],
            state_v1["model"][0]["proj.weight"].cpu(),
        )
        assert torch.equal(
            recovered_v1["optimizer"]["state"][0]["exp_avg"],
            state_v1["optimizer"]["state"][0]["exp_avg"].cpu(),
        )
        stats = get_last_receive_stats()
        assert stats["transport_mode"] == "tcp_host_memory"
        assert stats["tensor_bytes"] > 0

        # Pin revision 1 (simulating an active joining Hybrid worker) and advance 3 more steps.
        mgr.pin_revision(1)
        uri_v2 = mgr.capture_step_async(2, lambda: _sample_state(2))
        mgr.wait_pending(2)
        uri_v3 = mgr.capture_step_async(3, lambda: _sample_state(3))
        mgr.wait_pending(3)
        uri_v4 = mgr.capture_step_async(4, lambda: _sample_state(4))
        mgr.wait_pending(4)

        # Revision 1 is pinned so it MUST survive; revision 2 is oldest unpinned (> max_retained=2) so evicted!
        assert server.has_snapshot(uri_v1)
        assert not server.has_snapshot(uri_v2)
        assert server.has_snapshot(uri_v3)
        assert server.has_snapshot(uri_v4)

        # Unpinning revision 1 keeps max_retained=2 most recent unpinned revisions (v3, v4) and evicts v1.
        mgr.unpin_revision(1)
        assert not server.has_snapshot(uri_v1)
        assert server.has_snapshot(uri_v3)
        assert server.has_snapshot(uri_v4)
    finally:
        mgr.close()
        server.close()


def test_load_balanced_donor_assignment_and_p2p_failover():
    donors = [
        LiveStateServer(host="127.0.0.1", advertised_host="127.0.0.1", transport="tcp")
        for _ in range(3)
    ]
    try:
        state = _sample_state(7)
        uris = [srv.publish(state) for srv in donors]

        # 1. All 3 Core DP replicas hold complete snapshots -> each serves itself (3x aggregate donor BW)
        raw_lanes = {
            "dp0": {"0": uris[0]},
            "dp1": {"0": uris[1]},
            "dp2": {"0": uris[2]},
        }
        balanced_all, pool_all = assign_load_balanced_donor_lanes(
            raw_lanes,
            complete_core_ids=["dp0", "dp1", "dp2"],
            all_core_ids=["dp0", "dp1", "dp2"],
            replica_width=1,
        )
        assert balanced_all["dp0"]["0"] == uris[0]
        assert balanced_all["dp1"]["0"] == uris[1]
        assert balanced_all["dp2"]["0"] == uris[2]
        assert pool_all["0"] == uris

        # 2. Suppose dp2 lacks local optimizer state -> round-robins across complete donors [dp0, dp1]
        balanced_partial, pool_partial = assign_load_balanced_donor_lanes(
            raw_lanes,
            complete_core_ids=["dp0", "dp1"],
            all_core_ids=["dp0", "dp1", "dp2", "dp3"],
            replica_width=1,
        )
        assert balanced_partial["dp0"]["0"] == uris[0]
        assert balanced_partial["dp1"]["0"] == uris[1]
        assert balanced_partial["dp2"]["0"] == uris[0]
        assert balanced_partial["dp3"]["0"] == uris[1]
        assert pool_partial["0"] == [uris[0], uris[1]]

        # 3. Live donor load query & DonorLoadBalancer even spread across 4 Hybrid joins
        load_info = query_donor_load(uris[0])
        assert load_info["num_snapshots"] == 1
        balancer = DonorLoadBalancer()
        picks = [balancer.select_donor(uris, probe_live_load=True) for _ in range(6)]
        assert picks.count(uris[0]) == 2
        assert picks.count(uris[1]) == 2
        assert picks.count(uris[2]) == 2

        # 4. Concurrent P2P fetch across 4 joining Hybrid workers + automatic failover when donor 0 dies
        donors[0].close()
        results: list[tuple[int, str]] = []
        lock = threading.Lock()

        def _worker_fetch(idx: int) -> None:
            payload, chosen_uri = receive_live_state_load_balanced(
                uris,
                preferred_uri=uris[0],  # dead donor -> must fail over cleanly to uris[1] or uris[2]!
                worker_id=f"hybrid_{idx}",
                probe_live_load=True,
                transport="tcp",
            )
            with lock:
                results.append((int(payload["optimizer_revision"]), chosen_uri))

        threads = [threading.Thread(target=_worker_fetch, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        assert len(results) == 4
        assert all(rev == 7 for rev, _ in results)
        assert all(chosen in {uris[1], uris[2]} for _, chosen in results)
    finally:
        for srv in donors:
            srv.close()


def test_runtime_executor_uses_per_step_async_receipts_without_collective_stall(tmp_path, monkeypatch):
    import RL_Framework.infra.elastic.core_reconfiguration as core_reconfig

    coord_dir = tmp_path / "coord"
    receipt_dir = coord_dir / "per_step_snapshots"
    receipt_dir.mkdir(parents=True)

    cfg = AsyncRLConfig(
        model_path="/tmp/fake-model",
        train_gpus=4,
        rollout_gpus=4,
        train_tp_size=2,
        train_pp_size=1,
        train_dp_size=2,
        use_distributed_optimizer=False,
    )
    cfg.global_resource_planner.enabled = True
    cfg.global_resource_planner.runtime_reconfiguration_coord_dir = str(coord_dir)

    # Simulate 4 Core ranks (DP=2, TP=2) having written per-step async snapshot receipts at revision 5
    for rank, (dp_r, tp_r) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        rec = {
            "rank": rank,
            "optimizer_revision": 5,
            "snapshot_uri": f"ehp://node-{dp_r}:1900{rank}/tok-{rank}",
            "has_complete_state": True,
            "lane": {
                "global_rank": rank,
                "data_parallel_rank": dp_r,
                "tensor_parallel_rank": tp_r,
                "pipeline_parallel_rank": 0,
                "context_parallel_rank": 0,
            },
        }
        (receipt_dir / f"rev_5_rank_{rank}.json").write_text(json.dumps(rec), encoding="utf-8")

    # Fail immediately if synchronous collective capture is ever invoked!
    def _forbid_collective(*args, **kwargs):
        raise AssertionError("dispatch_core_command('capture') should not be called when per-step async receipts exist")

    monkeypatch.setattr(core_reconfig, "dispatch_core_command", _forbid_collective)

    executor = RuntimeElasticExecutor(config=cfg, planner=GlobalResourcePlanner.from_config(cfg))
    executor.train_engine = SimpleNamespace(world_size=4, optimizer_revision=5)
    try:
        manifest_path = executor._capture_core_snapshot()
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        assert manifest["format"] == "libra-ehp-lanes-v1"
        assert manifest["optimizer_revision"] == 5
        assert manifest["capture_mode"] == "per_step_async"
        # Verify dp0 and dp1 each serve their own P2P endpoints (load-balanced across Core DP replicas!)
        assert manifest["lanes"]["dp0"] == {
            "0": "ehp://node-0:19000/tok-0",
            "1": "ehp://node-0:19001/tok-1",
        }
        assert manifest["lanes"]["dp1"] == {
            "0": "ehp://node-1:19002/tok-2",
            "1": "ehp://node-1:19003/tok-3",
        }
        assert manifest["donor_pool"]["0"] == [
            "ehp://node-0:19000/tok-0",
            "ehp://node-1:19002/tok-2",
        ]
    finally:
        executor.close()


@pytest.mark.skipif(
    not LibIbverbsRuntime.is_hardware_available() or LibIbverbsRuntime.load() is None,
    reason="Requires active InfiniBand/RoCE RDMA NIC and libibverbs",
)
def test_p2p_ibverbs_rdma_live_state_transfer_on_hardware():
    server = LiveStateServer(host="0.0.0.0", advertised_host="127.0.0.1", transport="rdma")
    try:
        state = _sample_state(11)
        uri = server.publish(state)
        recovered = receive_live_state(uri, transport="rdma")
        stats = get_last_receive_stats()
        assert stats["transport_mode"] == "ibverbs_rc_qp"
        assert server.stats()["last_transport_mode"] == "ibverbs_rc_qp"
        assert torch.equal(
            recovered["model"][0]["proj.weight"],
            state["model"][0]["proj.weight"].cpu(),
        )
    finally:
        server.close()

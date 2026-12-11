"""Tests for Libra's decoupled 2-SM Ring AllReduce, CPU consensus control plane,
and bidirectional in-memory RDMA gradient transport (§6, Appendix C & D).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
import time

import pytest

torch = pytest.importorskip("torch")

from RL_Framework.infra.elastic import (
    DecoupledRingAllReduceTransport,
    GradientCommunicationDomains,
    GradientPayload,
    GradientUpdate,
    HostPinnedRingDescriptor,
    InterReplicaGradientDomain,
    NativeRDMAConfig,
    NativeRDMAGradientClient,
    NativeRDMAGradientServer,
    ReplicaControlAgent,
    RingConsensusService,
    TwoSMRingKernelExecutor,
)
from RL_Framework.infra.elastic.ring_kernel_ops import (
    LIBRA_RING_NUM_SMS,
    RING_STATUS_ABORTED,
    RING_STATUS_TIMEOUT,
)


def test_native_2sm_ring_kernel_compilation_timeout_and_abort():
    csrc_dir = Path(__file__).resolve().parents[1] / "infra" / "elastic" / "csrc"
    cu_src = (csrc_dir / "decoupled_ring_kernel.cu").read_text(encoding="utf-8")
    assert LIBRA_RING_NUM_SMS == 2
    assert "<<<LIBRA_RING_NUM_SMS, LIBRA_RING_THREADS_PER_SM, 0, stream>>>" in cu_src

    executor = TwoSMRingKernelExecutor()
    assert executor.backend_name in {"cpp_2sm_native", "cuda_2sm_native"}
    # Pre-warm host compiler cache before measuring software timeout latency.
    from RL_Framework.infra.elastic.ring_kernel_ops import RingKernelCompiler
    RingKernelCompiler.load_host_lib()

    # 1. Verify software timeout prevents indefinite kernel hang when a peer stalls.
    desc = HostPinnedRingDescriptor(pin_memory=False)
    desc.update_topology(
        ring_size=2,
        ring_index=0,
        prev_rank=1,
        next_rank=1,
        membership_epoch=1,
    )
    data = torch.ones(16, dtype=torch.float32)
    tx = torch.zeros(8, dtype=torch.float32)
    rx = torch.zeros(8, dtype=torch.float32)

    t0 = time.perf_counter()
    handle = executor.launch_async(
        data_buf=data,
        tx_staging_buf=tx,
        rx_staging_buf=rx,
        descriptor=desc,
        shard_elems=8,
        timeout_s=0.06,
    )
    status = handle.wait()
    elapsed = time.perf_counter() - t0
    assert status == RING_STATUS_TIMEOUT
    assert elapsed < 1.0
    assert desc.tx_ready_seq == 1

    # 2. Verify immediate control-plane abort exits the busy-polling loop cleanly.
    desc2 = HostPinnedRingDescriptor(pin_memory=False)
    desc2.update_topology(
        ring_size=2,
        ring_index=0,
        prev_rank=1,
        next_rank=1,
        membership_epoch=2,
    )
    handle2 = executor.launch_async(
        data_buf=data,
        tx_staging_buf=tx,
        rx_staging_buf=rx,
        descriptor=desc2,
        shard_elems=8,
        timeout_s=5.0,
    )
    time.sleep(0.02)
    desc2.abort()
    assert handle2.wait() == RING_STATUS_ABORTED


def test_consensus_control_plane_dynamic_join_and_heartbeat_eviction():
    consensus = RingConsensusService(
        host="127.0.0.1",
        port=0,
        authkey="test-ring",
        heartbeat_timeout_s=0.22,
        sweep_interval_s=0.03,
    )
    c_host, c_port = consensus.start()
    agents: list[ReplicaControlAgent] = []
    try:
        a0 = ReplicaControlAgent(
            member_id="core0",
            consensus_host=c_host,
            consensus_port=c_port,
            data_host="127.0.0.1",
            data_port=19001,
            authkey="test-ring",
            heartbeat_interval_s=0.05,
        )
        a1 = ReplicaControlAgent(
            member_id="core1",
            consensus_host=c_host,
            consensus_port=c_port,
            data_host="127.0.0.1",
            data_port=19002,
            authkey="test-ring",
            heartbeat_interval_s=0.05,
        )
        a_hyb = ReplicaControlAgent(
            member_id="hybrid0",
            consensus_host=c_host,
            consensus_port=c_port,
            data_host="127.0.0.1",
            data_port=19003,
            role="hybrid",
            authkey="test-ring",
            heartbeat_interval_s=0.05,
        )
        agents.extend([a0, a1, a_hyb])

        a0.join()
        a1.join()
        snap_hyb = a_hyb.join(insert_after="core0")
        assert [m.member_id for m in snap_hyb.ring_order] == ["core0", "hybrid0", "core1"]

        desc0 = HostPinnedRingDescriptor(pin_memory=False)
        snap0 = a0.refresh_pinned_descriptor(desc0, sync=True)
        assert snap0.ring_size == 3
        assert snap0.next_member.member_id == "hybrid0"
        assert snap0.prev_member.member_id == "core1"
        assert desc0.topology().ring_size == 3

        # Simulate sudden worker crash on `hybrid0` (stop heartbeats without RPC leave).
        a_hyb._stop.set()
        if a_hyb._thread is not None:
            a_hyb._thread.join(timeout=1.0)
            a_hyb._thread = None
        a_hyb._joined = False

        deadline = time.monotonic() + 2.0
        while "hybrid0" not in consensus.evicted_members() and time.monotonic() < deadline:
            time.sleep(0.03)
        assert "hybrid0" in consensus.evicted_members()

        rewired0 = a0.refresh_pinned_descriptor(desc0, sync=True)
        assert [m.member_id for m in rewired0.ring_order] == ["core0", "core1"]
        assert rewired0.next_member.member_id == "core1"
        assert desc0.topology().ring_size == 2
    finally:
        for agent in agents:
            agent.leave()
        consensus.close()


def test_decoupled_ring_allreduce_chunk_pipelining_and_live_rewire():
    consensus = RingConsensusService(
        host="127.0.0.1",
        port=0,
        authkey="ring-key",
        heartbeat_timeout_s=0.30,
        sweep_interval_s=0.03,
    )
    c_host, c_port = consensus.start()
    transports: list[DecoupledRingAllReduceTransport] = []
    try:
        def make_tx(mid: str) -> DecoupledRingAllReduceTransport:
            tx = DecoupledRingAllReduceTransport(
                member_id=mid,
                consensus_host=c_host,
                consensus_port=c_port,
                authkey="ring-key",
                chunk_bytes=4096,  # Force multi-chunk pipelining on a ~20 KB tensor.
                max_inflight_chunks=2,
                heartbeat_interval_s=0.05,
                step_timeout_s=1.5,
            )
            tx.start()
            transports.append(tx)
            return tx

        t0 = make_tx("core0")
        t1 = make_tx("core1")

        # Phase 1: 2-member multi-chunk unaligned Ring AllReduce.
        x0 = torch.linspace(-3.0, 3.0, steps=5003, dtype=torch.float32)
        x1 = torch.linspace(1.0, 9.0, steps=5003, dtype=torch.float32)
        with ThreadPoolExecutor(max_workers=3) as pool:
            f0 = pool.submit(t0.exchange, x0, average=True, exchange_seq=1)
            f1 = pool.submit(t1.exchange, x1, average=True, exchange_seq=1)
            r0, r1 = f0.result(timeout=5.0), f1.result(timeout=5.0)
        expected_2 = (x0 + x1) / 2.0
        assert torch.allclose(r0, expected_2, atol=1e-5)
        assert torch.allclose(r1, expected_2, atol=1e-5)

        # Phase 2: Hot-join a 3rd replica without touching t0 or t1 communicators.
        t2 = make_tx("core2")
        x2 = torch.full((5003,), 4.5, dtype=torch.float32)
        with ThreadPoolExecutor(max_workers=3) as pool:
            f0 = pool.submit(t0.exchange, x0, average=False, exchange_seq=2)
            f1 = pool.submit(t1.exchange, x1, average=False, exchange_seq=2)
            f2 = pool.submit(t2.exchange, x2, average=False, exchange_seq=2)
            r0, r1, r2 = f0.result(timeout=5.0), f1.result(timeout=5.0), f2.result(timeout=5.0)
        expected_3 = x0 + x1 + x2
        assert torch.allclose(r0, expected_3, atol=1e-5)
        assert torch.allclose(r1, expected_3, atol=1e-5)
        assert torch.allclose(r2, expected_3, atol=1e-5)

        # Phase 3: Crash `core2` ungracefully; surviving `core0` & `core1` recover
        # automatically once consensus evicts `core2` and rewires the ring.
        t2.control_agent._stop.set()
        t2.data_server.close()
        transports.remove(t2)

        with ThreadPoolExecutor(max_workers=2) as pool:
            f0 = pool.submit(t0.exchange, x0, average=True, exchange_seq=3)
            f1 = pool.submit(t1.exchange, x1, average=True, exchange_seq=3)
            r0_after, r1_after = f0.result(timeout=5.0), f1.result(timeout=5.0)
        assert torch.allclose(r0_after, expected_2, atol=1e-5)
        assert torch.allclose(r1_after, expected_2, atol=1e-5)
    finally:
        for tx in transports:
            tx.close()
        consensus.close()


def test_inter_replica_domain_end_to_end_with_bidirectional_rdma_lockstep(tmp_path):
    consensus = RingConsensusService(host="127.0.0.1", port=0, authkey="e2e")
    c_host, c_port = consensus.start()

    tx0 = DecoupledRingAllReduceTransport(
        member_id="core0",
        consensus_host=c_host,
        consensus_port=c_port,
        authkey="e2e",
        chunk_bytes=2048,
    )
    tx1 = DecoupledRingAllReduceTransport(
        member_id="core1",
        consensus_host=c_host,
        consensus_port=c_port,
        authkey="e2e",
        chunk_bytes=2048,
    )
    tx0.start()
    tx1.start()

    domain0 = InterReplicaGradientDomain(
        core_replica_ids=["core0", "core1"],
        transport=tx0,
        communication_domains=GradientCommunicationDomains(
            core_process_group="immutable-megatron-core-pg",
            hybrid_process_group=None,
            decoupled=True,
        ),
        require_isolated_process_group=True,
    )
    domain1 = InterReplicaGradientDomain(
        core_replica_ids=["core0", "core1"],
        transport=tx1,
        communication_domains=GradientCommunicationDomains(
            core_process_group="immutable-megatron-core-pg",
            hybrid_process_group=None,
            decoupled=True,
        ),
        require_isolated_process_group=True,
    )

    for dom in (domain0, domain1):
        assert dom.communication_state()["isolated_group_verified"] is True
        dom.request_join("hybrid0", "core0", membership_epoch=1)
        dom.mark_active("hybrid0", membership_epoch=1)

    received_payloads: list[GradientPayload] = []
    payload_ready = threading.Event()

    def on_hybrid_payload(payload: GradientPayload) -> None:
        received_payloads.append(payload)
        payload_ready.set()

    rdma_cfg = NativeRDMAConfig(max_bytes=8 * 1024 * 1024, chunk_bytes=4096)
    server = NativeRDMAGradientServer(
        host="127.0.0.1",
        port=0,
        authkey="e2e",
        on_payload=on_hybrid_payload,
        rdma_config=rdma_cfg,
        work_dir=tmp_path,
        update_timeout=5.0,
    )
    endpoint = server.start()
    client = NativeRDMAGradientClient(endpoint, rdma_config=rdma_cfg, timeout_s=5.0)

    try:
        g_core0 = torch.tensor([1.0, 4.0, 7.0, 10.0], dtype=torch.float32)
        g_core1 = torch.tensor([2.0, 5.0, 8.0, 11.0], dtype=torch.float32)
        g_hyb0 = torch.tensor([6.0, 9.0, 12.0, 15.0], dtype=torch.float32)

        hyb_payload = GradientPayload(
            replica_id="hybrid0",
            target_core_id="core0",
            tensors=(g_hyb0,),
            step=10,
            state_version=10,
            membership_epoch=1,
            sample_count=2,
            global_sample_count=6,
        )

        with ThreadPoolExecutor(max_workers=3) as pool:
            # Hybrid sends gradient and blocks on the persistent RDMA session for
            # the post-AllReduce global gradient update (Appendix D.2 lockstep).
            hyb_future = pool.submit(client.send, hyb_payload, expect_update=True)
            assert payload_ready.wait(timeout=3.0)

            f_c0 = pool.submit(
                domain0.reduce_core_gradients,
                core_gradients={"core0": (g_core0,)},
                hybrid_payloads=received_payloads,
                core_sample_counts={"core0": 2},
                global_sample_count=6,
                step=10,
                state_version=10,
            )
            f_c1 = pool.submit(
                domain1.reduce_core_gradients,
                core_gradients={"core1": (g_core1,)},
                hybrid_payloads=(),
                core_sample_counts={"core1": 2},
                global_sample_count=6,
                step=10,
                state_version=10,
            )
            out0 = f_c0.result(timeout=5.0)["core0"]
            out1 = f_c1.result(timeout=5.0)["core1"]

            server.publish_update(
                GradientUpdate(
                    replica_id="hybrid0",
                    tensors=out0,
                    step=10,
                    state_version=11,
                    membership_epoch=1,
                )
            )
            returned_update = hyb_future.result(timeout=5.0)

        expected_global = (2.0 * g_core0 + 2.0 * g_core1 + 2.0 * g_hyb0) / 6.0
        assert torch.allclose(out0[0], expected_global, atol=1e-6)
        assert torch.allclose(out1[0], expected_global, atol=1e-6)
        assert returned_update is not None
        assert returned_update.state_version == 11
        assert torch.allclose(returned_update.tensors[0], expected_global, atol=1e-6)
        # Verify zero temporary `.pt` files were written to `work_dir`.
        assert list(tmp_path.glob("*.pt")) == []
    finally:
        client.close()
        server.close()
        tx0.close()
        tx1.close()
        consensus.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPUs")
def test_cuda_2sm_ring_allreduce_with_hardware_ibverbs():
    from RL_Framework.infra.elastic import LibIbverbsRuntime

    has_ib = LibIbverbsRuntime.load() is not None
    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")

    consensus = RingConsensusService(host="127.0.0.1", port=0, authkey="cuda-ib")
    c_host, c_port = consensus.start()
    tx0 = DecoupledRingAllReduceTransport(
        member_id="gpu_lane0",
        consensus_host=c_host,
        consensus_port=c_port,
        authkey="cuda-ib",
        chunk_bytes=65536,
        use_ibverbs=has_ib,
        ib_device="auto",
    )
    tx1 = DecoupledRingAllReduceTransport(
        member_id="gpu_lane1",
        consensus_host=c_host,
        consensus_port=c_port,
        authkey="cuda-ib",
        chunk_bytes=65536,
        use_ibverbs=has_ib,
        ib_device="auto",
    )
    tx0.start()
    tx1.start()
    try:
        assert tx0.kernel_backend == "cuda_2sm_native"
        if has_ib:
            assert tx0.data_channel_backend == "ibverbs_rc_qp"

        a = torch.linspace(-5.0, 5.0, steps=100_003, dtype=torch.float32, device=dev0)
        b = torch.linspace(2.0, 12.0, steps=100_003, dtype=torch.float32, device=dev1)

        def _call0():
            with torch.cuda.device(dev0):
                return tx0.exchange(a, average=True, exchange_seq=1)

        def _call1():
            with torch.cuda.device(dev1):
                return tx1.exchange(b, average=True, exchange_seq=1)

        with ThreadPoolExecutor(max_workers=2) as pool:
            f0 = pool.submit(_call0)
            f1 = pool.submit(_call1)
            out0, out1 = f0.result(timeout=10.0), f1.result(timeout=10.0)
        torch.cuda.synchronize()

        expected = (a.cpu() + b.cpu()) / 2.0
        assert out0.is_cuda and out1.is_cuda
        assert torch.allclose(out0.cpu(), expected, atol=1e-5)
        assert torch.allclose(out1.cpu(), expected, atol=1e-5)
    finally:
        tx0.close()
        tx1.close()
        consensus.close()


@pytest.mark.parametrize("backend_choice", ["default", "tcp"])
def test_trainer_and_hybrid_worker_subprocess_e2e(tmp_path, backend_choice):
    """Verify default `decoupled_ring` AND manual `tcp` fallback end-to-end
    through `AsyncRLTrainer._init_nonblocking_elastic_core()`,
    `RuntimeElasticExecutor`, and a real `elastic_hybrid_worker.py` subprocess.
    """
    import subprocess
    import sys
    from types import SimpleNamespace

    from RL_Framework.config import AsyncRLConfig
    from RL_Framework.infra.cost_model.global_resource_planner import GlobalResourcePlanner
    from RL_Framework.infra.elastic.runtime_executor import RuntimeElasticExecutor
    from RL_Framework.trainer.async_rl_trainer import AsyncRLTrainer

    cfg = AsyncRLConfig(model_path="dummy-model")
    cfg.global_resource_planner.enabled = True
    cfg.global_resource_planner.elastic_hybrid_planning_enabled = True
    cfg.global_resource_planner.hybrid_worker_task_dir = str(tmp_path / "hybrid_tasks")
    cfg.global_resource_planner.gradient_server_host = "127.0.0.1"
    cfg.global_resource_planner.gradient_server_public_host = "127.0.0.1"
    if backend_choice == "default":
        assert cfg.global_resource_planner.gradient_transport_backend == "decoupled_ring"
    else:
        cfg.global_resource_planner.gradient_transport_backend = "tcp"

    received: list[GradientPayload] = []
    got_event = threading.Event()
    domain = InterReplicaGradientDomain(core_replica_ids=["dp0"])

    def _on_payload(p: GradientPayload) -> None:
        received.append(p)
        got_event.set()

    fake_engine = SimpleNamespace(
        elastic_gradient_domain=domain,
        configure_elastic_training=lambda *a, **kw: domain,
        get_elastic_core_replica_ids=lambda: ["dp0"],
        get_elastic_lane_state=lambda: {
            "data_parallel_rank": 0,
            "tensor_parallel_rank": 0,
            "pipeline_parallel_rank": 0,
            "context_parallel_rank": 0,
        },
        enqueue_hybrid_gradient_payload=_on_payload,
        set_elastic_gradient_domain=lambda d: None,
    )

    executor = RuntimeElasticExecutor(config=cfg, planner=GlobalResourcePlanner.from_config(cfg), train_engine=fake_engine)
    trainer = object.__new__(AsyncRLTrainer)
    trainer.config = cfg
    trainer.train_engine = fake_engine
    trainer.rank = 0
    trainer.is_main_process = True
    trainer.runtime_elastic_executor = executor
    trainer._elastic_membership_epochs = {}

    try:
        trainer._init_nonblocking_elastic_core()
        if backend_choice == "default":
            assert isinstance(domain.transport, DecoupledRingAllReduceTransport)
            # Ensure `_ensure_elastic_pool` inherits the decoupled ring transport
            # rather than overwriting it with `TorchDistributedRDMATransport`.
            executor._ensure_elastic_pool()
            assert executor.elastic_pool.gradient_domain.transport is domain.transport

        snap_file = tmp_path / "snap.pt"
        payload_file = tmp_path / "payload.pt"
        torch.save({"version": 1}, snap_file)
        torch.save(
            {
                "replica_id": "hybrid0",
                "target_core_id": "dp0",
                "tensors": (torch.tensor([3.5, -1.5], dtype=torch.float32),),
                "step": 1,
                "state_version": 1,
                "membership_epoch": 1,
            },
            payload_file,
        )

        ep = trainer._elastic_gradient_server.endpoint
        worker_script = Path(__file__).resolve().parents[1] / "scripts" / "elastic_hybrid_worker.py"
        cmd = [
            sys.executable,
            str(worker_script),
            "--worker-id",
            "hybrid0",
            "--target-core-id",
            "dp0",
            "--snapshot-path",
            str(snap_file),
            "--gradient-host",
            ep.host,
            "--gradient-port",
            str(ep.port),
            "--authkey",
            ep.authkey,
            "--gradient-transport",
            cfg.global_resource_planner.gradient_transport_backend,
            "--payload-file",
            str(payload_file),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15.0)
        assert proc.returncode == 0, f"worker failed: stdout={proc.stdout}\nstderr={proc.stderr}"
        assert got_event.wait(timeout=3.0)
        assert len(received) == 1
        assert torch.allclose(received[0].tensors[0], torch.tensor([3.5, -1.5]))
    finally:
        if getattr(trainer, "_ring_transport", None) is not None:
            trainer._ring_transport.close()
        for svc in getattr(trainer, "_ring_consensus_services", ()):
            svc.close()
        if getattr(trainer, "_elastic_gradient_server", None) is not None:
            trainer._elastic_gradient_server.close()
        executor.close()



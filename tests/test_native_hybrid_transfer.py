"""Check native Hybrid weight refresh and reverse gradient transfer with CPU stores."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import pytest
import torch

from RL_Framework.engine.megatron_core_train_engine import MegatronCoreTrainEngine


def _engine(*, gradient_only=False):
    engine = MegatronCoreTrainEngine(model_path='unused')
    engine.model = [torch.nn.Linear(2, 1, dtype=torch.bfloat16)]
    engine.model[0].register_buffer('scale', torch.tensor([3]), persistent=True)
    engine.gradient_only = gradient_only
    engine.get_parallel_state = lambda: dict(train_tp=1, train_pp=1, train_cp=1, train_ep=1, train_dp=1)
    return engine


def _manifest(tmp_path, source):
    from RL_Framework.infra.elastic.runtime_executor import RuntimeElasticExecutor

    revision = source.capture_elastic_state_snapshot('hybrid', 'dp1', weights_only=True)
    executor = SimpleNamespace(config=SimpleNamespace(train_ep_size=1, train_dp_size=2, train_tp_size=1,
                               train_cp_size=1), train_engine=source, _coordination_dir=lambda: tmp_path,
                               _elastic_replica_size_gpus=lambda: 1, _snapshot_manifests={},
                               _write_json_atomic=lambda path, data: path.write_text(json.dumps(data)))
    records = [dict(optimizer_revision=revision, lane={"data_parallel_rank": core},
                    snapshot_uri=uri) for core, uri in enumerate((
                        "ehp-nccl://other-core/rev", source.get_elastic_state_snapshot_path(revision, weights_only=True)))]
    path = RuntimeElasticExecutor._store_core_manifest(executor, records, revision, True)
    return path, json.loads(Path(path).read_text())


@pytest.mark.parametrize("resident", [False, True])
def test_native_nccl_installs_captured_shard_and_reuses_same_process(tmp_path, monkeypatch, resident):
    """Use the real receiver-owned stores and transport framing on a CPU lane."""
    import pickle
    import socket

    from RL_Framework.infra.elastic import native_nccl
    from RL_Framework.infra.sync import nccl_weight_sync as transport

    # Implement the two vLLM operations on the real shared TCPStore in this
    # CPU test. The deployment uses PyNcclCommunicator for tensor broadcasts.
    class StoreBroadcast:
        def __init__(self, spec):
            self.rank = spec.rank
            self.store = torch.distributed.PrefixStore(spec.session_id, spec.rendezvous_store)
            self.group = self
            self.sequence = 0

        def broadcast_obj(self, value, src):
            key = str(self.sequence)
            self.sequence += 1
            if self.rank == src:
                self.store.set(key, pickle.dumps(value))
                return value
            return pickle.loads(self.store.get(key))

        def broadcast(self, chunk, src):
            value = self.broadcast_obj(chunk if self.rank == src else None, src)
            if self.rank != src:
                chunk.copy_(value)

    communicators = {}

    def communicator(spec):
        key = (spec.session_id, spec.rank)
        if key not in communicators:
            communicators[key] = StoreBroadcast(spec)
        return communicators[key]

    monkeypatch.setattr(transport, '_communicator', communicator)
    monkeypatch.setattr(socket, 'gethostbyname', lambda host: '127.0.0.1')
    monkeypatch.setenv('LIBRA_HYBRID_RUN_ID', 'run')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    monkeypatch.setenv('LOCAL_RANK', '0')
    monkeypatch.setenv('SLURMD_NODENAME', 'worker')

    source, target = _engine(), _engine(gradient_only=True)
    source.hybrid_weight_transport = 'nccl'
    source._device = target._device = lambda: 'cpu'
    meta = SimpleNamespace(replica_id='hybrid', worker_id='hybrid', replica_world_size=1,
                           target_core_id='dp1', run_id='run', host='worker', gpus=[0])
    executor = SimpleNamespace(_hybrid_worker_meta={'hybrid': meta}, _closing=threading.Event(),
        config=SimpleNamespace(global_resource_planner=SimpleNamespace(elastic_hybrid_join_timeout_s=5)))
    if resident:
        target._native_runtime_id = 'first'
    previous_session = None
    with ThreadPoolExecutor(max_workers=1) as receiver:
        for revision, owner, generation in [(0, 'first', 1), (1, 'first', 1), (2, 'second', 2)]:
            if owner == 'second' and not resident:
                target = _engine(gradient_only=True)
                target._device = lambda: 'cpu'
            monkeypatch.setenv('LIBRA_HYBRID_LAUNCH_OWNER', owner)
            monkeypatch.setenv('LIBRA_HYBRID_GENERATION', str(generation))
            source.optimizer_revision = revision
            with torch.no_grad():
                source.model[0].weight.fill_(revision + 1)
            manifest, state = _manifest(tmp_path, source)
            with torch.no_grad():
                source.model[0].weight.fill_(77)
            meta.snapshot_path, meta.launch_owner, meta.generation = str(manifest), owner, generation
            future = receiver.submit(target.load_elastic_state_snapshot, manifest,
                                     target_core_id='dp1', replica_rank=0)
            request = native_nccl._pending_target(executor, 'hybrid', wait=True)
            native_nccl.send_lane(source, request)
            receipt = future.result(timeout=5)
            assert receipt['snapshot_id'] == state['snapshot_id']
            assert receipt['source_uri'] == state['lanes']['dp1']['0'] != state['lanes']['dp0']['0']
            assert receipt['target_core_id'] == 'dp1'
            assert receipt['optimizer_revision'] == revision
            expected_owner = 'first' if resident else f'{generation}/{owner}'
            assert f'/run/{expected_owner}/0' in receipt['nccl_session']
            if resident and previous_session:
                assert receipt['nccl_session'] == previous_session
            assert target.model[0].weight.eq(revision + 1).all()
            session_id = receipt['nccl_session']
            if previous_session and previous_session != session_id:
                with pytest.raises(ValueError, match='session'):
                    native_nccl.receive_gradients(source, previous_session)
            previous_session = session_id
            gradients = (torch.tensor([revision, -3.], dtype=torch.float32),
                         torch.tensor([[2.], [0.]], dtype=torch.bfloat16))
            with monkeypatch.context() as installed:
                installed.setattr(transport, '_communicator', lambda spec: pytest.fail("new gradient communicator"))
                incoming = native_nccl.receive_gradients(source, session_id)
                native_nccl.send_gradients(target, gradients)
                for expected, received in zip(gradients, incoming, strict=True):
                    torch.testing.assert_close(received, expected)
            source.release_elastic_state_snapshot(revision, weights_only=True)
    assert not source._native_weight_snapshots
    assert len(communicators) == (2 if resident else 4)


def test_held_refresh_grants_only_after_all_four_lanes_install_current_weights(tmp_path, monkeypatch):
    from RL_Framework.infra.elastic import native_nccl
    from RL_Framework.infra.elastic.weight_refresh import ready_held_workers, refresh_held_weights
    from RL_Framework.scripts import elastic_hybrid_worker as worker

    owner = dict(run_id="job", launch_owner="borrow-1", generation=1)
    meta = SimpleNamespace(worker_id="h", replica_id="h", target_core_id="dp0", replica_world_size=4,
                           weight_contract={"optimizer_revision": 8}, **owner)
    lanes = {str(rank): f"ehp-nccl://core-{rank}/rev9" for rank in range(4)}
    manifest = tmp_path / "revision9.json"
    manifest.write_text(json.dumps(dict(format="libra-ehp-lanes-v1", state_kind="weights",
                                        optimizer_revision=9, snapshot_id="snapshot9", lanes={"dp0": lanes})))
    executor = SimpleNamespace(
        elastic_pool=SimpleNamespace(membership_snapshot=lambda: {"h": {"role": "hybrid_training"}}),
        config=SimpleNamespace(global_resource_planner=SimpleNamespace(hybrid_worker_task_dir=tmp_path)),
        train_engine=SimpleNamespace(optimizer_revision=9), _hybrid_worker_meta={"h": meta},
        _snapshot_manifests={}, _lifecycle_lock=threading.RLock(), _capture_core_snapshot=lambda: str(manifest),
        hybrid_task_identity=lambda _: owner,
    )
    installs = []
    monkeypatch.setattr(native_nccl, "dispatch_install", lambda _, replica, *, snapshot: installs.append((replica, snapshot)))
    refresh_held_weights(executor)
    refresh_held_weights(executor)
    assert installs == [("h", str(manifest))]
    assert torch.load(meta.weight_install_task, weights_only=False) == dict(
        install_state=True, snapshot_path=str(manifest), **owner)
    for key, value in owner.items():
        monkeypatch.setenv("LIBRA_HYBRID_" + key.upper(), str(value))

    def write_lane(rank):
        monkeypatch.setenv("RANK", str(rank))
        monkeypatch.setattr(worker.os, "getpid", lambda: 1000 + rank)
        worker._touch_ready(tmp_path, "h", str(manifest), dict(
            acknowledged=True, snapshot_id="snapshot9", lane_snapshot_id=f"shard-{rank}",
            state_kind="weights", state_version=9, optimizer_revision=9,
            target_core_id="dp0", source_uri=lanes[str(rank)],
        ))

    for rank in range(3):
        write_lane(rank)
    assert ready_held_workers(executor, ["h"], 9) == []
    monkeypatch.setenv("LIBRA_HYBRID_LAUNCH_OWNER", "old")
    write_lane(3)
    assert ready_held_workers(executor, ["h"], 9) == []
    monkeypatch.setenv("LIBRA_HYBRID_LAUNCH_OWNER", owner["launch_owner"])
    write_lane(3)
    assert ready_held_workers(executor, ["h"], 9) == ["h"]
    assert ready_held_workers(executor, ["h"], 10) == []


@pytest.mark.parametrize("failure", [RuntimeError("sleep did not release the TP4 service"), TimeoutError()])
def test_core_aborts_before_adam_when_in_step_handoff_failed(failure):
    from concurrent.futures import Future
    from types import SimpleNamespace
    from RL_Framework.infra.elastic.native_nccl import in_step_sender

    failed = Future()
    failed.set_exception(failure)
    engine = SimpleNamespace()
    sender = in_step_sender(SimpleNamespace(is_main_process=True, train_engine=engine),
                            SimpleNamespace(starter=failed))
    with pytest.raises(RuntimeError, match=type(failure).__name__):
        sender(wait=True)


def test_missing_core_snapshot_lane_aborts_independent_install(monkeypatch):
    from concurrent.futures import Future
    from RL_Framework.infra.elastic import native_nccl

    starter = Future()
    handle = Future()
    loan = SimpleNamespace(starter=starter, joins={"first": handle})
    engine = SimpleNamespace(_native_weight_snapshots={})
    trainer = SimpleNamespace(is_main_process=True, train_engine=engine, runtime_elastic_executor=object())
    target = dict(requests=[dict(rank=0, uri="ehp-nccl://dp1/missing")])
    monkeypatch.setattr(native_nccl, "_pending_target", lambda *a, **kw: target)
    send = native_nccl.in_step_sender(trainer, loan)
    assert send.ready()
    with pytest.raises(RuntimeError, match="sent model lanes .*expected"):
        send(wait=False)

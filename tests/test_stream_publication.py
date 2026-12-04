"""Supervisor drain/cancel and synchronous publication of a returned service."""

from concurrent.futures import CancelledError, ThreadPoolExecutor
import json
from threading import Event
from types import SimpleNamespace

import pytest

from RL_Framework.infra.sync import nccl_publication, publication_session
from RL_Framework.infra.sync.publication_intent import read_publication_intent
from RL_Framework.scripts import restartable_vllm_server
from RL_Framework.trainer.async_rl_trainer import AsyncRLTrainer


@pytest.fixture
def trainer(tmp_path, monkeypatch):
    trainer = AsyncRLTrainer.__new__(AsyncRLTrainer)
    trainer.is_main_process = True
    trainer.config = SimpleNamespace(vllm_endpoints="a,b,c", vllm_tp_size=1,
        rollout_nccl_host="core", rollout_weight_sync_control_dir=str(tmp_path),
        rollout_weight_sync_poll_interval_s=.005, rollout_weight_sync_timeout_s=2)
    trainer._rollout_unavailable_ids = {"instance_2"}
    trainer._restored_rollouts_pending_publication = set()
    trainer.runtime_elastic_executor = SimpleNamespace(
        _lent_rollout={"engines": [SimpleNamespace(instance_id="instance_2")]})
    trainer._record_rollout_weight_version = lambda **kwargs: None
    trainer.train_engine = SimpleNamespace(optimizer_revision=1)
    monkeypatch.setattr(publication_session, "live_publication_state", lambda endpoint:
        dict(server_generation_verified=True, server_instance_id=endpoint, tp_size=1, server_generation=0))
    return trainer


@pytest.mark.parametrize("valid_ack", [True, False])
def test_staged_publication_requires_every_current_installation(trainer, tmp_path, valid_ack):
    txn = nccl_publication.NcclPublication(trainer, 1, staged=True)
    for name, (identity, generation) in txn.previous.items():
        trainer._write_json_atomic(tmp_path / f"drained_{name}_{txn.snapshot}.json", dict(
            snapshot_id=txn.snapshot, server_instance_id=identity, server_generation=generation))
    assert txn.drained()
    assert read_publication_intent(tmp_path, txn.snapshot) is None
    trainer.train_engine.optimizer_revision = 2
    assert txn.begin_send()["optimizer_revision"] == 2
    assert read_publication_intent(tmp_path, txn.snapshot) == {"optimizer_revision": 2}
    for name, identity in [("instance_0", "a"), ("instance_1", "b" if valid_ack else "old-service")]:
        assert txn.poll_installation() is None
        trainer._write_json_atomic(tmp_path / f"ack_{name}_1.json", dict(
            instance_id=name, version=1, snapshot_id=txn.snapshot, optimizer_revision=2,
            server_response=dict(snapshot_id=txn.snapshot, optimizer_revision=2,
                                 service_instance_id=identity, service_generation=1, prefix_cache_cleared=True)))
    if valid_ack:
        receipt = txn.poll_installation()
        assert receipt["optimizer_revision"] == 2
        assert receipt["target_ids"] == ["instance_0", "instance_1"]
    else:
        with pytest.raises(RuntimeError, match="Invalid physical-engine ACK"):
            txn.poll_installation()


@pytest.mark.parametrize("outcome", ["send", "abort", "replacement", "timeout"])
def test_publication_intent_releases_waiting_receiver(trainer, tmp_path, monkeypatch, outcome):
    trainer._rollout_unavailable_ids.add("instance_1")
    trainer.runtime_elastic_executor._lent_rollout["engines"].append(SimpleNamespace(instance_id="instance_1"))
    args = SimpleNamespace(instance_id="instance_0", health_url="http://a/health", ready_timeout=2, poll_interval=.01)
    calls = []

    def post(url, path, payload, timeout):
        calls.append(path)
        return payload

    monkeypatch.setattr(restartable_vllm_server, "post_to_service", post)
    if outcome == "timeout":
        trainer.config.rollout_weight_sync_timeout_s = .3
    txn = nccl_publication.NcclPublication(trainer, 1, staged=True)
    with ThreadPoolExecutor(1) as pool:
        receiver = pool.submit(restartable_vllm_server.wait_for_publication_send, args, tmp_path, txn.request)
        try:
            if outcome != "timeout":
                txn.wait_for(txn.drained, Event())
                assert read_publication_intent(tmp_path, txn.snapshot) is None
            if outcome == "send":
                trainer.train_engine.optimizer_revision = 2
                txn.begin_send()
                assert receiver.result(timeout=2) == 2
                with pytest.raises(RuntimeError, match="Cannot cancel a committed"):
                    txn.cancel_drain()
            elif outcome == "abort":
                txn.cancel_drain()
            elif outcome == "replacement":
                trainer._write_json_atomic(tmp_path / "reload_request.json", dict(txn.request, snapshot_id="replacement"))
            if outcome != "send":
                assert receiver.result(timeout=2) is None
                with pytest.raises(CancelledError, match="drain was cancelled"):
                    txn.begin_send()
        finally:
            if not receiver.done():
                txn.cancel_drain()
    if outcome == "send":
        assert calls == ["/publication/drain"]
    else:
        txn.wait_for(txn.cancelled, Event())
        assert calls == ["/publication/drain", "/publication/cancel_drain"]
        assert (tmp_path / f"cancelled_instance_0_{txn.snapshot}").is_file()


def test_publication_rejects_revision_change_after_send_intent(trainer):
    txn = nccl_publication.NcclPublication(trainer, 1)
    request = txn.begin_send()
    trainer.train_engine.optimizer_revision = 2
    trainer.train_engine.stream_rollout_weights = lambda: pytest.fail("Must not export a different revision")

    with pytest.raises(RuntimeError, match="Optimizer revision changed before rollout weight export"):
        nccl_publication.send_publication(trainer, request, txn)


@pytest.mark.parametrize("owner", ["return-1", "old-loan"])
def test_sync_publication_checks_returned_service_owner(trainer, tmp_path, monkeypatch, owner):
    import torch
    from RL_Framework.infra.sync import nccl_weight_sync

    trainer._restored_rollouts_pending_publication.add("instance_2")
    trainer.runtime_elastic_executor._lent_rollout = None
    trainer.runtime_elastic_executor._rollout_return_grants = {
        "instance_2": dict(owner="return-1", server_instance_id="c", server_generation=0)}
    trainer.train_engine.train_backend = "megatron_core"
    trainer.train_engine.stream_rollout_weights = lambda: iter([("w", torch.ones(1))])
    trainer._record_weight_sync_phase = lambda phase: None

    def read_state(endpoint):
        return dict(server_instance_id=endpoint, server_generation=0, server_generation_verified=endpoint != "c",
                    closed=endpoint == "c", loan_phase="woken" if endpoint == "c" else None, tp_size=1)

    def send(weights, spec, **kwargs):
        request = json.loads((tmp_path / "reload_request.json").read_text())
        assert "staged" not in request and spec.world_size == 4
        assert request["rollout_return_grants"] == {
            "instance_2": dict(return_owner="return-1", expected_service_generation=0)}
        assert [name for name, _ in weights] == ["w"]
        for name, identity in request["expected_service_instance_ids"].items():
            reply = dict(service_instance_id=identity, service_generation=1, prefix_cache_cleared=True,
                         snapshot_id=request["snapshot_id"], optimizer_revision=1)
            if name == "instance_2":
                reply["return_owner"] = owner
            trainer._write_json_atomic(tmp_path / f"ack_{name}_1.json", dict(version=1, instance_id=name,
                snapshot_id=request["snapshot_id"], optimizer_revision=1, server_response=reply))

    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    monkeypatch.setattr(nccl_weight_sync, "send_weights", send)
    if owner == "old-loan":
        with pytest.raises(RuntimeError, match="Invalid physical-engine ACK"):
            trainer._sync_weights_nccl(1, read_state=read_state)
    else:
        receipt = trainer._sync_weights_nccl(1, read_state=read_state)
        assert receipt["target_ids"] == ["instance_0", "instance_1", "instance_2"]

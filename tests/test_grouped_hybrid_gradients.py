"""Exercise the CPU-visible contracts of grouped Core and Hybrid training."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import threading

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from RL_Framework.engine.megatron_core_train_engine import MegatronCoreTrainEngine
from RL_Framework.infra.elastic.gradient_ipc import ElasticGradientClient, ElasticGradientServer
from RL_Framework.infra.elastic.hybrid_pool import GradientPayload, InterReplicaGradientDomain
from RL_Framework.tests.gloo_lifecycle import gloo_process_group


def _payload(**changes):
    return replace(GradientPayload('hybrid', 'dp0', (torch.tensor([9.]),),
                                  step=3, state_version=2, membership_epoch=7,
                                  sample_count=2, global_sample_count=8), **changes)


@pytest.mark.parametrize("bad_layout", [False, True])
def test_nccl_control_defers_tensor_transfer_until_core_merge(bad_layout):
    engine = MegatronCoreTrainEngine.__new__(MegatronCoreTrainEngine)
    domain = InterReplicaGradientDomain(core_replica_ids=["dp0"])
    domain.request_join("hybrid", "dp0", membership_epoch=7)
    domain.mark_active("hybrid", membership_epoch=7)
    engine.elastic_gradient_domain = domain
    engine.elastic_gradient_delivery_only = True
    engine._pending_hybrid_gradients = []
    engine._elastic_seen_payloads = set()
    engine._hybrid_gradient_condition = threading.Condition()
    engine._elastic_active_gradient_timeout_s = 2.
    engine._elastic_batch_partition = (6, 8, {"hybrid": 2})
    engine._elastic_training_step = 3
    engine._elastic_expected_state_version = 2
    engine._elastic_step_hybrid_workers = ("hybrid",)
    engine.get_data_parallel_rank = lambda: 0
    grad = torch.tensor([1.])
    engine._model_main_gradients = lambda: [grad]
    queued, sent = threading.Event(), threading.Event()
    transferred = []

    def enqueue(payload):
        engine.enqueue_hybrid_gradient_payload(payload)
        queued.set()

    def send_tensors(tensors):
        transferred.extend(tensors)
        sent.set()

    def receive_tensors(session):
        assert session == "installed-lane"
        assert sent.wait(2.)
        yield from transferred

    server = ElasticGradientServer(on_payload=enqueue, receive_nccl=receive_tensors, update_timeout=2.)
    endpoint = server.start()
    engine._elastic_gradient_update_callback = server.publish_update
    client = ElasticGradientClient(endpoint, timeout=3.)
    payload = _payload(tensors=(torch.ones(2) if bad_layout else torch.tensor([1.]),),
                       normalized_by_global_batch=True)
    try:
        with ThreadPoolExecutor(max_workers=1) as workers:
            delivery = workers.submit(client.send, payload, expect_update=True,
                                      nccl_session="installed-lane", send_nccl=send_tensors)
            assert queued.wait(2.)
            assert not sent.is_set()
            if bad_layout:
                with pytest.raises(RuntimeError, match="shape or dtype mismatch"):
                    engine._apply_elastic_inter_replica_gradients()
                with pytest.raises(ConnectionError):
                    delivery.result(timeout=3.)
                assert not sent.is_set()
                torch.testing.assert_close(grad, torch.tensor([1.]))
            else:
                engine._apply_elastic_inter_replica_gradients()
                update = delivery.result(timeout=2.)
                torch.testing.assert_close(grad, torch.tensor([2.]))
                assert (update.step, update.state_version, update.membership_epoch, update.tensors) == (3, 2, 7, ())
    finally:
        server.close()


class _GradientModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([2.]))
        self.weight.main_grad = torch.zeros(1)
        self.weight.register_hook(self._accumulate)

    def _accumulate(self, gradient):
        self.weight.main_grad.add_(gradient)
        return gradient

    def zero_grad_buffer(self):
        self.weight.main_grad.zero_()


class _AdamAdapter:
    def __init__(self, model):
        self.model = model
        self.inner = torch.optim.Adam(model.parameters(), lr=.01)

    def zero_grad(self):
        self.inner.zero_grad()

    def scale_loss(self, loss):
        return loss

    def step(self):
        self.model.weight.grad = self.model.weight.main_grad.clone()
        self.inner.step()
        return True, self.model.weight.main_grad.norm(), 0


@pytest.mark.parametrize("fault", ["", "missing", "shape", "retired", "retired_at_merge"])
def test_gradient_only_ack_is_gated_by_the_assigned_merge(fault, monkeypatch):
    engine = MegatronCoreTrainEngine.__new__(MegatronCoreTrainEngine)
    domain = InterReplicaGradientDomain(core_replica_ids=["dp0"])
    domain.request_join("hybrid", "dp0", membership_epoch=7)
    domain.mark_active("hybrid", membership_epoch=7)
    engine.elastic_gradient_domain = domain
    engine.elastic_gradient_delivery_only = True
    engine._pending_hybrid_gradients = []
    engine._elastic_seen_payloads = set()
    engine._hybrid_gradient_condition = threading.Condition()
    engine._elastic_active_gradient_timeout_s = .01
    engine._elastic_batch_partition = (6, 8, {"hybrid": 2})
    engine._elastic_training_step = 3
    engine._elastic_expected_state_version = 2
    engine._elastic_step_hybrid_workers = ("hybrid",)
    engine.get_data_parallel_rank = lambda: 0
    grad = torch.tensor([1.])
    engine._model_main_gradients = lambda: [grad]
    replies = []
    engine._elastic_gradient_update_callback = replies.append
    if fault != "missing":
        engine.enqueue_hybrid_gradient_payload(_payload(tensors=(torch.ones(2) if fault == "shape" else torch.tensor([4.]),)))
    if fault == "retired":
        domain.detach("hybrid", membership_epoch=8)
    if fault == "retired_at_merge":
        reduce = domain.reduce_core_gradients

        def retire_then_reduce(**kwargs):
            domain.detach("hybrid", membership_epoch=8)
            return reduce(**kwargs)

        monkeypatch.setattr(domain, "reduce_core_gradients", retire_then_reduce)
    if fault:
        with pytest.raises(RuntimeError, match="gradient delivery failed"):
            engine._apply_elastic_inter_replica_gradients()
        assert replies == []
        assert grad.item() == 1.
    else:
        engine._apply_elastic_inter_replica_gradients()
        assert grad.item() == 2.
        assert len(replies) == 1 and replies[0].tensors == ()
        assert (replies[0].step, replies[0].state_version, replies[0].membership_epoch) == (3, 2, 7)


def _deliver_tp_gradient(rank, directory, failed_lane):
    from datetime import timedelta
    with gloo_process_group(init_method=(directory / "tp-rendezvous").as_uri(),
                            rank=rank, world_size=2, timeout=timedelta(seconds=15)):
        lane_groups = [dist.new_group([i]) for i in range(2)]
        domain = InterReplicaGradientDomain(core_replica_ids=["dp0"], replica_world_size=2,
                                            local_replica_rank=rank)
        domain.bind_hybrid_process_group(lane_groups[rank])
        domain.request_join("hybrid", "dp0", membership_epoch=7)
        domain.mark_active("hybrid", membership_epoch=7)
        engine = MegatronCoreTrainEngine.__new__(MegatronCoreTrainEngine)
        engine.elastic_gradient_domain = domain
        engine.elastic_gradient_delivery_only = True
        engine._elastic_seen_payloads = set()
        engine._pending_hybrid_gradients = []
        engine._hybrid_gradient_condition = threading.Condition()
        engine._elastic_active_gradient_timeout_s = 1.
        engine._elastic_batch_partition = (6, 8, {"hybrid": 2})
        engine._elastic_training_step = 3
        engine._elastic_expected_state_version = 2
        engine._elastic_step_hybrid_workers = ("hybrid",)
        engine.get_data_parallel_rank = lambda: 0
        grad = torch.ones(1)
        engine._model_main_gradients = lambda: [grad]
        engine._elastic_gradient_update_callback = lambda _: (directory / f"ack-{rank}").touch()
        engine.enqueue_hybrid_gradient_payload(_payload(replica_world_size=2, replica_rank=rank,
            tensors=(torch.ones(2 if rank == failed_lane else 1),)))
        if failed_lane is not None:
            with pytest.raises(RuntimeError, match="shape mismatch"):
                engine._apply_elastic_inter_replica_gradients()
        else:
            engine._apply_elastic_inter_replica_gradients()


@pytest.mark.parametrize("failed_lane", [None, 1])
def test_tp_delivery_receipts_require_all_core_lanes_to_merge(tmp_path, failed_lane):
    mp.spawn(_deliver_tp_gradient, args=(tmp_path, failed_lane), nprocs=2, join=True)
    assert len(list(tmp_path.glob("ack-*"))) == (2 if failed_lane is None else 0)


def test_grouped_claims_match_two_full_batch_adam_updates(monkeypatch):
    import sys
    from types import SimpleNamespace

    monkeypatch.setitem(sys.modules, "megatron.core.distributed",
                        SimpleNamespace(finalize_model_grads=lambda _: None))
    core, hybrid = (MegatronCoreTrainEngine.__new__(MegatronCoreTrainEngine) for _ in range(2))
    for engine in (core, hybrid):
        model = _GradientModel()
        engine.model = [model]
        engine.optimizer = _AdamAdapter(model) if engine is core else None
        engine.optimizer_revision = engine.current_version = 0
        engine.recompute_logprobs = lambda _: None
        engine.get_data_parallel_world_size = lambda: 1
        engine.get_data_parallel_rank = lambda: 0
        engine._iter_micro_batches = lambda rows: (
            {"trajectories": rows[i:i + 2]} for i in range(0, len(rows), 2)
        )
        engine._forward = lambda batch, model=model: (
            model.weight - torch.tensor(batch["trajectories"])
        ).square().mean()
        engine._loss = lambda batch, loss: (
            loss, dict(loss=float(loss.detach()), pg_loss=float(loss.detach()),
                       n_samples=len(batch["trajectories"]), reward_sum=0., kl=0.)
        )
        engine._reduce_stats = lambda stats: stats

    core.elastic_gradient_domain = InterReplicaGradientDomain(core_replica_ids=["dp0"])
    core.elastic_gradient_domain.request_join("hybrid", "dp0", membership_epoch=7)
    core.elastic_gradient_domain.mark_active("hybrid", membership_epoch=7)
    core._hybrid_gradient_condition = threading.Condition()
    core._elastic_active_gradient_timeout_s = .01
    core._elastic_seen_payloads = set()
    core._pending_hybrid_gradients = []
    core.elastic_gradient_delivery_only = True
    acknowledgments = []
    core._elastic_gradient_update_callback = acknowledgments.append
    reference = torch.nn.Parameter(core.model[0].weight.detach().clone())
    adam = torch.optim.Adam([reference], lr=.01)
    for step, inputs in enumerate((list(range(12)), list(range(4, 16)))):
        hybrid.model[0].load_state_dict(core.model[0].state_dict())
        hybrid.optimizer_revision = step
        core.set_elastic_training_step(step, ["hybrid"])
        core.set_elastic_batch_partition(4, len(inputs), {"hybrid": 8})
        payload = hybrid.compute_elastic_grouped_gradient_payload(
            iter([inputs[4:8], inputs[8:]]), worker_id="hybrid", target_core_id="dp0",
            step=step, state_version=step, membership_epoch=7, global_sample_count=len(inputs),
        )
        assert payload.normalized_by_global_batch
        expected_hybrid = (2 * (reference.detach() - torch.tensor(inputs[4:]))).sum() / len(inputs)
        torch.testing.assert_close(payload.tensors[0], expected_hybrid.reshape_as(reference))
        core.enqueue_hybrid_gradient_payload(payload)
        stats, _ = core.grpo_update_grouped(iter([inputs[:4]]), global_sample_count=len(inputs))

        adam.zero_grad()
        loss = (reference - torch.tensor(inputs)).square().mean()
        loss.backward()
        adam.step()
        weight = core.model[0].weight
        torch.testing.assert_close(weight.main_grad, reference.grad)
        torch.testing.assert_close(weight, reference)
        assert stats["loss"] == pytest.approx(loss.item())
        assert stats["n_samples"] == len(inputs)
        assert core.optimizer_revision == step + 1
        assert len(acknowledgments) == step + 1
        for key in ("exp_avg", "exp_avg_sq", "step"):
            torch.testing.assert_close(core.optimizer.inner.state[weight][key], adam.state[reference][key])

    core.set_elastic_training_step(2, ["hybrid"])
    core.set_elastic_batch_partition(4, 12, {"hybrid": 8})
    with pytest.raises(RuntimeError, match="timed out waiting for active hybrid gradients"):
        core.grpo_update_grouped(iter([inputs[:4]]), global_sample_count=12)
    assert core.optimizer_revision == 2 and len(acknowledgments) == 2
    torch.testing.assert_close(core.model[0].weight, reference)


def _two_core_updates(rank, store, missing_lane):
    """Two real Gloo Core ranks, with both Hybrid deliveries routed to DP1."""
    import sys
    from datetime import timedelta
    from types import SimpleNamespace

    with gloo_process_group(init_method=store.as_uri(), rank=rank, world_size=2,
                            timeout=timedelta(seconds=20)):
        core_group = dist.new_group([0, 1])
        class Adam(_AdamAdapter):
            def step(self):
                self.model.weight.grad = self.model.weight.main_grad.clone()
                norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), .3)
                self.inner.step()
                return True, norm, 0

        def make_engine(hybrid=False):
            engine = MegatronCoreTrainEngine.__new__(MegatronCoreTrainEngine)
            model = _GradientModel()
            engine.model = [model]
            engine.optimizer = None if hybrid else Adam(model)
            engine.optimizer_revision = engine.current_version = 0
            engine.recompute_logprobs = lambda _: None
            engine.get_data_parallel_world_size = lambda: 1 if hybrid else 2
            engine.get_data_parallel_rank = lambda: rank
            engine._device = lambda: "cpu"
            engine._parallel_state = lambda: SimpleNamespace(get_data_parallel_group=lambda **_: core_group)
            engine._iter_micro_batches = lambda rows: [{"trajectories": rows}]
            engine._forward = lambda batch: (model.weight - torch.tensor(batch["trajectories"])).square().mean()
            engine._loss = lambda batch, loss: (loss, dict(loss=loss.detach(), pg_loss=loss.detach(),
                n_samples=len(batch["trajectories"]), reward_sum=0., kl=0.))
            return engine

        core = make_engine()
        hybrids = {"one": make_engine(True), "two": make_engine(True)}
        domain = InterReplicaGradientDomain(core_replica_ids=["dp0", "dp1"])
        domain.bind_hybrid_process_group(core_group)
        core.elastic_gradient_domain = domain
        core.elastic_gradient_delivery_only = True
        core._hybrid_gradient_condition = threading.Condition()
        core._pending_hybrid_gradients = []
        core._elastic_seen_payloads = set()
        core._elastic_active_gradient_timeout_s = .2
        receipts = []
        core._elastic_gradient_update_callback = receipts.append
        for name in hybrids:
            domain.request_join(name, "dp1", membership_epoch=7)
            domain.mark_active(name, membership_epoch=7)

        def finalize(models):
            if models[0] is core.model[0]:
                dist.all_reduce(models[0].weight.main_grad, group=core_group)
                models[0].weight.main_grad.div_(2)

        sys.modules["megatron.core.distributed"] = SimpleNamespace(finalize_model_grads=finalize)
        reference = torch.nn.Parameter(core.model[0].weight.detach().clone())
        adam = torch.optim.Adam([reference], lr=.01)
        for step in range(2):
            groups = [[2*i+step, 2*i+1+step] for i in range(6)]
            # DP0 contributes two groups and receives no Hybrid. DP1
            # contributes one group; its two workers contribute one and two.
            owned = groups[:2] if rank == 0 else groups[2:3]
            counts = {"one": 2, "two": 4}
            core.set_elastic_training_step(step, list(hybrids) if rank == 1 else [])
            core.set_elastic_batch_partition(2*len(owned), 12, counts)
            if rank == 1:
                for name, assigned in zip(hybrids, (groups[3:4], groups[4:])):
                    hybrid = hybrids[name]
                    hybrid.optimizer_revision = step
                    hybrid.model[0].load_state_dict(core.model[0].state_dict())
                    payload = hybrid.compute_elastic_grouped_gradient_payload(
                        assigned, worker_id=name, target_core_id="dp1", step=step, state_version=step,
                        membership_epoch=7, global_sample_count=12)
                    if not (missing_lane and name == "two"):
                        core.enqueue_hybrid_gradient_payload(payload)
            if missing_lane:
                with pytest.raises(RuntimeError, match="missing=.*two"):
                    core.grpo_update_grouped(owned, global_sample_count=12)
                assert core.optimizer_revision == 0 and not receipts
                break
            stats, _ = core.grpo_update_grouped(owned, global_sample_count=12)
            adam.zero_grad()
            loss = (reference - torch.tensor(groups)).square().mean()
            loss.backward()
            weight = core.model[0].weight
            tolerance = dict(atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(weight.main_grad, reference.grad, **tolerance)
            torch.nn.utils.clip_grad_norm_([reference], .3)
            adam.step()
            assert stats["loss"] == pytest.approx(loss.item(), abs=1e-6, rel=1e-6)
            assert stats["n_samples"] == 12 and core.optimizer_revision == step + 1
            assert len(receipts) == ((step+1)*2 if rank == 1 else 0)
            torch.testing.assert_close(weight, reference, **tolerance)
            for key in ("step", "exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(core.optimizer.inner.state[weight][key], adam.state[reference][key],
                                           **tolerance)


@pytest.mark.parametrize("missing_lane", [False, True])
def test_uneven_core_and_hybrid_update_or_missing_delivery(tmp_path, missing_lane):
    mp.spawn(_two_core_updates, args=(tmp_path / "rendezvous", missing_lane), nprocs=2)


def test_dispatched_worker_completes_two_grants_after_native_merge_ack(tmp_path, monkeypatch):
    import json
    import time
    from queue import Queue
    from pathlib import Path
    from types import SimpleNamespace
    from RL_Framework.infra.elastic import native_nccl
    from RL_Framework.scripts import elastic_hybrid_worker as worker
    from RL_Framework.trainer.async_rl_trainer import AsyncRLTrainer

    # Use the production task file, numbered grants, worker loop, TCP
    # metadata and merge acknowledgment. This CPU queue carries just the
    # tensors normally sent on the installed NCCL session.
    identity = dict(run_id="run", launch_owner="owner", generation=1)
    for key, val in identity.items():
        monkeypatch.setenv("LIBRA_HYBRID_" + key.upper(), str(val))
    domain = InterReplicaGradientDomain(core_replica_ids=["dp0"])
    domain.request_join("hybrid", "dp0", membership_epoch=7)
    domain.mark_active("hybrid", membership_epoch=7)
    core = MegatronCoreTrainEngine.__new__(MegatronCoreTrainEngine)
    core.elastic_gradient_domain = domain
    core.optimizer_revision = core.current_version = 2
    core.get_data_parallel_rank = lambda: 0
    core._hybrid_gradient_condition = threading.Condition()
    core._elastic_active_gradient_timeout_s = 2.
    core._elastic_seen_payloads, core._pending_hybrid_gradients = set(), []
    core.elastic_gradient_delivery_only = True
    merged = torch.ones(1)
    core._model_main_gradients = lambda: [merged]
    queue = Queue()
    anchored = []

    def accumulate(groups, **kwargs):
        values = [row["value"] for group in groups for row in group]
        assert values == [2, 3]
        return _payload(sample_count=len(values), global_sample_count=4,
                        tensors=(torch.tensor([sum(values)/4]),), normalized_by_global_batch=True)

    def receive(session):
        assert session == "physical"
        yield from queue.get(timeout=3)

    monkeypatch.setattr(native_nccl, "send_gradients", lambda _, tensors: queue.put(tensors))
    lane = dict(data_parallel_rank=0, tensor_parallel_rank=0, pipeline_parallel_rank=0, context_parallel_rank=0)
    hybrid = SimpleNamespace(gradient_only=True, optimizer_revision=2, grpo_objective="legacy",
        _elastic_state_receipt={"nccl_session": "physical"}, get_elastic_lane_state=lambda: lane,
        recompute_logprobs=lambda rows: anchored.extend(x["value"] for x in rows),
        compute_elastic_grouped_gradient_payload=accumulate)
    trainer = AsyncRLTrainer.__new__(AsyncRLTrainer)
    trainer.is_main_process = True
    trainer.train_engine = core
    trainer._elastic_membership_run_id = "membership-run"
    trainer.config = SimpleNamespace(batch_size=4, global_resource_planner=SimpleNamespace(
        hybrid_worker_task_dir=str(tmp_path), hybrid_lockstep_gradient_sync=False))
    trainer.runtime_elastic_executor = SimpleNamespace(hybrid_task_identity=lambda _: identity,
        record_hybrid_task_assignment=lambda *args: None)
    membership = tmp_path / "membership"
    membership.mkdir()
    (membership / "hybrid.json").write_text(json.dumps(dict(run_id="membership-run", role="hybrid_training",
                                                           membership_epoch=7)))
    server = ElasticGradientServer(on_payload=core.enqueue_hybrid_gradient_payload, receive_nccl=receive,
                                   update_timeout=3.)
    endpoint = server.start()
    core.set_elastic_gradient_update_callback(server.publish_update)
    (tmp_path/"rank_0.json").write_text(json.dumps(dict(lane, **endpoint.to_dict(), backend="nccl")))
    args = worker.parse_args(["--worker-id", "hybrid", "--target-core-id", "dp0", "--snapshot-path", "revision2",
        "--gradient-host", endpoint.host, "--gradient-port", str(endpoint.port), "--gradient-transport", "nccl",
        "--task-dir", str(tmp_path), "--gradient-endpoint-dir", str(tmp_path), "--poll-interval", ".01"])
    trainer._pending_hybrid_training_batches = {"hybrid": [{"value": 2}]}
    channel = trainer._dispatch_hybrid_training_batches(3, claim_groups=True)["hybrid"]
    pool = ThreadPoolExecutor(1)
    running = pool.submit(worker._serve_tasks, args, hybrid, tmp_path)
    try:
        deadline = time.monotonic() + 4
        while not channel.requested(1):
            if running.done():
                running.result()
            assert time.monotonic() < deadline
            time.sleep(.01)
        channel.reply(1, [{"value": 3}])
        core.set_elastic_training_step(3, ["hybrid"])
        core.set_elastic_batch_partition(2, 4, {"hybrid": 2})
        channel.reply(2, None)
        core._apply_elastic_inter_replica_gradients()
        (tmp_path/"shutdown").touch()
        running.result(timeout=3)
        assert anchored == [2, 3] and server.received_count == 1
        assert merged.item() == 2.25 and Path(str(channel.task_path) + ".done").exists()
    finally:
        (tmp_path/"shutdown").touch()
        channel.task_path.unlink(missing_ok=True)
        server.close()
        pool.shutdown()

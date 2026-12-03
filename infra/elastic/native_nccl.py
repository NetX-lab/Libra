"""Transfer native weight shards and return gradients over the same two-rank NCCL lanes."""

import copy
from datetime import timedelta
import os
from pathlib import Path
import socket
import time
import uuid

import torch

from RL_Framework.infra.elastic.runtime_boundary import read_record, write_record
from RL_Framework.infra.sync import nccl_weight_sync as transport


def capture_lane(engine, revision, parallel):
    if len(engine._native_weight_snapshots) >= 2:
        raise BufferError("two live Hybrid model revisions still have active snapshots")
    engine._synchronize_optimizer_parameters()
    # A loan can finish device initialization after Core has already run Adam.
    # Keep that exact revision on the source device until the existing release.
    extra, tensors, cpu_names = [], {}, []
    for index, chunk in enumerate(engine.model):
        extra.append({})
        for name, value in chunk.state_dict().items():
            if isinstance(value, torch.Tensor):
                qualified = f"{index}/{name}"
                tensors[qualified] = value.detach().clone()
                if value.device.type == "cpu":
                    cpu_names.append(qualified)
            else:
                extra[index][name] = copy.deepcopy(value)
    device = engine._device()
    ready = None
    if torch.device(device).type == "cuda":
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(device))
    if not getattr(engine, "_native_source_id", None):
        engine._native_source_id = uuid.uuid4().hex
    snapshot_id = uuid.uuid4().hex
    uri = f"ehp-nccl://{engine._native_source_id}/{snapshot_id}"
    header = dict(format_version=1, state_kind="weights", snapshot_id=snapshot_id,
                  optimizer_revision=revision, version=int(engine.current_version),
                  parallel_state=parallel, extra=extra, cpu_names=cpu_names)
    engine._native_weight_snapshots[uri] = header, tensors, ready
    return uri


def _request_path(snapshot, owner, lane):
    return Path(f"{snapshot}.{owner}.{lane}.nccl-request")


def _session(request):
    source = request["uri"].split("/")[2]
    owner = request.get("runtime_id") or f"{request['generation']}/{request['launch_owner']}"
    return f"{source}/{request['run_id']}/{owner}/{request['rank']}"


def _spec(engine, request, rank, store):
    return transport.NcclReloadSpec(request["host"], request["port"], 2, rank, engine._device(),
                                    session_id=_session(request), rendezvous_store=store)


def receive_native_snapshot(engine, snapshot_path, target_core_id, lane, uri, manifest):
    if not engine.gradient_only or manifest.get("state_kind") != "weights":
        raise ValueError("native NCCL requires a gradient-only Hybrid")
    host = socket.gethostbyname(socket.gethostname())
    store = getattr(engine, "_native_receive_store", None)
    if store is None:
        store = torch.distributed.TCPStore(host, 0, None, True, timedelta(seconds=300),
                                           wait_for_workers=False, use_libuv=False)
        engine._native_receive_store = store
    physical = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    gpu = physical[local_rank] if physical != [""] else str(local_rank)
    request = dict(uri=uri, rank=lane, target_core_id=target_core_id, host=host, port=store.port,
                   node=os.environ.get("SLURMD_NODENAME") or socket.gethostname(), gpu=gpu,
                   run_id=os.environ["LIBRA_HYBRID_RUN_ID"],
                   generation=int(os.environ["LIBRA_HYBRID_GENERATION"]),
                   launch_owner=os.environ["LIBRA_HYBRID_LAUNCH_OWNER"])
    if runtime_id := getattr(engine, "_native_runtime_id", None):
        request["runtime_id"] = runtime_id
    spec = _spec(engine, request, 1, store)
    request_path = _request_path(snapshot_path, request["launch_owner"], lane)
    write_record(request_path, request)
    comm = transport._communicator(spec)
    header = comm.group.broadcast_obj(None, src=0)
    if (header["uri"] != uri or header["session_id"] != spec.session_id
            or header["optimizer_revision"] != manifest["optimizer_revision"]):
        raise ValueError("native Hybrid transfer has a different lane, generation or revision")
    header.pop("uri")
    header.pop("session_id")
    model = header.pop("extra")
    cpu_names = set(header.pop("cpu_names"))
    for qualified, tensor in transport.receive_weights(spec, communicator=comm):
        index, name = qualified.split("/", 1)
        model[int(index)][name] = tensor.cpu() if qualified in cpu_names else tensor
    receipt = engine.restore_elastic_state(dict(header, model=model))
    # restore_elastic_state synchronizes installed parameters before issuing its ACK.
    receipt.update(lane_snapshot_id=receipt["snapshot_id"], snapshot_id=manifest["snapshot_id"],
                   target_core_id=target_core_id, source_uri=uri, nccl_session=spec.session_id)
    engine._native_receive_pair = spec, comm
    request_path.unlink(missing_ok=True)
    return receipt


def send_lane(engine, target):
    sent = []
    for request in target["requests"]:
        uri = request["uri"]
        captured = engine._native_weight_snapshots.get(uri)
        if captured is None:
            continue  # This Core rank is not the owner of this receiver's source lane.
        header, tensors, ready = captured
        # One receiver-owned port per physical shard. Keep the pair across
        # revisions; replace the old local handle if the process was relaunched.
        route = (request["node"], request["gpu"])
        if not hasattr(engine, "_native_send_pairs"):
            engine._native_send_pairs = {}
        spec, _ = engine._native_send_pairs.get(route, (None, None))
        reused = spec is not None and spec.session_id == _session(request)
        if not reused:
            if spec is not None:
                transport.clear_communicator_cache(keys=[(spec.host, spec.port, 2, 0, str(spec.device), spec.session_id)])
            store = torch.distributed.TCPStore(request["host"], request["port"], None, False,
                                               timedelta(seconds=300), wait_for_workers=False, use_libuv=False)
            spec = _spec(engine, request, 0, store)
        comm = transport._communicator(spec)
        comm.group.broadcast_obj(dict(header, uri=uri, session_id=spec.session_id), src=0)
        if ready is not None:
            torch.cuda.current_stream(spec.device).wait_event(ready)
        transport.send_weights(tensors.items(), spec, communicator=comm)
        engine._native_send_pairs[route] = spec, comm
        sent.append(request["rank"])
    return {"sent_lanes": sent}


def send_gradients(engine, tensors):
    """Hybrid rank 1 sends after Core grants the transfer on the control socket."""
    spec, comm = engine._native_receive_pair
    gradients = ((str(i), grad) for i, grad in enumerate(tensors))
    transport.send_weights(gradients, spec, src=1, communicator=comm)


def receive_gradients(engine, session_id):
    """Resolve the installed Core lane before granting the sender permission to start."""
    for spec, comm in getattr(engine, "_native_send_pairs", {}).values():
        if spec.session_id == session_id:
            return (tensor for _, tensor in transport.receive_weights(spec, src=1, communicator=comm))
    raise ValueError("unknown native Hybrid gradient session")


def _pending_target(executor, replica, *, snapshot=None, handle=None, wait):
    timeout = executor.config.global_resource_planner.elastic_hybrid_join_timeout_s
    deadline = time.monotonic() + timeout if timeout > 0 else None
    while True:
        if handle is not None and handle.done():
            handle.result()
            return None
        meta = next((item for item in executor._hybrid_worker_meta.copy().values()
                     if (item.replica_id or item.worker_id) == replica and item.launch_owner), None)
        if meta is not None:
            path = snapshot or meta.snapshot_path
            rows = [read_record(_request_path(path, meta.launch_owner, rank))
                    for rank in range(meta.replica_world_size)]
            if all(rows):
                lanes = read_record(Path(path))["lanes"][meta.target_core_id]
                for rank, row in enumerate(rows):
                    if (row["rank"] != rank or row["launch_owner"] != meta.launch_owner
                            or row["run_id"] != meta.run_id or row["generation"] != meta.generation
                            or row["target_core_id"] != meta.target_core_id or row["uri"] != lanes[str(rank)]
                            or row["node"].split(".")[0] != meta.host.split(".")[0]
                            or str(row["gpu"]) != str(meta.gpus[rank])):
                        raise ValueError("native Hybrid rendezvous differs from the launched placement or generation")
                return dict(snapshot=path, requests=rows)
        if not wait:
            return None
        if executor._closing.wait(.02) or deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError(f"Hybrid {replica} did not request all native weight lanes")


def _check_sent_lanes(target, receipts):
    expected = sorted(row["rank"] for row in target["requests"])
    sent = sorted(rank for receipt in receipts for rank in receipt["sent_lanes"])
    if sent != expected:
        raise RuntimeError(f"native Hybrid weight transfer sent model lanes {sent}, expected {expected}")


def dispatch_install(executor, replica, *, snapshot=None, handle=None):
    from .core_reconfiguration import dispatch_core_command
    target = _pending_target(executor, replica, snapshot=snapshot, handle=handle, wait=True)
    if target:
        receipts = dispatch_core_command(executor, "send_native_weights", target=target)
        _check_sent_lanes(target, receipts)


def in_step_sender(trainer, loan):
    from .in_step_lending import _collect
    from .in_step_training import _broadcast

    # Some replicas can finish draining and installing before the others.
    # The coordinator polls request files on CPU; only the Core training
    # threads enter the collective and send a ready replica's model lanes.
    sent = set()

    def pending(*, wait):
        joins = loan.starter.result() if wait or loan.starter.done() else loan.joins
        targets = {}
        for replica, handle in joins.items():
            if replica in sent:
                continue
            target = _pending_target(trainer.runtime_elastic_executor, replica, handle=handle, wait=wait)
            if target is not None:
                targets[replica] = target
            elif handle.done():
                handle.result()
                raise RuntimeError(f"Hybrid {replica} finished joining without its native weight send")
        return targets

    def at_boundary(*, wait):
        targets, complete, error = {}, False, None
        if trainer.is_main_process:
            try:
                targets = pending(wait=wait)
                complete = loan.starter.done() and set(loan.starter.result()) <= sent.union(targets)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        targets, complete, error = _broadcast(trainer, (targets, complete, error))
        if error:
            raise RuntimeError(error)
        for replica, target in targets.items():
            try:
                receipt = send_lane(trainer.train_engine, target)
            except Exception as exc:
                receipt = {"error": f"{type(exc).__name__}: {exc}"}
            receipts = _collect(receipt)
            errors = [r["error"] for r in receipts if "error" in r]
            if errors:
                raise RuntimeError(f"Core native weight send failed: {errors}")
            _check_sent_lanes(target, receipts)
            sent.add(replica)
        if complete:
            trainer.train_engine._in_step_native_send = None

    at_boundary.ready = lambda: bool(pending(wait=False))
    return at_boundary

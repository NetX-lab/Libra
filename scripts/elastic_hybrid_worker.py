#!/usr/bin/env python3
"""Executable Elastic Hybrid Worker for a complete DP Replica."""

from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from pathlib import Path

import torch

from RL_Framework.infra.elastic.gradient_ipc import ElasticGradientClient, GradientEndpoint
from RL_Framework.infra.elastic.held_group_protocol import HeldGroupChannel
from RL_Framework.infra.elastic.hybrid_pool import GradientPayload


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--replica-id", default="")
    parser.add_argument("--replica-rank", type=int, default=0)
    parser.add_argument("--replica-world-size", type=int, default=1)
    parser.add_argument("--target-core-id", required=True)
    parser.add_argument("--snapshot-path", required=True)
    parser.add_argument("--gradient-host", required=True)
    parser.add_argument("--gradient-port", type=int, required=True)
    parser.add_argument("--authkey", default="")
    parser.add_argument("--gradient-transport", choices=["decoupled_ring", "tcp", "native_rdma", "nccl"], default="decoupled_ring")
    parser.add_argument("--native-rdma-device", default="auto")
    parser.add_argument("--native-rdma-gid-index", type=int, default=0)
    parser.add_argument("--native-rdma-ib-port", type=int, default=1)
    parser.add_argument("--native-rdma-max-bytes", type=int, default=64 * 1024 * 1024)
    parser.add_argument("--task-dir", default="")
    parser.add_argument("--payload-file", default="")
    parser.add_argument("--poll-interval", type=float, default=0.5)
    parser.add_argument("--idle", action="store_true")
    parser.add_argument("--worker-mode", choices=["transport", "megatron_core"], default="transport")
    parser.add_argument("--config", default="")
    parser.add_argument("--gradient-endpoint-dir", default="")
    parser.add_argument("--initialize-only", action="store_true")
    parser.add_argument("--gradient-only", action="store_true")
    parser.add_argument("--parkable", action="store_true")
    return parser.parse_args(argv)


def _load_payload_file(path: Path, *, worker_id: str, target_core_id: str, args) -> GradientPayload | None:
    data = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(data, dict) and data.get("shutdown"):
        return None
    if isinstance(data, GradientPayload):
        return data
    tensors = data["tensors"] if isinstance(data, dict) else data
    return GradientPayload(
        replica_id=str(data.get("replica_id", args.replica_id or worker_id)) if isinstance(data, dict) else (args.replica_id or worker_id),
        target_core_id=str(data.get("target_core_id", target_core_id)) if isinstance(data, dict) else target_core_id,
        tensors=tuple(t.detach().cpu() for t in tensors),
        zero_placeholder=bool(data.get("zero_placeholder", False)) if isinstance(data, dict) else False,
        replica_rank=int(data.get("replica_rank", args.replica_rank)) if isinstance(data, dict) else args.replica_rank,
        replica_world_size=int(data.get("replica_world_size", args.replica_world_size)) if isinstance(data, dict) else args.replica_world_size,
        step=int(data.get("step", -1)) if isinstance(data, dict) else -1,
        state_version=int(data.get("state_version", -1)) if isinstance(data, dict) else -1,
        membership_epoch=int(data.get("membership_epoch", 0)) if isinstance(data, dict) else 0,
        sample_count=int(data.get("sample_count", 1)) if isinstance(data, dict) else 1,
        global_sample_count=int(data.get("global_sample_count", 0)) if isinstance(data, dict) else 0,
    )


def worker_identity(data=None):
    """Reject a task from another launch before installing or computing."""
    identity = {}
    for field in ("run_id", "generation", "launch_owner"):
        launched = os.environ.get("LIBRA_HYBRID_" + field.upper(), "")
        if not launched:
            continue
        if field == "generation":
            launched = int(launched)
        if isinstance(data, dict) and data.get(field) != launched:
            raise ValueError(f"Hybrid task {field} differs from its launched worker")
        identity[field] = launched
    return identity


def _touch_ready(task_dir: Path, worker_id: str, snapshot_path: str, receipt=None):
    task_dir.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ.get("RANK", "0"))
    ready = task_dir / f"{worker_id}.rank_{rank}.ready"
    contents = f"snapshot={snapshot_path}\npid={os.getpid()}\nrank={rank}\n"
    details = {**(receipt or {}), **worker_identity()}
    contents += "".join(f"{key}={value}\n" for key, value in details.items())
    temporary = ready.with_suffix(f".tmp.{os.getpid()}")
    temporary.write_text(contents, encoding="utf-8")
    temporary.replace(ready)


def _install_state_and_prepare(args, engine, snapshot):
    receipt = engine.load_elastic_state_snapshot(
        snapshot, target_core_id=args.target_core_id, replica_rank=int(os.environ.get("RANK", "0")))
    engine.prepare_elastic_gradient_communication()
    return receipt


def _replica_config(path, width):
    if not path:
        raise ValueError("--config is required for --worker-mode megatron_core")
    from RL_Framework.config import AsyncRLConfig

    config = AsyncRLConfig.from_yaml(path)
    if config.train_backend != "megatron_core":
        raise ValueError("elastic hybrid workers currently require Megatron-Core")
    model_width = (int(getattr(config, "train_tp_size", 1))
                   * int(getattr(config, "train_pp_size", 1))
                   * int(getattr(config, "train_cp_size", 1)))
    expert_width = int(getattr(config, "train_ep_size", 1))
    replica_world = model_width * expert_width
    launched_world = int(os.environ.get("WORLD_SIZE", width or replica_world))
    if launched_world != replica_world:
        raise ValueError(f"Hybrid launch must contain one complete model replica: {launched_world} != {replica_world}")
    # In MCore, EP subdivides the dense-DP dimension. One dense replica uses
    # DP1; a complete expert replica retains its EP workers and expert-DP1.
    config.train_dp_size = expert_width
    config.train_gpus = replica_world
    config.tp_size = int(getattr(config, "train_tp_size", 1))
    return config


def _initialize_megatron_worker(args):
    from RL_Framework.engine.train_factory import create_train_engine

    config = _replica_config(args.config, getattr(args, "replica_world_size", None))
    expert_width = config.train_dp_size
    launched_world = config.train_gpus
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA worker requested but CUDA is unavailable")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    engine = create_train_engine(config)
    if getattr(args, "parkable", False):
        # Logical loan owners change on every borrow. This process keeps its
        # receiver store and NCCL pair until the node controller shuts it down.
        engine._native_runtime_id = os.environ["LIBRA_HYBRID_LAUNCH_OWNER"]
    if getattr(args, "gradient_only", False):
        engine.initialize(max_seq_length=config.max_seq_length, gradient_only=True)
    else:
        engine.initialize(max_seq_length=config.max_seq_length)
    actual = engine.get_parallel_state()
    if int(actual["train_dp"]) != expert_width or int(getattr(engine, "world_size", launched_world)) != launched_world:
        raise RuntimeError("Hybrid factory initialized a different replica topology")
    for key in ("tp", "pp", "cp", "ep"):
        if int(actual[f"train_{key}"]) != int(getattr(config, f"train_{key}_size", 1)):
            raise RuntimeError(f"Hybrid factory changed the requested {key} model parallelism")
    from RL_Framework.engine.logprob_compat import install as install_bounded_logprob
    install_bounded_logprob(engine)
    configure_state_xfer = getattr(engine, "configure_elastic_state_transfer", None)
    if callable(configure_state_xfer):
        planner_cfg = config.global_resource_planner
        configure_state_xfer(
            transport=str(getattr(planner_cfg, "state_transfer_backend", "auto") or "auto"),
            rdma_device=str(args.native_rdma_device or getattr(planner_cfg, "native_rdma_device", "auto")),
            rdma_ib_port=int(args.native_rdma_ib_port),
            rdma_gid_index=int(args.native_rdma_gid_index),
            per_step_async_snapshot=False,
        )
    if args.initialize_only:
        engine.prepare_elastic_gradient_communication()
    else:
        _install_state_and_prepare(args, engine, args.snapshot_path)
    engine.hybrid_lockstep_gradient_sync = bool(getattr(config.global_resource_planner, "hybrid_lockstep_gradient_sync", True))
    engine.elastic_gradients_on_device = getattr(args, "gradient_transport", "tcp") == "nccl"
    return engine


def _endpoint_for_lane(args, engine):
    endpoint_dir = Path(args.gradient_endpoint_dir)
    if not endpoint_dir.exists():
        raise FileNotFoundError(f"gradient endpoint directory is missing: {endpoint_dir}")
    target_dp = int(args.target_core_id.removeprefix("dp"))
    lane = engine.get_elastic_lane_state()
    for path in endpoint_dir.glob("rank_*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        if int(data.get("data_parallel_rank", -1)) == target_dp and all(
            int(data.get(key, -1)) == lane[key]
            for key in ("tensor_parallel_rank", "pipeline_parallel_rank", "context_parallel_rank")
        ):
            return data
    raise RuntimeError(f"no core gradient endpoint matches target={args.target_core_id} lane={lane}")


def _gradient_client(args, endpoint_data):
    endpoint = GradientEndpoint(str(endpoint_data["host"]), int(endpoint_data["port"]), str(endpoint_data.get("authkey", "")))
    if str(endpoint_data.get("backend", args.gradient_transport)) in {"native_rdma", "decoupled_ring"}:
        from RL_Framework.infra.elastic.native_rdma import NativeRDMAConfig, NativeRDMAGradientClient
        return NativeRDMAGradientClient(endpoint, rdma_config=NativeRDMAConfig(device=args.native_rdma_device, gid_index=args.native_rdma_gid_index, ib_port=args.native_rdma_ib_port, max_bytes=args.native_rdma_max_bytes))
    return ElasticGradientClient(endpoint)


def _check_training_task(engine, data):
    """Check the task's policy contract before recomputing its local anchor."""
    objective = getattr(engine, "grpo_objective", "legacy")
    if data.get("grpo_objective", "legacy") != objective:
        raise ValueError("Hybrid task and worker have different GRPO objectives")
    if objective == "decoupled":
        if int(data["state_version"]) != engine.optimizer_revision:
            raise ValueError("Hybrid anchor requires the task's installed optimizer revision")


def _held_groups(engine, group, channel, args):
    sequence = 1
    while group is not None:
        engine.recompute_logprobs(group)
        yield group
        if int(os.environ.get("RANK", "0")) == 0:
            channel.request(sequence)
        group = channel.wait_for_reply(sequence, min(args.poll_interval, .05))
        sequence += 1


def _retire_task(task_path, channel=None):
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
    if int(os.environ.get("RANK", "0")) == 0:
        task_path.rename(task_path.with_suffix(task_path.suffix + ".done"))
        if channel is not None:
            channel.cleanup()
    if torch.distributed.is_initialized():
        torch.distributed.barrier()


def main(args=None):
    if args is None:
        args = parse_args()
    if getattr(args, "gradient_only", False) and args.worker_mode != "megatron_core":
        raise ValueError("--gradient-only requires --worker-mode megatron_core")
    native_gradients = args.gradient_transport == "nccl"
    if native_gradients and (not args.gradient_only or args.payload_file):
        raise ValueError("NCCL gradients require a gradient-only Megatron worker with a native weight session")
    if getattr(args, "parkable", False) and not native_gradients:
        raise ValueError("a parked Hybrid requires bidirectional NCCL")
    snapshot = args.snapshot_path
    if not snapshot.startswith("ehp://") and not Path(snapshot).exists() and not args.initialize_only:
        raise FileNotFoundError(f"snapshot does not exist: {snapshot}")
    engine = _initialize_megatron_worker(args) if args.worker_mode == "megatron_core" else None
    if not getattr(args, "parkable", False):
        return _serve_tasks(args, engine)

    from RL_Framework.infra.elastic.parked_runtime import ParkedStorage, loan_directory
    from RL_Framework.infra.elastic.runtime_boundary import read_record, write_record

    storage = None
    rank = int(os.environ["RANK"])
    try:
        while True:
            identity = worker_identity()
            directory = loan_directory(args.task_dir, identity["launch_owner"])
            command = _serve_tasks(args, engine, directory)
            if command != "park":
                break
            if storage is None:
                storage = ParkedStorage(engine)
            storage.park(engine)
            write_record(directory / f"parked-{rank}.json", dict(**identity, rank=rank, pid=os.getpid()))
            while not (request := read_record(directory / "wake.json")):
                if (directory / "shutdown").exists():
                    return
                time.sleep(.05)
            os.environ.update({"LIBRA_HYBRID_" + key.upper(): str(request[key]) for key in identity})
            args = parse_args(request["worker_argv"])
            storage.wake()
            _install_state_and_prepare(args, engine, args.snapshot_path)
    finally:
        from RL_Framework.infra.sync.nccl_weight_sync import clear_communicator_cache

        engine.close_elastic_communication_domain()
        clear_communicator_cache()
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


def _serve_tasks(args, engine, residency=None):
    snapshot = args.snapshot_path
    native_gradients = args.gradient_transport == "nccl"
    if native_gradients:
        from RL_Framework.infra.elastic.native_nccl import send_gradients
    if args.initialize_only:
        _touch_ready(Path(args.task_dir), args.worker_id, str(snapshot))
        return
    if engine is None:
        if not snapshot.startswith("ehp://"):
            torch.load(snapshot, map_location="cpu", weights_only=False)
    endpoint = GradientEndpoint(args.gradient_host, args.gradient_port, args.authkey)
    if engine is not None:
        client = _gradient_client(args, _endpoint_for_lane(args, engine))
    elif args.gradient_transport in {"native_rdma", "decoupled_ring"}:
        from RL_Framework.infra.elastic.native_rdma import (
            NativeRDMAConfig,
            NativeRDMAGradientClient,
        )

        client = NativeRDMAGradientClient(
            endpoint,
            rdma_config=NativeRDMAConfig(
                device=args.native_rdma_device,
                gid_index=args.native_rdma_gid_index,
                ib_port=args.native_rdma_ib_port,
                max_bytes=args.native_rdma_max_bytes,
            ),
        )
    else:
        client = ElasticGradientClient(endpoint)
    if args.payload_file:
        payload = _load_payload_file(Path(args.payload_file), worker_id=args.worker_id, target_core_id=args.target_core_id, args=args)
        if payload is not None:
            client.send(payload)
        return
    if args.idle and not args.task_dir:
        while True:
            time.sleep(args.poll_interval)
    if not args.task_dir:
        raise ValueError("--task-dir or --payload-file is required")
    task_dir = Path(args.task_dir)
    _touch_ready(task_dir, args.worker_id, str(snapshot), getattr(engine, "_elastic_state_receipt", None))
    while True:
        tasks = sorted(task_dir.glob(f"{args.worker_id}.*.pt"))
        if not tasks:
            if residency is not None:
                if (residency / "shutdown").exists():
                    return
                if (residency / "park").exists():
                    return "park"
            time.sleep(args.poll_interval)
            continue
        for task_path in tasks:
            owns_task = True
            channel = None
            try:
                data = torch.load(task_path, map_location="cpu", weights_only=False)
                if isinstance(data, dict):
                    owns_task = False
                    worker_identity(data)
                    owns_task = True
                if isinstance(data, dict) and data.get("shutdown"):
                    _retire_task(task_path)
                    return
                if engine is not None and isinstance(data, dict) and data.get("install_state"):
                    installed_snapshot = str(data["snapshot_path"])
                    receipt = _install_state_and_prepare(args, engine, installed_snapshot)
                    snapshot = installed_snapshot
                    _touch_ready(task_dir, args.worker_id, snapshot, receipt)
                    _retire_task(task_path)
                    continue
                if engine is not None and isinstance(data, dict) and "trajectories" in data:
                    task_snapshot = str(data.get("snapshot_path", ""))
                    if task_snapshot and task_snapshot != str(snapshot):
                        _install_state_and_prepare(args, engine, task_snapshot)
                        snapshot = task_snapshot
                    _check_training_task(engine, data)
                    group = [dict(row) for row in data.pop("trajectories")]
                    metadata = dict(worker_id=args.replica_id or args.worker_id,
                                    target_core_id=args.target_core_id, step=int(data["step"]),
                                    state_version=int(data["state_version"]),
                                    membership_epoch=int(data["membership_epoch"]),
                                    global_sample_count=int(data.get("global_sample_count", 0)))
                    if data.get("claim_groups"):
                        channel = HeldGroupChannel(task_path, data)
                        groups = _held_groups(engine, group, channel, args)
                        payload = engine.compute_elastic_grouped_gradient_payload(groups, **metadata)
                    else:
                        engine.recompute_logprobs(group)
                        payload = engine.compute_elastic_gradient_payload(group, **metadata)
                else:
                    payload = _load_payload_file(task_path, worker_id=args.worker_id, target_core_id=args.target_core_id, args=args)
                if payload is not None:
                    gradient_only = getattr(engine, "gradient_only", False)
                    expect_update = engine is not None and (gradient_only or getattr(engine, "hybrid_lockstep_gradient_sync", True))
                    if native_gradients:
                        update = client.send(
                            payload, expect_update=expect_update,
                            nccl_session=engine._elastic_state_receipt["nccl_session"],
                            send_nccl=lambda tensors: send_gradients(engine, tensors),
                        )
                    else:
                        update = client.send(payload, expect_update=expect_update)
                    if expect_update:
                        expected_revision = payload.state_version if gradient_only else payload.state_version + 1
                        if (update is None or update.replica_id != payload.replica_id
                                or update.step != payload.step or update.membership_epoch != payload.membership_epoch
                                or update.state_version != expected_revision):
                            raise RuntimeError("missing or mismatched Core gradient acknowledgement")
                        if gradient_only:
                            if update.tensors:
                                raise RuntimeError("gradient-only delivery cannot return optimizer gradients")
                        else:
                            engine.apply_elastic_gradient_update(update.tensors, state_version=update.state_version)
                _retire_task(task_path, channel)
            except Exception:
                if not owns_task:
                    # A cancelled launch must never rename a replacement launch's input.
                    raise
                # Only the lane that retires the input writes the diagnostic.
                try:
                    task_path.rename(task_path.with_suffix(task_path.suffix + ".failed"))
                except OSError:
                    pass
                else:
                    try:
                        task_path.with_suffix(task_path.suffix + ".error").write_text(
                            traceback.format_exc(), encoding="utf-8")
                    except Exception:
                        pass
                # torchrun reports the original failure and stops the other lanes.
                raise


if __name__ == "__main__":
    main()

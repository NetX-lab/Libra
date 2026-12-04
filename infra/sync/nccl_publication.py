"""Prepare, send and verify one installation on the actual rollout targets."""

from concurrent.futures import CancelledError
import json
import os
from pathlib import Path
import socket
import time
import uuid

import torch

from RL_Framework.infra.sync.collective_export import stream_export_with_consensus
from RL_Framework.infra.sync.publication_intent import decide_publication_intent, read_publication_intent
from RL_Framework.infra.sync.publication_session import (
    prepare_nccl_session, publication_inventory, publication_targets, verify_nccl_publication,
)


def _optimizer_revision(owner):
    revision = owner.train_engine.optimizer_revision
    if type(revision) is not int or revision < 0:
        raise ValueError("Publication requires the current optimizer revision")
    return revision


class NcclPublication:
    def __init__(self, owner, version, *, instance_ids=None, read_state=None, staged=False):
        self.owner = owner
        self.version = version
        self.instance_ids = instance_ids
        config = owner.config
        self.directory = Path(config.rollout_weight_sync_control_dir).resolve()
        self.timeout_s = float(getattr(config, "rollout_weight_sync_timeout_s", 1200.0))
        self.poll_s = float(getattr(config, "rollout_weight_sync_poll_interval_s", .05))
        self.targets = (publication_inventory(owner)["targets"] if instance_ids is None else
                        publication_targets(config, instance_ids=instance_ids))
        offsets, next_rank = {}, 0
        for target in self.targets:
            offsets[target["instance_id"]] = next_rank
            next_rank += target["tp_size"]
        self.offsets = offsets
        self.request = None
        if not offsets:
            return
        session, self.previous = prepare_nccl_session(owner, self.targets, offsets, read_state=read_state)
        self.request = dict(
            mode="nccl", version=int(version), snapshot_id=uuid.uuid4().hex,
            optimizer_revision=None if staged else _optimizer_revision(owner),
            nccl_host=str(getattr(config, "rollout_nccl_host", "") or "")
                or os.environ.get("MASTER_ADDR", "") or socket.gethostbyname(socket.gethostname()),
            nccl_port=int(getattr(config, "rollout_nccl_port", 29620)),
            nccl_world_size=1 + next_rank, nccl_rank_offsets=offsets,
            nccl_chunk_bytes=int(getattr(config, "rollout_nccl_chunk_mb", 256)) * 1024**2,
            reload_strategy=str(getattr(config, "rollout_weight_reload_strategy", "parallel")),
            created_at=time.time(), **session,
        )
        if staged:
            self.pending_drain = set(offsets)
            self.request.update(staged=True, drain_timeout_s=self.timeout_s, expected_service_generations={
                name: identity[1] for name, identity in self.previous.items()
            })
        self.snapshot = self.request["snapshot_id"]
        self.pending = set(offsets)
        self.records = {}
        self.keepalive = []
        self.sent_at = None
        self.transferred_bytes = 0
        self.deadline = self._deadline()
        self.directory.mkdir(parents=True, exist_ok=True)
        for name in offsets:
            for prefix in ("ack", "error"):
                (self.directory / f"{prefix}_{name}_{version}.json").unlink(missing_ok=True)
        owner._write_json_atomic(self.directory / "reload_request.json", self.request)

    def _deadline(self):
        return time.monotonic() + self.timeout_s if self.timeout_s > 0 else float("inf")

    def _read_json(self, name):
        try:
            return json.loads((self.directory / name).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}

    def _check_error(self, name):
        error = self._read_json(f"error_{name}_{self.version}.json")
        if (error.get("snapshot_id") == self.snapshot
                and error.get("optimizer_revision") == self.request["optimizer_revision"]
                and error.get("instance_id") == name):
            raise RuntimeError(f"{name}: {error['error']}")

    def wait_for(self, check, stop):
        while not stop.is_set():
            if result := check():
                return result
            stop.wait(self.poll_s)
        raise CancelledError("Rollout publication stopped")

    def drained(self):
        """Confirm every target has drained this request before a collective send."""
        for name in self.offsets:
            self._check_error(name)
            if name not in self.pending_drain:
                continue
            marker = self._read_json(f"drained_{name}_{self.snapshot}.json")
            if not marker:
                continue
            identity, generation = self.previous[name]
            if (marker.get("snapshot_id"), marker.get("server_instance_id"),
                    marker.get("server_generation")) != (self.snapshot, identity, generation):
                raise RuntimeError(f"Drained marker refers to a different transaction or service: {name}")
            self.pending_drain.remove(name)
        intent = read_publication_intent(self.directory, self.snapshot)
        if intent is not None and intent["optimizer_revision"] is None:
            raise CancelledError("Rollout publication drain was cancelled")
        if self.pending_drain and time.monotonic() >= self.deadline:
            raise TimeoutError(f"Timed out waiting for publication drain: {sorted(self.pending_drain)}")
        return not self.pending_drain

    def cancel_drain(self):
        intent = decide_publication_intent(self.directory, self.snapshot, optimizer_revision=None)
        if intent["optimizer_revision"] is not None:
            raise RuntimeError("Cannot cancel a committed rollout publication send")
        self.deadline = self._deadline()

    def cancelled(self):
        waiting = [name for name in self.offsets
                   if not (self.directory / f"cancelled_{name}_{self.snapshot}").exists()]
        if waiting and time.monotonic() >= self.deadline:
            raise TimeoutError(f"Timed out cancelling publication drain: {waiting}")
        return not waiting

    def begin_send(self):
        if self.request.get("staged"):
            if not self.drained():
                raise RuntimeError("Cannot send before all rollout targets are drained")
            revision = _optimizer_revision(self.owner)
            intent = decide_publication_intent(self.directory, self.snapshot, optimizer_revision=revision)
            if intent["optimizer_revision"] is None:
                raise CancelledError("Rollout publication drain was cancelled")
            if intent["optimizer_revision"] != revision:
                raise RuntimeError("Rollout publication send already committed a different optimizer revision")
            self.request["optimizer_revision"] = revision
        self.sent_at = time.monotonic()
        return self.request

    def poll_installation(self):
        for name in tuple(self.pending):
            self._check_error(name)
            record = self._read_json(f"ack_{name}_{self.version}.json")
            if record.get("snapshot_id") == self.snapshot:
                self.records[name] = record
                self.pending.remove(name)
        if self.pending:
            if time.monotonic() >= self.deadline:
                raise TimeoutError(f"Timed out waiting for NCCL reload: {sorted(self.pending)}")
            return None
        request = self.request
        rows = verify_nccl_publication(request, self.targets, self.previous, read_ack=self.records.__getitem__)
        receipt = dict(version=self.version, snapshot_id=self.snapshot, optimizer_revision=request["optimizer_revision"],
            targets=self.targets, target_ids=list(self.offsets), acknowledgements=rows, transport="nccl",
            **{key: request[key] for key in ("expected_service_instance_ids", "nccl_session_id",
                                            "nccl_rank_offsets", "nccl_world_size")})
        if self.instance_ids is None:
            self.owner._record_rollout_weight_version(target_version=self.version,
                checkpoint_path="", instance_ids=list(self.offsets))
        print(f"Direct NCCL rollout refresh complete: version={self.version}, "
              f"world_size={request['nccl_world_size']}, model_bytes={self.transferred_bytes}, "
              f"fanout_bytes={self.transferred_bytes * (request['nccl_world_size'] - 1)}, "
              f"seconds={time.monotonic() - self.sent_at:.3f}", flush=True)
        return receipt

    def sent(self):
        self.deadline = self._deadline()


def send_publication(owner, request, publication):
    """All Core lanes export the same parameters at this group boundary."""
    from RL_Framework.infra.sync.nccl_weight_sync import NcclReloadSpec, send_weights

    def record_tensor(_name, size_bytes):
        publication.transferred_bytes += size_bytes

    def send_export(weights):
        send_weights(weights, NcclReloadSpec(
            host=request["nccl_host"], port=request["nccl_port"], world_size=request["nccl_world_size"],
            rank=0, device=torch.cuda.current_device(),
            timeout_s=float(getattr(owner.config, "rollout_weight_sync_timeout_s", 1200.0)),
            chunk_bytes=request["nccl_chunk_bytes"], session_id=request["nccl_session_id"],
            rate_limit_gbps=float(getattr(owner.config, "rollout_nccl_rate_limit_gbps", 0.0))),
            on_tensor=record_tensor, keepalive=publication.keepalive)

    def export():
        if _optimizer_revision(owner) != request["optimizer_revision"]:
            raise RuntimeError("Optimizer revision changed before rollout weight export")
        return owner.train_engine.stream_rollout_weights()

    stream_export_with_consensus(export,
        is_sender=owner.is_main_process, send=send_export, group=getattr(owner, "control", None))
    if owner.is_main_process:
        publication.sent()

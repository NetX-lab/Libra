"""Refresh only the native train weights that a held, gradient-only replica needs."""

from pathlib import Path
import uuid

from RL_Framework.infra.elastic.readiness import read_ready_receipts, snapshot_contract


def gradient_only_workers(config):
    planner = getattr(config, "global_resource_planner", None)
    return getattr(planner, "tp4_waterlevel_enabled", False)


def pending_install(meta):
    task = getattr(meta, "weight_install_task", None)
    if not task:
        return False
    if Path(task + ".failed").exists():
        raise RuntimeError(f"Hybrid weight installation failed: {task}")
    return not (Path(task + ".done").exists() or Path(task + ".cancelled").exists())


def owned_receipt(task_dir, worker_id, width, contract, meta):
    receipt = read_ready_receipts(task_dir, worker_id, width, contract)
    if receipt and getattr(meta, "launch_owner", ""):
        for lane in receipt["rank_receipts"]:
            if any(str(lane.get(key, "")) != str(getattr(meta, key))
                   for key in ("run_id", "generation", "launch_owner")):
                return None
    return receipt


def held_processes(executor):
    pool = getattr(executor, "elastic_pool", None)
    if pool is None or not executor._hybrid_worker_meta:
        return {}
    members = pool.membership_snapshot()
    by_replica = {}
    for meta in executor._hybrid_worker_meta.copy().values():
        identity = meta.replica_id or meta.worker_id
        if members.get(identity, {}).get("role") == "hybrid_training":
            by_replica.setdefault(identity, meta)
    return by_replica


def needs_refresh(executor, meta):
    revision = int(executor.train_engine.optimizer_revision)
    contract = getattr(meta, "weight_contract", None) or {}
    return contract.get("optimizer_revision") != revision and not pending_install(meta)


def queue_weight_install(executor, identity, meta, revision, snapshot):
    import torch

    directory = Path(executor.config.global_resource_planner.hybrid_worker_task_dir)
    contract = snapshot_contract(snapshot, state_version=revision, target_core_id=meta.target_core_id)
    task = directory / f"{identity}.install_{uuid.uuid4().hex}.pt"
    temporary = task.with_suffix(".tmp")
    torch.save({"install_state": True, "snapshot_path": snapshot,
                **executor.hybrid_task_identity(identity)}, temporary)
    temporary.replace(task)
    meta.weight_install_task = str(task)
    meta.weight_contract = contract
    meta.snapshot_path = snapshot


def refresh_held_weights(executor):
    """Queue this Core revision for each retained Hybrid at the POST boundary."""
    from .native_nccl import dispatch_install

    with executor._lifecycle_lock:
        pending = [(identity, meta) for identity, meta in held_processes(executor).items()
                   if needs_refresh(executor, meta)]
        if not pending:
            return
        revision = int(executor.train_engine.optimizer_revision)
        if revision not in executor._snapshot_manifests and len(executor._snapshot_manifests) >= 2:
            return
        snapshot = executor._capture_core_snapshot()
        for identity, meta in pending:
            queue_weight_install(executor, identity, meta, revision, snapshot)
    for identity, _ in pending:
        dispatch_install(executor, identity, snapshot=snapshot)


def ready_held_workers(executor, ids, revision):
    directory = Path(executor.config.global_resource_planner.hybrid_worker_task_dir)
    held = held_processes(executor)
    eligible = []
    for identity in ids:
        meta = held.get(identity)
        contract = getattr(meta, "weight_contract", None)
        if (contract and contract["optimizer_revision"] == revision
                and owned_receipt(directory, identity, meta.replica_world_size, contract, meta)):
            eligible.append(identity)
    if any(identity in getattr(executor, "_pending_hybrid_joins", ()) for identity in eligible):
        # The pool can activate mid-batch. The worker verifies this membership
        # record before accepting the first task of the new generation.
        executor._publish_hybrid_membership()
    return eligible

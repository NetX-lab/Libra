"""Grant streamed GRPO groups to idle Core and Hybrid replicas at a fixed revision."""

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import os
import pickle
from pathlib import Path
from queue import Queue
from threading import Event
from time import monotonic

import torch.distributed as dist

from .in_step_training import _verify_lanes
from . import weight_refresh


class CoreClaims:
    """One request and one answer per DP replica, shared by its model lanes."""

    def __init__(self, trainer, step):
        self.engine = trainer.train_engine
        self.distributed = dist.is_available() and dist.is_initialized()
        self.leader = not self.distributed or self.engine.is_batch_source()
        self.core = f"dp{self.engine.get_data_parallel_rank() if self.distributed else 0}"
        self.cores = [f"dp{i}" for i in range(
            self.engine.get_data_parallel_world_size() if self.distributed else 1)]
        self.has_model_lanes = self.distributed and dist.get_world_size() > len(self.cores)
        self.sequence = 0
        seconds = float(os.environ.get("ROLLOUT_RANK_READY_TIMEOUT", "86400"))
        self.timeout = timedelta(seconds=max(0., seconds))
        self.local = self.core if trainer.is_main_process else None
        self.local_request = Event()
        self.local_answer = Queue()
        self.local_failure = None
        self.next_answer = dict.fromkeys(self.cores, 0)
        if self.distributed:
            self.store = dist.PrefixStore(f"waterlevel/{step}/", dist.distributed_c10d._get_default_store())

    def fail(self, error):
        message = f"{self.core}: {type(error).__name__}: {error}"
        if self.distributed:
            self.store.set("failed", message)
        else:
            self.local_failure = message

    def check_failure(self):
        if self.distributed and self.store.check(["failed"]):
            raise RuntimeError(self.store.get("failed").decode())
        if self.local_failure:
            raise RuntimeError(self.local_failure)

    def waiting(self, core):
        if core == self.local:
            return self.local_request.is_set()
        return self.store.check([core + "/request"])

    def answer(self, core, message):
        if core == self.local:
            self.local_request.clear()
            self.local_answer.put(message)
            return
        key = f"{core}/answer/{self.next_answer[core]}"
        self.next_answer[core] += 1
        self.store.delete_key(core + "/request")
        self.store.set(key, pickle.dumps(message, protocol=pickle.HIGHEST_PROTOCOL))

    def request(self):
        if self.core == self.local:
            self.local_request.set()
        elif self.leader:
            self.store.set(self.core + "/request", b"1")

    def take(self):
        message = None
        if self.core == self.local:
            message = self.local_answer.get()
        elif self.leader:
            key = f"{self.core}/answer/{self.sequence}"
            self.store.wait([key], self.timeout)
            message = pickle.loads(self.store.get(key))
            self.store.delete_key(key)
        if self.has_model_lanes:
            # Rollout can outlast the NCCL group timeout. Only enter the
            # within-replica broadcast once its leader has the next command.
            key = f"{self.core}/lanes/{self.sequence}"
            if self.leader:
                self.store.set(key, b"1")
            else:
                self.store.wait([key], self.timeout)
            message = self.engine.distribute_trajectories(message)
        self.sequence += 1
        return message

    def finish(self):
        # A synchronous NCCL API may return to the sender's CPU as soon as
        # its work has been enqueued. Retain wakeups until all model lanes
        # have registered their final assignment at the global boundary.
        if self.leader and self.has_model_lanes:
            for sequence in range(self.sequence):
                self.store.delete_key(f"{self.core}/lanes/{sequence}")


def held_core_groups(trainer, step, batch, held_ids, fill, loan, evidence):
    """Serve Core and Hybrid requests while other replicas compute their last grant."""

    engine = trainer.train_engine
    main = trainer.is_main_process
    claims = CoreClaims(trainer, step)
    count = trainer.config.batch_size
    group_size = trainer.config.n_samples
    core_ids = {core: [] for core in claims.cores}
    hybrid_ids, channels = {}, {}
    resumed, stop = Event(), Event()
    pending = {}
    executor = trainer.runtime_elastic_executor
    loan.stream_times = dict(group_supply_wait_s=0., prior_publication_wait_s=0., prior_publication_export_s=0.)

    def serve():
        try:
            while not stop.is_set():
                claims.check_failure()
                event = trainer._poll_stream_publication()
                sender = getattr(engine, "_in_step_native_send", None)
                needs_boundary = (event is not None or
                                  loan.boundary_due() or
                                  (sender is not None and sender.ready()))
                finished = len(batch) == count and not pending
                if needs_boundary or finished:
                    # Stop new Core grants while outstanding backwards finish.
                    # No training collective runs on this coordinator thread.
                    if finished and not needs_boundary and getattr(trainer, "_stream_publication_active", False):
                        stop.wait(.01)
                        continue
                    while not all(claims.waiting(core) for core in claims.cores):
                        if stop.wait(.01):
                            return
                    claims.check_failure()
                    if not needs_boundary:
                        for core in claims.cores:
                            claims.answer(core, ("finish", (core_ids, hybrid_ids)))
                        return
                    resumed.clear()
                    for core in claims.cores:
                        claims.answer(core, ("boundary", event))
                    while not resumed.wait(.02):
                        if stop.is_set():
                            return
                    continue

                if len(batch) < count:
                    fill(pending)
                if not pending:
                    stop.wait(.01)
                    continue
                eligible = list(channels)
                held_pending = set(held_ids).difference(channels)
                if held_pending:
                    eligible.extend(weight_refresh.ready_held_workers(executor, sorted(held_pending), engine.optimizer_revision))
                if loan.started and "held_from_step" not in loan.receipt and len(channels) < loan.replicas:
                    eligible.extend(executor.ready_in_step_hybrids(step))
                if eligible and "ready_monotonic" not in loan.receipt:
                    loan.receipt.update(ready_monotonic=monotonic(), remaining_group_count_at_ready=len(pending))

                candidates = [core for core in claims.cores if claims.waiting(core)]
                for worker in dict.fromkeys(eligible):
                    channel = channels.get(worker)
                    if channel is None:
                        candidates.append(worker)
                    else:
                        if any(Path(str(channel.task_path) + suffix).exists()
                               for suffix in (".error", ".failed", ".cancelled")):
                            raise RuntimeError(f"Hybrid task failed: {channel.task_path}")
                        if channel.requested(len(hybrid_ids[worker])):
                            candidates.append(worker)
                # Among replicas currently requesting, prefer the least served.
                # A busy replica cannot reserve future work.
                candidates.sort(key=lambda worker: len(core_ids.get(worker, hybrid_ids.get(worker, ()))))
                if candidates:
                    claims.check_failure()
                for worker in candidates:
                    if not pending:
                        break
                    identity = next(iter(pending))
                    group = pending.pop(identity)
                    if worker in core_ids:
                        core_ids[worker].append(identity)
                        claims.answer(worker, ("group", group))
                    else:
                        owned = hybrid_ids.setdefault(worker, [])
                        sequence = len(owned)
                        owned.append(identity)
                        if sequence:
                            channels[worker].reply(sequence, group)
                        else:
                            trainer._pending_hybrid_training_batches = {worker: group}
                            channels[worker] = trainer._dispatch_hybrid_training_batches(step, claim_groups=True)[worker]
                if not pending or not candidates:
                    stop.wait(.01)
        except Exception as exc:
            # Publish each replica's next answer even if it is still running.
            # Numbering preserves an earlier, unread grant and the terminal
            # answer survives the coordinator's return on the main rank.
            for core in claims.cores:
                claims.answer(core, ("error", f"{type(exc).__name__}: {exc}"))

    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="group-claims") if main else None
    claims.request()
    if pool is not None:
        worker = pool.submit(serve)
    try:
        started = False
        while True:
            wait_started = monotonic()
            action, value = claims.take()
            elapsed = monotonic() - wait_started
            if action == "error":
                raise RuntimeError(f"Streamed update {step} could not progress: {value}")
            if action == "group":
                loan.stream_times["group_supply_wait_s"] += elapsed
                if not started:
                    trainer._trace_train_phase(step, "grpo_update_start")
                    started = True
                try:
                    yield value
                except Exception as error:
                    # An independent Core may fail while others are still
                    # computing. All replicas must leave before gradient reduce.
                    claims.fail(error)
            elif action == "boundary":
                if value is not None:
                    loan.stream_times["prior_publication_wait_s"] += elapsed
                    export_started = monotonic()
                    trainer._apply_stream_publication(value)
                    if value[0] == "send":
                        loan.stream_times["prior_publication_export_s"] += monotonic() - export_started
                loan.progress()
                resumed.set()
            else:
                core_ids, hybrid_ids = value
                break
            claims.request()

        loan.finish()
        counts = {worker: len(ids) * group_size for worker, ids in hybrid_ids.items()}

        def register():
            local = []
            if counts:
                trainer._refresh_nonblocking_elastic_membership()
                domain = engine.elastic_gradient_domain
                local = sorted(set(counts).intersection(domain.active_hybrid_ids_for_core(claims.core)))
                registered = {worker for core in core_ids for worker in domain.active_hybrid_ids_for_core(core)}
                if not counts.keys() <= registered:
                    raise RuntimeError("Hybrid left before its gradients could be registered")
            engine.set_elastic_batch_partition(len(core_ids[claims.core]) * group_size, count, counts)
            engine.set_elastic_training_step(step, local)

        _verify_lanes(trainer, register)
        claims.finish()

        def close_tasks():
            if main:
                for replica, channel in channels.items():
                    channel.reply(len(hybrid_ids[replica]), None)
        _verify_lanes(trainer, close_tasks)
        if main:
            evidence.update(core_group_ids=[group for ids in core_ids.values() for group in ids],
                            core_group_ids_by_replica=core_ids, hybrid_group_ids=hybrid_ids)
    finally:
        stop.set()
        resumed.set()
        if pool is not None:
            pool.shutdown()
            worker.result()

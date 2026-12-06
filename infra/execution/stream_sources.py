"""Forward completed groups from each Core data source to the step's claim queue."""

import io
import threading
import time

import torch


class StreamSources:
    def __init__(self, store, source_quotas):
        self.store = store
        self.sequences = {rank: 0 for rank, quota in enumerate(source_quotas) if rank and quota}
        self.local_quota = source_quotas[0]
        self.stop = threading.Event()
        self.thread = None

    def forward(self, rank, dispatcher, revision, quota, selected):
        def produce():
            sequence = 0
            try:
                while len(selected) < quota and not self.stop.is_set():
                    rows = dispatcher.collect_ready_groups(revision, wait_s=.1)
                    if rows:
                        selected.extend(rows)
                        payload = io.BytesIO()
                        torch.save((rows, len(selected) == quota), payload)
                        self.store.set(f"{rank}/{sequence}", payload.getvalue())
                        sequence += 1
            except Exception as exc:
                self.store.set("error", f"source {rank}: {type(exc).__name__}: {exc}")

        self.thread = threading.Thread(target=produce, name=f"stream-source-{rank}", daemon=True)
        self.thread.start()

    def collect(self, dispatcher, revision, selected, wait_s):
        deadline = time.monotonic() + wait_s
        while True:
            ready = []
            if len(selected) < self.local_quota:
                ready = dispatcher.collect_ready_groups(revision, wait_s=0.)
                selected.extend(ready)
            if self.sequences and self.store.check(["error"]):
                raise RuntimeError(self.store.get("error").decode())
            for rank, sequence in list(self.sequences.items()):
                key = f"{rank}/{sequence}"
                if self.store.check([key]):
                    payload = self.store.get(key)
                    rows, finished = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=False)
                    ready.extend(rows)
                    self.store.delete_key(key)
                    if finished:
                        del self.sequences[rank]
                    else:
                        self.sequences[rank] += 1
            if ready or time.monotonic() >= deadline:
                return ready
            time.sleep(min(.02, max(0., deadline - time.monotonic())))

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join()

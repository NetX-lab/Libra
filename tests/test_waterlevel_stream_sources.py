import threading

import torch

from RL_Framework.infra.execution.stream_sources import StreamSources


def test_ready_groups_from_fast_source_leave_room_for_slow_source():
    store = torch.distributed.HashStore()
    sources = StreamSources(store, [1, 1, 0])
    release = threading.Event()

    class Dispatcher:
        def __init__(self, rank):
            self.ready = [[{"grpo_group_id": f"dp{rank}:epoch0:sample0", "value": torch.tensor(rank)}]]

        def collect_ready_groups(self, revision, *, wait_s):
            return self.ready.pop(0) if self.ready else []

    class Slow(Dispatcher):
        def collect_ready_groups(self, revision, *, wait_s):
            if release.wait(wait_s):
                return super().collect_ready_groups(revision, wait_s=wait_s)
            return []

    first, second = [], []
    local = Dispatcher(0)
    sources.forward(1, Slow(1), 0, 1, second)
    try:
        early = sources.collect(local, 0, first, 0)
        assert [row["grpo_group_id"] for row in early] == ["dp0:epoch0:sample0"]
        release.set()
        late = sources.collect(local, 0, first, 2.)
        assert [row["grpo_group_id"] for row in late] == ["dp1:epoch0:sample0"]
        assert [row["value"].item() for row in first + second] == [0, 1]
        assert not sources.sequences
        assert sources.collect(local, 0, first, 0) == []
    finally:
        sources.close()

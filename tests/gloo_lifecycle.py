"""Gloo lifetime for multi-process CPU tests with object collectives."""

from contextlib import contextmanager
from unittest.mock import patch

import torch.distributed as dist
from torch.distributed import distributed_c10d


@contextmanager
def gloo_process_group(**kwargs):
    dist.init_process_group("gloo", **kwargs)
    all_gather = distributed_c10d.all_gather
    tensors = []

    def gather(outputs, tensor, *args, **options):
        # Gloo can release its last tensor on a worker thread that needs the
        # GIL while destroy_process_group joins it. Keep Python references
        # until the group has finished shutting down.
        tensors.extend(outputs)
        tensors.append(tensor)
        return all_gather(outputs, tensor, *args, **options)

    with patch.object(distributed_c10d, "all_gather", gather):
        try:
            yield
        finally:
            dist.destroy_process_group()

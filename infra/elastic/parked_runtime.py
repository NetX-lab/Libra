"""Physical Hybrid residency between loans on the same rollout node."""

import gc
from pathlib import Path

def loan_directory(task_dir, launch_owner):
    return Path(task_dir) / f".hybrid-residency-{launch_owner}"


class ParkedStorage:
    """Release the allocations behind Megatron parameter and DDP gradient views."""

    def __init__(self, engine):
        self.stores = {}
        kinds = set()
        for chunk in engine.model:
            if any(getattr(chunk.config, key, False) for key in ("enable_cuda_graph", "external_cuda_graph")):
                raise ValueError("parking Megatron parameter storage requires eager execution")
            for param in chunk.parameters():
                for kind, tensor in (("parameter", param), ("gradient", getattr(param, "main_grad", None))):
                    if tensor is None or not tensor.is_cuda:
                        continue
                    storage = tensor.untyped_storage()
                    # DDP bucket slices can reference the same underlying allocation.
                    if storage._cdata in self.stores:
                        continue
                    if not storage.resizable():
                        raise RuntimeError(f"cannot park non-resizable {kind} storage")
                    size = storage.nbytes()
                    self.stores[storage._cdata] = storage, size
                    kinds.add(kind)
        if kinds != {"parameter", "gradient"}:
            raise RuntimeError(f"missing Megatron parameter or DDP gradient storage: {kinds}")

    def park(self, engine):
        import torch

        engine._elastic_state_receipt = None
        torch.cuda.synchronize()
        for storage, _ in self.stores.values():
            storage.resize_(0)
        engine._parallel_state().get_global_memory_buffer().buffer.clear()
        # Megatron 0.14 caches RoPE tensors for the last 32 sequence lengths.
        # Even a small live tensor can keep a split CUDA allocator segment.
        for chunk in engine.model:
            while hasattr(chunk, "module"):
                chunk = chunk.module
            rotary = getattr(chunk, "rotary_pos_emb", None)
            clear = getattr(getattr(rotary, "forward", None), "cache_clear", None)
            if clear is not None:
                clear()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    def wake(self):
        # Strict snapshot restore fills all parameters before readiness. Backward
        # starts by zeroing the DDP gradient buffers, including their padding.
        for storage, size in self.stores.values():
            storage.resize_(size)

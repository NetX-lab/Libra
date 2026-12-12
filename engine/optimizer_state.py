"""Strict native MCore optimizer metadata restoration for fixed-topology EHP."""

from contextlib import contextmanager

import torch


@contextmanager
def optimizer_state_load_context(optimizer):
    """Preserve native metadata's Torch Adam step during MCore tensor loads.

    MCore 0.14's model-space loader deliberately excludes ``step`` from tensor
    state, but its low-level setter iterates every Torch Adam state key. Supply
    the step already loaded from common metadata to that setter only. Other
    missing master/moment tensors still fail through the native strict copy.
    This temporary instance adapter never edits installed MCore dependencies.
    """
    parts = getattr(optimizer, "chained_optimizers", (optimizer,))
    restores = []
    absent = object()
    completed = False
    try:
        for part in parts:
            inner = getattr(part, "optimizer", None)
            native = getattr(part, "_set_main_param_and_optimizer_states", None)
            if not isinstance(inner, (torch.optim.Adam, torch.optim.AdamW)) or not callable(native):
                continue
            name = "_set_main_param_and_optimizer_states"
            previous = vars(part).get(name, absent)

            def copy_with_metadata_step(model_param, tensors, *, part=part, inner=inner, native=native):
                group, order = part.model_param_group_index_map[model_param]
                main_param = inner.param_groups[group]["params"][order]
                step = inner.state[main_param].get("step")
                if "step" not in tensors and step is not None:
                    tensors = dict(tensors, step=step)
                return native(model_param, tensors)

            setattr(part, name, copy_with_metadata_step)
            restores.append((part, name, previous))
        yield
        completed = True
    finally:
        for part, name, previous in reversed(restores):
            if previous is absent:
                delattr(part, name)
            else:
                setattr(part, name, previous)
            # Native MCore's Torch fallback assigns one shared scalar tensor
            # to every Adam parameter during metadata loading. Torch Adam
            # increments each parameter's step in-place; shared references
            # would advance it once per parameter and change the next update.
            if completed:
                for state in part.optimizer.state.values():
                    step = state.get("step")
                    if isinstance(step, torch.Tensor):
                        state["step"] = step.detach().clone()


def optimizer_has_initialized_state(optimizer) -> bool:
    """Return True if all underlying Torch Adam/AdamW sub-optimizers have step/moment state."""
    if optimizer is None:
        return False
    parts = getattr(optimizer, "chained_optimizers", (optimizer,))
    saw_inner = False
    for part in parts:
        inner = getattr(part, "optimizer", None)
        if isinstance(inner, (torch.optim.Adam, torch.optim.AdamW)):
            saw_inner = True
            if len(inner.state) == 0:
                return False
    return saw_inner or optimizer is not None


@contextmanager
def optimizer_sharded_template_context(optimizer, *, default_step: int = 1):
    """Allow MCore 0.14 ``sharded_state_dict(..., is_loading=True)`` on a fresh Torch Adam optimizer.

    Without Apex/TE, ``DistributedOptimizer.state_dict()`` asserts ``len(steps) == 1`` across
    ``self.optimizer.state.values()``, which is empty on a newly constructed optimizer before
    its first ``step()``, yet ``load_state_dict()`` requires ``len(self.optimizer.state) == 0``
    to allocate empty ``exp_avg`` / ``exp_avg_sq`` shards. Supplying a temporary metadata
    ``state_dict`` when ``inner.state`` is empty satisfies both contracts without mutating
    ``inner.state`` before ``load_state_dict`` runs.
    """
    if optimizer is None:
        yield
        return
    parts = getattr(optimizer, "chained_optimizers", (optimizer,))
    restores = []
    absent = object()
    step_value = float(max(1, int(default_step)))
    try:
        for part in parts:
            inner = getattr(part, "optimizer", None)
            native_sd = getattr(part, "state_dict", None)
            if not isinstance(inner, (torch.optim.Adam, torch.optim.AdamW)) or not callable(native_sd):
                continue
            name = "state_dict"
            previous = vars(part).get(name, absent)

            def template_state_dict(*, part=part, inner=inner, native_sd=native_sd):
                if len(inner.state) > 0:
                    return native_sd()
                inner_sd = inner.state_dict()
                sd = {"optimizer": {k: v for k, v in inner_sd.items() if k != "state"}}
                for pg in sd["optimizer"]["param_groups"]:
                    pg.pop("params", None)
                    pg["step"] = step_value
                grad_scaler = getattr(part, "grad_scaler", None)
                if grad_scaler is not None:
                    sd["grad_scaler"] = grad_scaler.state_dict()
                return sd

            setattr(part, name, template_state_dict)
            restores.append((part, name, previous))
        yield
    finally:
        for part, name, previous in reversed(restores):
            if previous is absent:
                delattr(part, name)
            else:
                setattr(part, name, previous)


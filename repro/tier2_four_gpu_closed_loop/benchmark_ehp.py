#!/usr/bin/env python3
"""EHP (Elastic Hybrid Parallelism) 3-Phase Benchmark for 8x H20 / Tier 2.

Verifies Elastic Hybrid Parallelism across three phases:
  Phase 1: Rollout capacity lending (`loan_replica_capacity`) and elastic cost
           horizon (`bounded_update_time`) over an 8-GPU heterogeneous cluster.
  Phase 2: `ElasticHybridPool` worker lifecycle, `ZERO_SYNC` placeholder safety,
           `InterReplicaGradientDomain` reduction, and loopback `ElasticGradientClient`
           / `ElasticGradientServer` IPC.
  Phase 3: Multi-GPU elastic data-parallel GRPO training (`Qwen/Qwen3-4B` on CUDA,
           or lightweight deterministic CPU proxy in `--dry-run`), comparing:
             - static_core_1gpu   (1 GPU:  cuda:0)
             - ehp_borrow_1gpu    (2 GPUs: cuda:0 + 1 borrowed rollout GPU)
             - ehp_borrow_3gpus   (4 GPUs: cuda:0 + 3 borrowed rollout GPUs)

Usage:
  # Local CPU dry-run (verifies Phase 1, Phase 2, and CPU Phase 3):
  python repro/tier2_four_gpu_closed_loop/benchmark_ehp.py --dry-run \\
      --output-dir /tmp/ehp_dry_run

  # Real 8x H20 GPU benchmark:
  python repro/tier2_four_gpu_closed_loop/benchmark_ehp.py \\
      --model /mnt/tidal-alsh-hilab/dataset/diandian/model/qwen3/Qwen3-4B \\
      --output-dir /workspace/libra-tier2-eval/runs/h20_8gpu_ehp
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import gc
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from infra.cost_model.global_resource_planner import bounded_update_time
from infra.elastic.batch_partition import partition_complete_grpo_groups
from infra.elastic.gradient_ipc import ElasticGradientClient, ElasticGradientServer
from infra.elastic.hybrid_pool import (
    ElasticHybridPool,
    GradientPayload,
    InterReplicaGradientDomain,
    JoinState,
    ReplicaRole,
)
from infra.elastic.rollout_lending import loan_replica_capacity

DEFAULT_DATASET = REPO_ROOT / "repro" / "tier2_four_gpu_closed_loop" / "sample_data" / "dapo_math_mini.jsonl"
DEFAULT_MODEL = "/mnt/tidal-alsh-hilab/dataset/diandian/model/qwen3/Qwen3-4B"


@dataclass(frozen=True)
class _InstanceMeta:
    host: str
    gpus: tuple[int, ...]


def run_phase1_cost_model(*, groups_per_batch: int = 16) -> dict[str, Any]:
    """Verify rollout lending capacity rules and elastic bounded_update_time."""
    # Mirror an 8-GPU GRP cluster: GPU 0 is Core training, GPUs 1..7 are GRP
    # heterogeneous rollout instances ([4, 2, 1]).
    rollout_tp4 = _InstanceMeta(host="h20-node-0", gpus=(1, 2, 3, 4))
    rollout_tp2 = _InstanceMeta(host="h20-node-0", gpus=(5, 6))
    rollout_tp1 = _InstanceMeta(host="h20-node-0", gpus=(7,))
    rollout_instances = [rollout_tp4, rollout_tp2, rollout_tp1]

    lending_cases = {
        "borrow_0_static": loan_replica_capacity(
            rollout_instances, [], width=1, reserve=4
        ),
        "borrow_1_from_tp1_reserve_6": loan_replica_capacity(
            rollout_instances, [rollout_tp1], width=1, reserve=6
        ),
        "borrow_3_from_tp1_tp2_reserve_4": loan_replica_capacity(
            rollout_instances, [rollout_tp1, rollout_tp2], width=1, reserve=4
        ),
        "borrow_blocked_exceeds_reserve": loan_replica_capacity(
            rollout_instances, [rollout_tp1, rollout_tp2], width=1, reserve=5
        ),
    }
    assert lending_cases["borrow_0_static"] == 0
    assert lending_cases["borrow_1_from_tp1_reserve_6"] == 1
    assert lending_cases["borrow_3_from_tp1_tp2_reserve_4"] == 3
    assert lending_cases["borrow_blocked_exceeds_reserve"] == 0

    base_core_train_s = 12.0
    horizon_estimates: dict[str, Any] = {}
    baseline_bound_s: float | None = None
    for k_borrowed in (0, 1, 3):
        world = 1 + k_borrowed
        eff_train_s = base_core_train_s / world + (0.45 if k_borrowed > 0 else 0.0)
        bound_s = bounded_update_time(
            train_s=eff_train_s,
            rollout_batch_s=24.0,
            groups_per_batch=groups_per_batch,
            horizon=4,
            max_age=2,
            revision=0,
            reservations=[],
            publish_s=0.8,
            hybrid_publish_s=0.35,
            active_hybrid_replicas=k_borrowed,
            core_train_s=base_core_train_s,
            pending_activation=(k_borrowed > 0),
            activation_s=0.35 if k_borrowed > 0 else 0.0,
            activation_ready_replicas=k_borrowed,
            activation_train_s=[eff_train_s] if k_borrowed > 0 else None,
            activation_ready_times_s=[0.35] * k_borrowed if k_borrowed > 0 else None,
        )
        if baseline_bound_s is None:
            baseline_bound_s = bound_s
        horizon_estimates[f"borrow_{k_borrowed}_gpus"] = {
            "train_gpus": world,
            "effective_train_step_s": round(eff_train_s, 4),
            "bounded_update_time_s": round(bound_s, 4),
            "speedup_vs_static": round(baseline_bound_s / bound_s, 3),
        }

    return {
        "rollout_cluster_gpus": [1, 2, 3, 4, 5, 6, 7],
        "rollout_tp_layout": [4, 2, 1],
        "lending_capacity_checks": lending_cases,
        "bounded_update_time_estimates": horizon_estimates,
        "passed": True,
    }


def run_phase2_lifecycle_and_ipc() -> dict[str, Any]:
    """Verify ElasticHybridPool lifecycle, ZERO_SYNC guard, and gradient IPC."""
    worker_ids = ["hybrid_0", "hybrid_1", "hybrid_2"]
    pool = ElasticHybridPool(
        core_train_workers=["dp0"],
        core_rollout_workers=worker_ids,
        require_state_ack=False,
        zero_sync_steps=1,
    )
    received_payloads: list[dict[str, Any]] = []

    def _on_payload(payload: GradientPayload) -> None:
        received_payloads.append(
            {
                "replica_id": payload.replica_id,
                "step": payload.step,
                "sample_count": payload.sample_count,
                "numel": sum(t.numel() for t in payload.tensors),
            }
        )

    server = ElasticGradientServer(host="127.0.0.1", port=0, on_payload=_on_payload)
    try:
        endpoint = server.start()
        for wid in worker_ids:
            handle = pool.join_training(wid, "dp0")
            worker_state = handle.result(timeout=5.0)
            assert worker_state.role == ReplicaRole.HYBRID_TRAINING
            assert worker_state.join_state == JoinState.ACTIVE

        snapshot = pool.snapshot()
        active_hybrids = [
            wid
            for wid in worker_ids
            if snapshot[wid].role == ReplicaRole.HYBRID_TRAINING
            and snapshot[wid].join_state == JoinState.ACTIVE
        ]
        assert len(active_hybrids) == len(worker_ids)

        domain = pool.gradient_domain
        epochs = {wid: domain.membership_epoch(wid) for wid in worker_ids}

        # Guard check: ZERO_SYNC placeholder cannot participate in an active step >= 0.
        zero_sync_blocked = False
        try:
            bad_payload = GradientPayload(
                replica_id="hybrid_0",
                target_core_id="dp0",
                tensors=(torch.zeros(4, dtype=torch.float32),),
                zero_placeholder=True,
                step=0,
                state_version=0,
                membership_epoch=epochs["hybrid_0"],
                sample_count=4,
                global_sample_count=16,
            )
            domain.reduce_core_gradients(
                core_gradients={"dp0": (torch.ones(4, dtype=torch.float32),)},
                hybrid_payloads=[bad_payload],
                core_sample_counts={"dp0": 4},
                global_sample_count=16,
                step=0,
                state_version=0,
            )
        except ValueError:
            zero_sync_blocked = True
        assert zero_sync_blocked, "ZERO_SYNC placeholder should be rejected for step >= 0"

        # Valid IPC transfer + mathematical reduction verification:
        # Mean gradient across dp0 (value=1.0, 4 samples) + 3 hybrids (values=2,3,4; 4 samples each)
        # Expected weighted average = (4*1 + 4*2 + 4*3 + 4*4) / 16 = 40/16 = 2.5
        client = ElasticGradientClient(endpoint, timeout=15.0)
        hybrid_payloads: list[GradientPayload] = []
        ipc_latencies_ms: list[float] = []
        for idx, wid in enumerate(worker_ids):
            tensor = torch.full((1024,), float(idx + 2), dtype=torch.float32)
            payload = GradientPayload(
                replica_id=wid,
                target_core_id="dp0",
                tensors=(tensor,),
                zero_placeholder=False,
                step=0,
                state_version=0,
                membership_epoch=epochs[wid],
                sample_count=4,
                global_sample_count=16,
                stats={"worker_idx": idx},
            )
            t0 = time.perf_counter()
            client.send(payload, expect_update=False)
            ipc_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            hybrid_payloads.append(payload)

        reduced = domain.reduce_core_gradients(
            core_gradients={"dp0": (torch.full((1024,), 1.0, dtype=torch.float32),)},
            hybrid_payloads=hybrid_payloads,
            core_sample_counts={"dp0": 4},
            global_sample_count=16,
            step=0,
            state_version=0,
            in_place=True,
        )
        reduced_val = float(reduced["dp0"][0].mean().item())
        assert abs(reduced_val - 2.5) < 1e-5, f"Unexpected reduced mean {reduced_val}"
        assert server.received_count == len(worker_ids)

        return {
            "active_hybrids": active_hybrids,
            "membership_epochs": epochs,
            "zero_sync_guard_passed": zero_sync_blocked,
            "ipc_endpoint": f"{endpoint.host}:{endpoint.port}",
            "ipc_received_count": server.received_count,
            "ipc_mean_latency_ms": round(sum(ipc_latencies_ms) / len(ipc_latencies_ms), 3),
            "reduced_mean_verified": round(reduced_val, 6),
            "passed": True,
        }
    finally:
        server.close()
        pool.close()


def _load_prompts(dataset_path: Path, limit: int = 32) -> list[str]:
    prompts: list[str] = []
    if dataset_path.exists():
        for line in dataset_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            prompts.append(str(obj.get("prompt", "Solve 2x + 3 = 11.")))
            if len(prompts) >= limit:
                break
    while len(prompts) < limit:
        idx = len(prompts)
        prompts.append(f"Problem {idx}: Compute the sum of the first {idx + 5} positive integers.")
    return prompts


def _selected_logprobs(
    logits: torch.Tensor, input_ids: torch.Tensor, loss_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-token log-probabilities shifted by 1 position."""
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    shift_mask = loss_mask[:, 1:].to(shift_logits.dtype)
    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_lp = log_probs.gather(dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)
    return token_lp, shift_mask


def _build_synthetic_trajectories(
    prompts: list[str],
    *,
    groups_per_batch: int,
    group_size: int,
    seq_len: int,
    vocab_size: int,
    tokenizer: Any | None,
    seed: int,
) -> list[dict[str, Any]]:
    """Build deterministic GRPO trajectories grouped by grpo_group_id."""
    rng = random.Random(seed)
    trajectories: list[dict[str, Any]] = []
    prompt_len = min(192, seq_len // 4)
    adv_pattern = [-1.2, -0.4, 0.4, 1.2]

    for g_idx in range(groups_per_batch):
        prompt_text = prompts[g_idx % len(prompts)]
        if tokenizer is not None:
            encoded = tokenizer(
                prompt_text,
                add_special_tokens=True,
                truncation=True,
                max_length=prompt_len,
            )["input_ids"]
        else:
            encoded = [((ord(ch) + g_idx) % (vocab_size - 8)) + 4 for ch in prompt_text[:prompt_len]]
        if not encoded:
            encoded = [1, 2, 3, 4]
        actual_prompt_len = len(encoded)
        for r_idx in range(group_size):
            response_len = seq_len - actual_prompt_len
            base_tokens = [
                ((i * 13 + g_idx * 31 + r_idx * 7 + rng.randint(0, 50)) % max(16, vocab_size - 16))
                + 8
                for i in range(response_len)
            ]
            input_ids = torch.tensor(encoded + base_tokens, dtype=torch.long)
            loss_mask = torch.zeros(seq_len, dtype=torch.float32)
            loss_mask[actual_prompt_len:] = 1.0
            trajectories.append(
                {
                    "grpo_group_id": f"group-{g_idx}",
                    "rollout_index": r_idx,
                    "input_ids": input_ids,
                    "attention_mask": torch.ones(seq_len, dtype=torch.long),
                    "loss_mask": loss_mask,
                    "advantage": float(adv_pattern[r_idx % len(adv_pattern)]),
                }
            )
    return trajectories


def _run_phase3_dry_run(
    *,
    dataset_path: Path,
    groups_per_batch: int,
    group_size: int,
    steps: int,
    lr: float,
    seed: int,
) -> dict[str, Any]:
    """CPU-safe Phase 3 verification using tiny MLP models and real EHP primitives."""
    prompts = _load_prompts(dataset_path, limit=groups_per_batch)
    vocab_size = 64
    seq_len = 64
    trajectories = _build_synthetic_trajectories(
        prompts,
        groups_per_batch=groups_per_batch,
        group_size=group_size,
        seq_len=seq_len,
        vocab_size=vocab_size,
        tokenizer=None,
        seed=seed,
    )
    torch.manual_seed(seed)

    def _make_tiny_lm() -> torch.nn.Module:
        return torch.nn.Sequential(
            torch.nn.Embedding(vocab_size, 32),
            torch.nn.Linear(32, 32),
            torch.nn.SiLU(),
            torch.nn.Linear(32, vocab_size),
        )

    base_model = _make_tiny_lm()
    init_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}
    with torch.no_grad():
        batch_ids = torch.stack([t["input_ids"] for t in trajectories])
        batch_mask = torch.stack([t["loss_mask"] for t in trajectories])
        ref_lp_all, _ = _selected_logprobs(base_model(batch_ids), batch_ids, batch_mask)
        for i, traj in enumerate(trajectories):
            traj["ref_logprobs"] = ref_lp_all[i].detach().clone()

    configs = [
        ("static_core_1gpu", 1),
        ("ehp_borrow_1gpu", 2),
        ("ehp_borrow_3gpus", 4),
    ]
    results: dict[str, Any] = {}
    reference_first_step_grad_norm: float | None = None

    for mode_name, world in configs:
        hybrid_ids = [f"hybrid_{i}" for i in range(world - 1)]
        all_worker_ids = ["dp0"] + hybrid_ids
        pool = ElasticHybridPool(
            core_train_workers=["dp0"],
            core_rollout_workers=hybrid_ids,
            require_state_ack=False,
            zero_sync_steps=1,
        )
        server = ElasticGradientServer(host="127.0.0.1", port=0, on_payload=lambda _p: None)
        try:
            endpoint = server.start()
            client = ElasticGradientClient(endpoint, timeout=15.0)
            for wid in hybrid_ids:
                pool.join_training(wid, "dp0").result(timeout=5.0)
            domain = pool.gradient_domain
            epochs = {wid: domain.membership_epoch(wid) for wid in hybrid_ids}

            core_model = _make_tiny_lm()
            core_model.load_state_dict(init_state)
            opt = torch.optim.AdamW(core_model.parameters(), lr=lr)
            hybrid_models = {}
            for wid in hybrid_ids:
                hm = _make_tiny_lm()
                hm.load_state_dict(init_state)
                hybrid_models[wid] = hm

            step_times: list[float] = []
            grad_norms: list[float] = []
            losses: list[float] = []

            for step_idx in range(steps):
                t0 = time.perf_counter()
                assigned = partition_complete_grpo_groups(
                    trajectories, group_size, all_worker_ids
                )
                assert sum(len(v) for v in assigned.values()) == len(trajectories)

                def _local_pass(wid: str, model: torch.nn.Module) -> tuple[tuple[torch.Tensor, ...], float]:
                    local_trajs = assigned[wid]
                    model.zero_grad(set_to_none=True)
                    ids = torch.stack([t["input_ids"] for t in local_trajs])
                    mask = torch.stack([t["loss_mask"] for t in local_trajs])
                    ref_lp = torch.stack([t["ref_logprobs"] for t in local_trajs])
                    adv = torch.tensor([t["advantage"] for t in local_trajs], dtype=torch.float32).unsqueeze(-1)
                    with torch.no_grad():
                        old_lp, shift_mask = _selected_logprobs(model(ids), ids, mask)
                    new_lp, shift_mask = _selected_logprobs(model(ids), ids, mask)
                    ratio = torch.exp(torch.clamp(new_lp - old_lp, -20.0, 20.0))
                    surr1 = ratio * adv
                    surr2 = torch.clamp(ratio, 0.8, 1.2) * adv
                    pg_loss = -torch.min(surr1, surr2)
                    kl = torch.exp(torch.clamp(ref_lp - new_lp, -20.0, 20.0)) - (ref_lp - new_lp) - 1.0
                    per_tok = (pg_loss + 0.04 * kl) * shift_mask
                    loss = per_tok.sum() / torch.clamp(shift_mask.sum(), min=1.0)
                    loss.backward()
                    grads = tuple(p.grad.detach().clone().contiguous() for p in model.parameters())
                    return grads, float(loss.item())

                worker_models = {"dp0": core_model, **hybrid_models}
                with ThreadPoolExecutor(max_workers=world) as ex:
                    futs = {
                        wid: ex.submit(_local_pass, wid, worker_models[wid])
                        for wid in all_worker_ids
                    }
                    outs = {wid: fut.result() for wid, fut in futs.items()}

                core_grads = outs["dp0"][0]
                hybrid_payloads: list[GradientPayload] = []
                for wid in hybrid_ids:
                    h_grads = outs[wid][0]
                    # Verify loopback IPC transport cleanly.
                    ipc_payload = GradientPayload(
                        replica_id=wid,
                        target_core_id="dp0",
                        tensors=(h_grads[-1],),
                        zero_placeholder=False,
                        step=step_idx,
                        state_version=step_idx,
                        membership_epoch=epochs[wid],
                        sample_count=len(assigned[wid]),
                        global_sample_count=len(trajectories),
                    )
                    client.send(ipc_payload, expect_update=False)
                    hybrid_payloads.append(
                        GradientPayload(
                            replica_id=wid,
                            target_core_id="dp0",
                            tensors=h_grads,
                            zero_placeholder=False,
                            step=step_idx,
                            state_version=step_idx,
                            membership_epoch=epochs[wid],
                            sample_count=len(assigned[wid]),
                            global_sample_count=len(trajectories),
                        )
                    )

                reduced = domain.reduce_core_gradients(
                    core_gradients={"dp0": core_grads},
                    hybrid_payloads=hybrid_payloads,
                    core_sample_counts={"dp0": len(assigned["dp0"])},
                    global_sample_count=len(trajectories),
                    step=step_idx,
                    state_version=step_idx,
                    in_place=True,
                )
                for p, rg in zip(core_model.parameters(), reduced["dp0"]):
                    p.grad = rg

                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(core_model.parameters(), 1.0).item()
                )
                opt.step()
                opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for hm in hybrid_models.values():
                        for p_c, p_h in zip(core_model.parameters(), hm.parameters()):
                            p_h.copy_(p_c)

                step_times.append(time.perf_counter() - t0)
                grad_norms.append(grad_norm)
                losses.append(sum(outs[w][1] for w in all_worker_ids) / world)

            if reference_first_step_grad_norm is None:
                reference_first_step_grad_norm = grad_norms[0]
            results[mode_name] = {
                "world_size": world,
                "devices": [f"cpu:{i}" for i in range(world)],
                "avg_step_s": round(sum(step_times) / len(step_times), 5),
                "first_step_grad_norm": round(grad_norms[0], 6),
                "grad_norm_diff_vs_static": round(
                    abs(grad_norms[0] - reference_first_step_grad_norm), 7
                ),
                "final_loss": round(losses[-1], 6),
                "ipc_acks": server.received_count,
            }
        finally:
            server.close()
            pool.close()

    return {
        "mode": "dry_run_cpu",
        "groups_per_batch": groups_per_batch,
        "group_size": group_size,
        "global_batch_size": groups_per_batch * group_size,
        "steps": steps,
        "runs": results,
    }


def _replica_compute_cuda(
    wid: str,
    model: torch.nn.Module,
    device: str,
    local_trajs: list[dict[str, Any]],
    micro_batch_size: int,
) -> dict[str, Any]:
    """Run recompute_logprobs + gradient-accumulated GRPO backward on one GPU."""
    t_start = time.perf_counter()
    total_local = len(local_trajs)
    with torch.cuda.device(device):
        model.zero_grad(set_to_none=True)
        total_loss_val = 0.0
        for mb_start in range(0, total_local, micro_batch_size):
            mb = local_trajs[mb_start : mb_start + micro_batch_size]
            ids = torch.stack([t["input_ids"] for t in mb]).to(device, non_blocking=True)
            mask = torch.stack([t["loss_mask"] for t in mb]).to(device, non_blocking=True)
            ref_lp = torch.stack([t["ref_logprobs"] for t in mb]).to(device, non_blocking=True)
            adv = (
                torch.tensor([t["advantage"] for t in mb], dtype=torch.bfloat16)
                .to(device, non_blocking=True)
                .unsqueeze(-1)
            )
            with torch.no_grad():
                old_logits = model(input_ids=ids, use_cache=False).logits
                old_lp, _ = _selected_logprobs(old_logits, ids, mask)
                del old_logits

            logits = model(input_ids=ids, use_cache=False).logits
            new_lp, shift_mask = _selected_logprobs(logits, ids, mask)
            del logits

            ratio = torch.exp(torch.clamp(new_lp - old_lp, -20.0, 20.0))
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 0.8, 1.2) * adv
            pg_loss = -torch.min(surr1, surr2)
            kl = torch.exp(torch.clamp(ref_lp - new_lp, -20.0, 20.0)) - (ref_lp - new_lp) - 1.0
            per_tok = (pg_loss + 0.04 * kl) * shift_mask
            mb_loss = (per_tok.sum() / torch.clamp(shift_mask.sum(), min=1.0)) * (
                len(mb) / float(total_local)
            )
            mb_loss.backward()
            total_loss_val += float(mb_loss.detach().item())

        torch.cuda.synchronize(device)
        grads = tuple(
            p.grad.detach().contiguous()
            if p.grad is not None
            else torch.zeros_like(p.data, dtype=p.dtype, device=device)
            for p in model.parameters()
            if p.requires_grad
        )
    return {
        "worker_id": wid,
        "compute_s": time.perf_counter() - t_start,
        "grads": grads,
        "loss": total_loss_val,
    }


def _run_phase3_cuda(
    *,
    model_path: str,
    dataset_path: Path,
    groups_per_batch: int,
    group_size: int,
    seq_len: int,
    micro_batch_size: int,
    steps: int,
    warmup_steps: int,
    lr: float,
    seed: int,
) -> dict[str, Any]:
    """Run real Qwen3-4B multi-GPU EHP benchmark on CUDA GPUs."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    n_gpus = torch.cuda.device_count()
    if n_gpus < 4:
        raise RuntimeError(f"benchmark_ehp.py CUDA mode needs >= 4 GPUs, found {n_gpus}")

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    prompts = _load_prompts(dataset_path, limit=groups_per_batch)
    vocab_size = int(getattr(tokenizer, "vocab_size", 151936) or 151936)

    trajectories = _build_synthetic_trajectories(
        prompts,
        groups_per_batch=groups_per_batch,
        group_size=group_size,
        seq_len=seq_len,
        vocab_size=vocab_size,
        tokenizer=tokenizer,
        seed=seed,
    )

    core_dev = "cuda:0"
    core_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=True,
    ).to(core_dev)
    core_model.train()
    core_model.config.use_cache = False

    # Capture CPU snapshot so every EHP configuration starts from identical initial weights.
    initial_cpu_state = {
        name: param.detach().to("cpu").clone()
        for name, param in core_model.state_dict().items()
    }

    # Precompute frozen reference policy log-probabilities once on cuda:0.
    with torch.no_grad(), torch.cuda.device(core_dev):
        for idx in range(0, len(trajectories), micro_batch_size):
            mb = trajectories[idx : idx + micro_batch_size]
            ids = torch.stack([t["input_ids"] for t in mb]).to(core_dev)
            mask = torch.stack([t["loss_mask"] for t in mb]).to(core_dev)
            ref_logits = core_model(input_ids=ids, use_cache=False).logits
            ref_lp, _ = _selected_logprobs(ref_logits, ids, mask)
            for j, traj in enumerate(mb):
                traj["ref_logprobs"] = ref_lp[j].detach().to("cpu")
            del ref_logits, ref_lp
    torch.cuda.synchronize(core_dev)

    mode_specs = [
        ("static_core_1gpu", ["cuda:0"]),
        ("ehp_borrow_1gpu", ["cuda:0", "cuda:1"]),
        ("ehp_borrow_3gpus", ["cuda:0", "cuda:1", "cuda:2", "cuda:3"]),
    ]

    mode_results: dict[str, Any] = {}
    static_avg_step_s: float | None = None

    try:
        for mode_name, devices in mode_specs:
            world = len(devices)
            hybrid_ids = [f"hybrid_{i}" for i in range(world - 1)]
            all_worker_ids = ["dp0"] + hybrid_ids

            # Reset Core weights & optimizer cleanly.
            with torch.no_grad():
                core_model.load_state_dict(initial_cpu_state, assign=False)
            core_model.train()
            optimizer = torch.optim.AdamW(core_model.parameters(), lr=lr)

            # Instantiate hybrid replica models directly on target GPUs (no optimizer states).
            hybrid_models: dict[str, torch.nn.Module] = {}
            activation_start = time.perf_counter()
            for wid, dev in zip(hybrid_ids, devices[1:]):
                with torch.device(dev):
                    hm = AutoModelForCausalLM.from_config(
                        core_model.config,
                        torch_dtype=torch.bfloat16,
                        attn_implementation="sdpa",
                    )
                with torch.no_grad():
                    for p_c, p_h in zip(core_model.parameters(), hm.parameters()):
                        p_h.copy_(p_c, non_blocking=True)
                    for b_c, b_h in zip(core_model.buffers(), hm.buffers()):
                        b_h.copy_(b_c, non_blocking=True)
                hm.train()
                hm.config.use_cache = False
                hybrid_models[wid] = hm
            for dev in devices:
                torch.cuda.synchronize(dev)
                torch.cuda.reset_peak_memory_stats(dev)
            activation_s = time.perf_counter() - activation_start
            print(
                f"[ehp] starting mode={mode_name} world={world} activation_s={activation_s:.3f}",
                flush=True,
            )

            pool = ElasticHybridPool(
                core_train_workers=["dp0"],
                core_rollout_workers=hybrid_ids,
                require_state_ack=False,
                zero_sync_steps=1,
            )
            server = ElasticGradientServer(host="127.0.0.1", port=0, on_payload=lambda _p: None)

            try:
                endpoint = server.start()
                client = ElasticGradientClient(endpoint, timeout=30.0)
                for wid in hybrid_ids:
                    pool.join_training(wid, "dp0").result(timeout=10.0)
                domain = pool.gradient_domain
                epochs = {wid: domain.membership_epoch(wid) for wid in hybrid_ids}

                step_records: list[dict[str, Any]] = []
                total_iters = warmup_steps + steps

                for it in range(total_iters):
                    is_warmup = it < warmup_steps
                    t_step_start = time.perf_counter()

                    assigned = partition_complete_grpo_groups(
                        trajectories, group_size, all_worker_ids
                    )
                    worker_models = {"dp0": core_model, **hybrid_models}
                    worker_devs = {"dp0": core_dev, **dict(zip(hybrid_ids, devices[1:]))}

                    with ThreadPoolExecutor(max_workers=world) as ex:
                        futs = {
                            wid: ex.submit(
                                _replica_compute_cuda,
                                wid,
                                worker_models[wid],
                                worker_devs[wid],
                                assigned[wid],
                                micro_batch_size,
                            )
                            for wid in all_worker_ids
                        }
                        outs = {wid: fut.result() for wid, fut in futs.items()}

                    max_compute_s = max(outs[wid]["compute_s"] for wid in all_worker_ids)

                    # Compact loopback TCP verification payload (last-layer gradient tensor)
                    t_ipc_start = time.perf_counter()
                    hybrid_payloads: list[GradientPayload] = []
                    for wid in hybrid_ids:
                        h_grads = outs[wid]["grads"]
                        client.send(
                            GradientPayload(
                                replica_id=wid,
                                target_core_id="dp0",
                                tensors=(h_grads[-1].detach().to("cpu"),),
                                zero_placeholder=False,
                                step=it,
                                state_version=it,
                                membership_epoch=epochs[wid],
                                sample_count=len(assigned[wid]),
                                global_sample_count=len(trajectories),
                                stats={"mode": mode_name},
                            ),
                            expect_update=False,
                        )
                        hybrid_payloads.append(
                            GradientPayload(
                                replica_id=wid,
                                target_core_id="dp0",
                                tensors=h_grads,
                                zero_placeholder=False,
                                step=it,
                                state_version=it,
                                membership_epoch=epochs[wid],
                                sample_count=len(assigned[wid]),
                                global_sample_count=len(trajectories),
                            )
                        )
                    ipc_verify_s = time.perf_counter() - t_ipc_start

                    # NVLink/P2P 16MB streaming in-place gradient reduction onto cuda:0.
                    t_reduce_start = time.perf_counter()
                    core_grads = outs["dp0"]["grads"]
                    reduced = domain.reduce_core_gradients(
                        core_gradients={"dp0": core_grads},
                        hybrid_payloads=hybrid_payloads,
                        core_sample_counts={"dp0": len(assigned["dp0"])},
                        global_sample_count=len(trajectories),
                        step=it,
                        state_version=it,
                        in_place=True,
                    )
                    trainable_params = [p for p in core_model.parameters() if p.requires_grad]
                    for p, rg in zip(trainable_params, reduced["dp0"]):
                        p.grad = rg
                    torch.cuda.synchronize(core_dev)
                    reduce_s = time.perf_counter() - t_reduce_start

                    # Optimizer step on Core + weight sync back to hybrids.
                    t_opt_start = time.perf_counter()
                    grad_norm = float(
                        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item()
                    )
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    with torch.no_grad():
                        for hm in hybrid_models.values():
                            for p_c, p_h in zip(core_model.parameters(), hm.parameters()):
                                p_h.copy_(p_c, non_blocking=True)
                    for dev in devices:
                        torch.cuda.synchronize(dev)
                    opt_sync_s = time.perf_counter() - t_opt_start

                    step_total_s = time.perf_counter() - t_step_start
                    avg_loss = sum(outs[wid]["loss"] for wid in all_worker_ids) / world

                    # Release intermediate gradient references before next step.
                    outs.clear()
                    hybrid_payloads.clear()

                    if not is_warmup:
                        step_rec = {
                            "step": it - warmup_steps,
                            "step_total_s": round(step_total_s, 4),
                            "compute_s": round(max_compute_s, 4),
                            "ipc_verify_s": round(ipc_verify_s, 4),
                            "reduce_s": round(reduce_s, 4),
                            "opt_sync_s": round(opt_sync_s, 4),
                            "loss": round(avg_loss, 6),
                            "grad_norm": round(grad_norm, 6),
                        }
                        step_records.append(step_rec)
                        print(f"[ehp] mode={mode_name} {step_rec}", flush=True)

                avg_step_s = sum(r["step_total_s"] for r in step_records) / len(step_records)
                if static_avg_step_s is None:
                    static_avg_step_s = avg_step_s
                peak_mem_gb = max(
                    torch.cuda.max_memory_allocated(dev) / (1024**3) for dev in devices
                )

                mode_results[mode_name] = {
                    "world_size": world,
                    "devices": devices,
                    "activation_s": round(activation_s, 4),
                    "avg_step_s": round(avg_step_s, 4),
                    "avg_compute_s": round(
                        sum(r["compute_s"] for r in step_records) / len(step_records), 4
                    ),
                    "avg_ipc_verify_s": round(
                        sum(r["ipc_verify_s"] for r in step_records) / len(step_records), 4
                    ),
                    "avg_reduce_s": round(
                        sum(r["reduce_s"] for r in step_records) / len(step_records), 4
                    ),
                    "avg_opt_sync_s": round(
                        sum(r["opt_sync_s"] for r in step_records) / len(step_records), 4
                    ),
                    "speedup_vs_static_1gpu": round(static_avg_step_s / avg_step_s, 3),
                    "peak_memory_gb": round(peak_mem_gb, 3),
                    "ipc_acks": server.received_count,
                    "steps": step_records,
                }
            finally:
                server.close()
                pool.close()
                del optimizer
                hybrid_models.clear()
                gc.collect()
                torch.cuda.empty_cache()

        return {
            "mode": "real_cuda_qwen3_4b",
            "model_path": model_path,
            "groups_per_batch": groups_per_batch,
            "group_size": group_size,
            "global_batch_size": groups_per_batch * group_size,
            "seq_len": seq_len,
            "micro_batch_size": micro_batch_size,
            "warmup_steps": warmup_steps,
            "steps": steps,
            "runs": mode_results,
        }
    finally:
        del core_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Run all three EHP verification phases and write ehp_summary.json."""
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = Path(args.dataset)

    phase1 = run_phase1_cost_model(groups_per_batch=args.groups_per_batch * args.group_size)
    phase2 = run_phase2_lifecycle_and_ipc()
    if args.dry_run:
        phase3 = _run_phase3_dry_run(
            dataset_path=dataset_path,
            groups_per_batch=args.groups_per_batch,
            group_size=args.group_size,
            steps=args.steps,
            lr=args.lr,
            seed=args.seed,
        )
    else:
        phase3 = _run_phase3_cuda(
            model_path=args.model,
            dataset_path=dataset_path,
            groups_per_batch=args.groups_per_batch,
            group_size=args.group_size,
            seq_len=args.seq_len,
            micro_batch_size=args.micro_batch_size,
            steps=args.steps,
            warmup_steps=args.warmup_steps,
            lr=args.lr,
            seed=args.seed,
        )

    summary = {
        "benchmark": "ehp_elastic_hybrid_parallelism",
        "dry_run": bool(args.dry_run),
        "phase1_cost_model": phase1,
        "phase2_lifecycle_and_ipc": phase2,
        "phase3_elastic_training": phase3,
    }
    summary_path = output_dir / "ehp_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="EHP 3-phase benchmark")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument(
        "--output-dir",
        default="/workspace/libra-tier2-eval/runs/h20_8gpu_ehp",
    )
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--groups-per-batch", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=1536)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    summary = run_benchmark(args)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

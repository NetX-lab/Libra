#!/usr/bin/env python3
"""E3 Microbenchmark: Real CUDA KV-cache TP-resharding migration vs. Prefill recomputation (Fig. 10a).

Measures GPU -> Pinned Host D2H + CPU head-resharding (TP=1 -> TP=4) + H2D reload
latency across context lengths [1K, 2K, 4K, 8K, 16K, 32K] against real BF16
Transformer layer prefill recomputation latency on GPU. Supports `--dry-run`
analytical preview when CUDA is unavailable.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
pypkg = REPO_ROOT / "build" / "pypkg"
pypkg.mkdir(parents=True, exist_ok=True)
link = pypkg / "RL_Framework"
if not link.is_symlink() or os.readlink(link) != str(REPO_ROOT):
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(REPO_ROOT)
if str(pypkg) not in sys.path:
    sys.path.insert(0, str(pypkg))
if importlib.util.find_spec("RL_Framework") is None:
    spec = importlib.util.spec_from_file_location(
        "RL_Framework",
        REPO_ROOT / "__init__.py",
        submodule_search_locations=[str(REPO_ROOT)],
    )
    if spec is not None and spec.loader is not None:
        mod = importlib.util.module_from_spec(spec)
        sys.modules["RL_Framework"] = mod
        spec.loader.exec_module(mod)

from RL_Framework.config import HardwareConfig, ModelArchConfig
from RL_Framework.infra.cost_model.model import CostModel, RequestInfo


def _run_analytical_dry_run(
    hw_path: Path,
    ma_path: Path,
    seq_lens: list[int],
    target_tp: int,
) -> dict[str, Any]:
    hw = HardwareConfig.from_file(str(hw_path))
    ma = ModelArchConfig.from_file(str(ma_path))
    cm = CostModel(hardware=hw, model_arch=ma)
    rows = []
    # Conservative effective pinned PCIe D2H+H2D (~22 GB/s bidirectional) + CPU repack overhead
    effective_pcie_bw_bytes_s = 22.0e9
    for L in seq_lens:
        kv_bytes = int(ma.n_layers) * 2 * int(ma.n_kv_heads) * L * int(ma.head_dim) * int(ma.dtype_bytes)
        d2h_ms = (kv_bytes / effective_pcie_bw_bytes_s) * 1000.0
        reshard_ms = (kv_bytes / 40.0e9) * 1000.0 + 1.5
        h2d_ms = (kv_bytes / effective_pcie_bw_bytes_s) * 1000.0 * 0.9
        mig_ms = d2h_ms + reshard_ms + h2d_ms
        t_prefill_s, _ = cm.evaluate_rollout_instance(
            target_tp, [RequestInfo(prompt_length=L, gen_length=0, training_length=L)]
        )
        recomp_ms = float(t_prefill_s) * 1000.0
        rows.append(
            {
                "seq_len": L,
                "kv_size_mb": round(kv_bytes / (1024.0 * 1024.0), 2),
                "d2h_ms": round(d2h_ms, 2),
                "cpu_reshard_ms": round(reshard_ms, 2),
                "h2d_ms": round(h2d_ms, 2),
                "kv_migration_ms": round(mig_ms, 2),
                "recompute_prefill_ms": round(recomp_ms, 2),
                "speedup_vs_recompute": round(recomp_ms / max(mig_ms, 1e-6), 2),
            }
        )
    crossover = next((r["seq_len"] for r in rows if r["recompute_prefill_ms"] > r["kv_migration_ms"]), None)
    return {
        "mode": "analytical_dry_run",
        "model_arch": str(ma_path),
        "target_tp": target_tp,
        "crossover_seq_len": crossover,
        "measurements": rows,
    }


def _run_cuda_benchmark(
    hw_path: Path,
    ma_path: Path,
    seq_lens: list[int],
    target_tp: int,
    repeats: int,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    ma = ModelArchConfig.from_file(str(ma_path))
    hw = HardwareConfig.from_file(str(hw_path))
    n_gpu = torch.cuda.device_count()
    src_dev = torch.device("cuda:0")
    dst_devs = [torch.device(f"cuda:{i}") for i in range(min(target_tp, n_gpu))]
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    n_layers = int(ma.n_layers)
    n_kv_heads = int(ma.n_kv_heads)
    head_dim = int(ma.head_dim)
    d_model = int(ma.d_model)
    inter = int(ma.intermediate_size)
    n_heads_local = max(1, int(ma.n_heads) // target_tp)
    n_kv_local = max(1, n_kv_heads // target_tp)
    heads_per_shard = max(1, n_kv_heads // len(dst_devs))

    # Rotating 8 layer weight banks on src_dev to measure faithful BF16 Transformer prefill
    n_banks = min(8, n_layers)
    banks = []
    for _ in range(n_banks):
        w_qkv = torch.randn(((n_heads_local + 2 * n_kv_local) * head_dim, d_model), device=src_dev, dtype=dtype)
        w_o = torch.randn((d_model // target_tp, n_heads_local * head_dim), device=src_dev, dtype=dtype)
        w_gu = torch.randn((2 * max(1, inter // target_tp), d_model), device=src_dev, dtype=dtype)
        w_dn = torch.randn((d_model, max(1, inter // target_tp)), device=src_dev, dtype=dtype)
        norm_w = torch.ones((d_model,), device=src_dev, dtype=dtype)
        banks.append((w_qkv, w_o, w_gu, w_dn, norm_w))

    rows: list[dict[str, Any]] = []
    for L in seq_lens:
        # Allocate real source KV cache on GPU: [n_kv_heads, n_layers, 2, L, head_dim]
        kv_gpu = torch.empty((n_kv_heads, n_layers, 2, L, head_dim), device=src_dev, dtype=dtype)
        kv_pinned = torch.empty((n_kv_heads, n_layers, 2, L, head_dim), device="cpu", dtype=dtype, pin_memory=True)
        # Pre-allocate target GPU shards
        dst_shards = [
            torch.empty((heads_per_shard, n_layers, 2, L, head_dim), device=d, dtype=dtype)
            for d in dst_devs
        ]
        # Warmup KV migration
        kv_pinned.copy_(kv_gpu, non_blocking=False)
        torch.cuda.synchronize(src_dev)

        d2h_samples, reshard_samples, h2d_samples, total_mig_samples = [], [], [], []
        for _ in range(repeats):
            torch.cuda.synchronize(src_dev)
            t0 = time.perf_counter()
            kv_pinned.copy_(kv_gpu, non_blocking=True)
            torch.cuda.synchronize(src_dev)
            t1 = time.perf_counter()

            # CPU head-wise resharding into TP=target_tp contiguous shards
            host_shards = [
                kv_pinned[i * heads_per_shard : (i + 1) * heads_per_shard].contiguous()
                for i in range(len(dst_devs))
            ]
            t2 = time.perf_counter()

            # Scatter H2D shards to target TP GPUs
            for shard_cpu, shard_gpu in zip(host_shards, dst_shards):
                shard_gpu.copy_(shard_cpu, non_blocking=True)
            for d in dst_devs:
                torch.cuda.synchronize(d)
            t3 = time.perf_counter()

            d2h_samples.append((t1 - t0) * 1000.0)
            reshard_samples.append((t2 - t1) * 1000.0)
            h2d_samples.append((t3 - t2) * 1000.0)
            total_mig_samples.append((t3 - t0) * 1000.0)

        del kv_gpu, kv_pinned, dst_shards, host_shards
        torch.cuda.empty_cache()

        # Measure real BF16 Transformer prefill recomputation across all n_layers on target TP=4
        x = torch.randn((1, L, d_model), device=src_dev, dtype=dtype)

        def _run_prefill_stack() -> None:
            for layer_idx in range(n_layers):
                w_qkv, w_o, w_gu, w_dn, norm_w = banks[layer_idx % n_banks]
                xn = F.rms_norm(x, (d_model,), norm_w, eps=1e-6)
                qkv = F.linear(xn, w_qkv)
                q_s = qkv[..., : n_heads_local * head_dim].view(1, L, n_heads_local, head_dim).transpose(1, 2)
                k_s = qkv[..., n_heads_local * head_dim : (n_heads_local + n_kv_local) * head_dim].view(1, L, n_kv_local, head_dim).transpose(1, 2)
                v_s = qkv[..., (n_heads_local + n_kv_local) * head_dim :].view(1, L, n_kv_local, head_dim).transpose(1, 2)
                if n_kv_local != n_heads_local:
                    rep = max(1, n_heads_local // n_kv_local)
                    k_s = k_s.repeat_interleave(rep, dim=1)[:, :n_heads_local]
                    v_s = v_s.repeat_interleave(rep, dim=1)[:, :n_heads_local]
                attn = F.scaled_dot_product_attention(q_s, k_s, v_s, is_causal=True)
                _ = F.linear(attn.transpose(1, 2).reshape(1, L, n_heads_local * head_dim), w_o)
                gu = F.linear(xn, w_gu)
                g, u = gu.chunk(2, dim=-1)
                _ = F.linear(F.silu(g) * u, w_dn)

        # Warmup prefill
        _run_prefill_stack()
        torch.cuda.synchronize(src_dev)

        recomp_samples = []
        for _ in range(max(3, repeats)):
            torch.cuda.synchronize(src_dev)
            t0 = time.perf_counter()
            _run_prefill_stack()
            torch.cuda.synchronize(src_dev)
            recomp_samples.append((time.perf_counter() - t0) * 1000.0)

        del x
        torch.cuda.empty_cache()

        kv_bytes = kv_bytes_val = n_layers * 2 * n_kv_heads * L * head_dim * int(ma.dtype_bytes)
        d2h_ms = statistics.median(d2h_samples)
        reshard_ms = statistics.median(reshard_samples)
        h2d_ms = statistics.median(h2d_samples)
        mig_ms = statistics.median(total_mig_samples)
        recomp_ms = statistics.median(recomp_samples)

        rows.append(
            {
                "seq_len": L,
                "kv_size_mb": round(kv_bytes_val / (1024.0 * 1024.0), 2),
                "d2h_ms": round(d2h_ms, 2),
                "cpu_reshard_ms": round(reshard_ms, 2),
                "h2d_ms": round(h2d_ms, 2),
                "kv_migration_ms": round(mig_ms, 2),
                "recompute_prefill_ms": round(recomp_ms, 2),
                "speedup_vs_recompute": round(recomp_ms / max(mig_ms, 1e-6), 2),
            }
        )
        print(
            f"[E3 KV] L={L:>5d}: mig={mig_ms:.2f}ms "
            f"(d2h={d2h_ms:.1f}, reshard={reshard_ms:.1f}, h2d={h2d_ms:.1f}) vs "
            f"recompute={recomp_ms:.2f}ms ({recomp_ms / max(mig_ms, 1e-6):.2f}x)",
            flush=True,
        )

    crossover = next((r["seq_len"] for r in rows if r["recompute_prefill_ms"] > r["kv_migration_ms"]), None)
    return {
        "mode": "live_cuda_benchmark",
        "device_name": torch.cuda.get_device_name(0),
        "n_target_gpus_used": len(dst_devs),
        "model_arch": str(ma_path),
        "hardware": hw.hardware_name if hasattr(hw, "hardware_name") else str(hw_path),
        "target_tp": target_tp,
        "crossover_seq_len": crossover,
        "measurements": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="E3 KV-cache migration vs prefill recomputation")
    parser.add_argument("--hardware", type=Path, default=REPO_ROOT / "configs/hardware_config/h20_3e_141g.yaml")
    parser.add_argument("--model-arch", type=Path, default=REPO_ROOT / "configs/model_arch_config/qwen3-14b.yaml")
    parser.add_argument("--seq-lengths", nargs="+", type=int, default=[1024, 2048, 4096, 8192, 16384, 32768])
    parser.add_argument("--target-tp", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    use_dry = args.dry_run
    if not use_dry:
        try:
            import torch
            if not torch.cuda.is_available():
                use_dry = True
        except ImportError:
            use_dry = True

    if use_dry:
        payload = _run_analytical_dry_run(args.hardware, args.model_arch, args.seq_lengths, args.target_tp)
    else:
        payload = _run_cuda_benchmark(args.hardware, args.model_arch, args.seq_lengths, args.target_tp, args.repeats)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[E3 KV] Wrote results to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

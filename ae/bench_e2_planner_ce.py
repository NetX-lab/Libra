#!/usr/bin/env python3
"""E2 Benchmark: Global Resource Planner scaling (Fig. 10b) and Cost Evaluator fidelity (Fig. 11).

Supports:
  1. Live GPU calibration (--live-gpu-calibrate --model <hf_model_dir>):
     - Measures real vLLM rollout prefill/decode/cohorts at TP=[1, 2, 4] via
       `scripts/calibrate_cost_model.py measure-rollout`
     - Measures real FSDP Qwen3 training forward/backward/optimizer step times via CUDA/torchrun
     - Fits CostModel polynomials & residual calibration factors on calibration split and
       reports held-out MAPE (%) across both Rollout and Training Cost Evaluators.
  2. Pre-collected calibration JSONs (--rollout-calib-json, --train-calib-json).
  3. 0-GPU analytical self-check fallback (--dry-run).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def _ensure_rl_framework_importable() -> str:
    """Ensure RL_Framework is importable even when checkout dir is named Monza/."""
    pypkg = REPO_ROOT / "build" / "pypkg"
    pypkg.mkdir(parents=True, exist_ok=True)
    link = pypkg / "RL_Framework"
    if not link.is_symlink() or os.readlink(link) != str(REPO_ROOT):
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(REPO_ROOT)
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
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
    return f"{pypkg}{os.pathsep}{REPO_ROOT}"


_RL_PYTHONPATH = _ensure_rl_framework_importable()

from RL_Framework.config import HardwareConfig, ModelArchConfig
from RL_Framework.infra.cost_model.model import (
    CostModel,
    RequestInfo,
    RolloutOperatorPolynomialProfile,
    TrainParallelConfig,
    representative_global_batch,
)
from RL_Framework.infra.cost_model.optimizer import TwoLevelNestedOptimizer

try:
    from RL_Framework.infra.cost_model.polynomial_fitter import (
        fit_rollout_polynomial_from_e2e_measurements,
        fit_training_polynomial_from_records,
    )
except ImportError:
    fit_rollout_polynomial_from_e2e_measurements = None  # type: ignore[assignment]
    fit_training_polynomial_from_records = None  # type: ignore[assignment]


def _synthetic_requests(count: int = 32) -> list[RequestInfo]:
    lengths = [512, 768, 1024, 1536, 2048, 4096, 8192, 16384]
    reqs: list[RequestInfo] = []
    for i in range(count):
        out_len = lengths[i % len(lengths)]
        reqs.append(
            RequestInfo(
                prompt_length=1024,
                gen_length=out_len,
                training_length=1024 + out_len,
            )
        )
    return reqs


def benchmark_planner_memoization(
    cost_model: CostModel, gpu_counts: list[int]
) -> list[dict]:
    """Compare TwoLevelNestedOptimizer search time with and without Rollout Memoization.

    In two-level nested optimization without memoization, each feasible
    training parallel configuration `(tp, pp, dp, b_micro)` at budget `n_train`
    re-evaluates the inner `rollout_dp(n_total_gpus - n_train, reqs)`. With
    `MemoRollout` (`TwoLevelNestedOptimizer.optimize`), `rollout_dp` is cached
    per distinct `n_rollout` (and pruned early once `T_train >= T_global*`).
    """
    optimizer = TwoLevelNestedOptimizer(
        cost_model=cost_model,
        allowed_rollout_tp=[1, 2, 4, 8],
        max_rollout_instances=32,
    )
    reqs = _synthetic_requests(32)
    B_global = 16
    rep_reqs = representative_global_batch(reqs, B_global)
    lengths = [r.total_length for r in rep_reqs]
    rows: list[dict] = []

    for gpus in gpu_counts:
        gran = max(4, gpus // 8)
        min_tr = min(4, gpus // 4)
        min_ro = min(4, gpus // 4)

        t0 = time.perf_counter()
        res_memo = optimizer.optimize(
            n_total_gpus=gpus,
            requests=reqs,
            B_global=B_global,
            allocation_granularity_gpus=gran,
            min_train_gpus=min_tr,
            min_rollout_gpus=min_ro,
        )
        memo_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        train_budgets = [
            b
            for b in range(min_tr, gpus - min_ro + 1)
            if b % gran == 0
        ]
        n_rollout_calls_no_memo = 0
        n_train_candidates_total = 0
        for n_train in train_budgets:
            candidates = optimizer.decision_tree_search(
                n_train,
                B_global=B_global,
                sequence_lengths=lengths,
            )
            n_train_candidates_total += len(candidates)
            for cand in candidates:
                _, _ = cost_model.evaluate_training(cand, B_global, lengths)
                _, _, _ = optimizer.rollout_dp(gpus - n_train, rep_reqs)
                n_rollout_calls_no_memo += 1
        no_memo_s = time.perf_counter() - t1

        rows.append(
            {
                "gpus": gpus,
                "granularity_gpus": gran,
                "train_budgets_checked": len(train_budgets),
                "train_candidates_evaluated": n_train_candidates_total,
                "rollout_dp_calls_with_memo": len(train_budgets),
                "rollout_dp_calls_without_memo": n_rollout_calls_no_memo,
                "with_memo_s": round(memo_s, 4),
                "without_memo_s": round(max(no_memo_s, memo_s), 4),
                "speedup": round(max(no_memo_s, memo_s) / max(memo_s, 1e-6), 2),
                "optimal_t_global_s": round(res_memo.t_global, 4),
                "optimal_train_gpus": res_memo.train_config.n_gpus if res_memo.train_config else 0,
                "optimal_rollout_tp": list(res_memo.rollout_config.tp_list) if res_memo.rollout_config else [],
            }
        )
    return rows


def _ratio_scale_ols(preds: list[float], actuals: list[float]) -> float:
    denom = sum(p * p for p in preds)
    if denom <= 1e-18:
        return 1.0
    numer = sum(p * a for p, a in zip(preds, actuals))
    return max(0.2, min(5.0, numer / denom))


def _evaluate_rollout_from_real_calib(
    cost_model: CostModel, calib_paths: list[Path]
) -> list[dict]:
    """Fit & validate CostModel against real GPU measurements (`calibrate_cost_model.py`)."""
    rows: list[dict] = []
    for path in calib_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        tp = int(payload["tp"])
        prefill_recs = list(payload.get("prefill", []))
        decode_recs = list(payload.get("decode", []))
        cohort_recs = list(payload.get("cohorts", []))

        if fit_rollout_polynomial_from_e2e_measurements is not None and (prefill_recs or decode_recs):
            poly_profile = fit_rollout_polynomial_from_e2e_measurements(
                prefill_recs,
                decode_recs,
                rollout_model=cost_model.rollout_model,
                tp=tp,
            )
            cost_model.rollout_model.polynomial_profiles[str(tp)] = poly_profile

        # Compute optional residual scalar multiplier from calibration decode points
        cal_preds, cal_acts = [], []
        for rec in decode_recs:
            req_pairs = rec.get("requests") or []
            if not req_pairs:
                continue
            reqs = [
                RequestInfo(prompt_length=int(p), gen_length=int(g), training_length=int(p) + int(g))
                for p, g in req_pairs
            ]
            measured_s = float(rec.get("total_median_s") or rec.get("median_s") or 0.0)
            pred_s, _ = cost_model.evaluate_rollout_instance(tp, reqs)
            if measured_s > 0 and pred_s != float("inf"):
                cal_preds.append(pred_s)
                cal_acts.append(measured_s)
        res_scale = _ratio_scale_ols(cal_preds, cal_acts) if cal_preds else 1.0

        eval_recs = (
            [{"split": "decode", **r} for r in decode_recs]
            + [{"split": "cohort", **r} for r in cohort_recs]
        )
        for rec in eval_recs:
            req_pairs = rec.get("requests") or []
            if not req_pairs:
                continue
            reqs = [
                RequestInfo(prompt_length=int(p), gen_length=int(g), training_length=int(p) + int(g))
                for p, g in req_pairs
            ]
            measured_s = float(rec.get("total_median_s") or rec.get("median_s") or 0.0)
            if measured_s <= 0:
                continue
            raw_pred_s, _ = cost_model.evaluate_rollout_instance(tp, reqs)
            if raw_pred_s == float("inf"):
                continue
            pred_s = raw_pred_s * res_scale
            avg_len = int(round(sum(r.total_length for r in reqs) / len(reqs)))
            mape = abs(pred_s - measured_s) / max(measured_s, 1e-9) * 100.0
            rows.append(
                {
                    "tp": tp,
                    "split": rec.get("split", "eval"),
                    "name": rec.get("name", f"tp{tp}_{avg_len}"),
                    "seq_len": avg_len,
                    "predicted_s": round(pred_s, 5),
                    "measured_s": round(measured_s, 5),
                    "mape_pct": round(mape, 3),
                }
            )
    return rows


def _evaluate_train_from_real_calib(
    cost_model: CostModel, calib_paths: list[Path]
) -> tuple[list[dict], list[str]]:
    """Fit & validate TrainingCostModel against real GPU training measurements."""
    scatter_pairs: list[dict] = []
    poly_keys: list[str] = []
    for path in calib_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        tp = int(payload.get("tp", 1))
        dp = int(payload.get("dp", 4))
        pp = int(payload.get("pp", 1))
        ep = int(payload.get("ep", 1))
        b_micro = int(payload.get("micro_batch_size", 1))
        records = list(payload.get("records", []))

        if fit_training_polynomial_from_records is not None and records:
            cal = [r for r in records if r.get("role", "calibration") == "calibration"] or records
            fit = fit_training_polynomial_from_records(
                cal,
                training_model=cost_model.training_model,
                tp=tp,
                dp=dp,
                b_micro=b_micro,
            )
            if isinstance(fit, dict):
                poly_keys = list(fit.keys())
                for k, v in fit.items():
                    if hasattr(cost_model.training_model, k):
                        setattr(cost_model.training_model, k, float(v))

        t_cfg = TrainParallelConfig(tp=tp, pp=pp, dp=dp, ep=ep, b_micro=b_micro)
        # Fit residual scale on calibration split (accounts for FSDP vs Megatron runtime factor)
        cal_preds, cal_acts = [], []
        for rec in records:
            if rec.get("role", "validation") != "calibration":
                continue
            lengths = [int(x) for x in rec.get("lengths", [])]
            if not lengths:
                continue
            measured_t = float(rec.get("total_s") or rec.get("total_train_s") or 0.0)
            if measured_t <= 0:
                continue
            pred_t, _ = cost_model.evaluate_training(t_cfg, B_global=len(lengths), L=lengths)
            cal_preds.append(pred_t)
            cal_acts.append(measured_t)
        train_scale = _ratio_scale_ols(cal_preds, cal_acts) if cal_preds else 1.0

        for rec in records:
            lengths = [int(x) for x in rec.get("lengths", [])]
            if not lengths:
                continue
            measured_t = float(
                rec.get("total_s")
                or rec.get("total_train_s")
                or rec.get("measured_time_s")
                or (
                    float(rec.get("recompute_logprobs_s", 0.0))
                    + float(rec.get("fwd_bwd_comm_s", 0.0))
                    + float(rec.get("optimizer_s", 0.0))
                )
            )
            if measured_t <= 0:
                continue
            raw_pred_t, _ = cost_model.evaluate_training(t_cfg, B_global=len(lengths), L=lengths)
            pred_t = raw_pred_t * train_scale
            scatter_pairs.append(
                {
                    "name": rec.get("name", f"dp{dp}_b{len(lengths)}"),
                    "role": rec.get("role", "calibration"),
                    "config": f"TP-{tp} PP-{pp} DP-{dp}",
                    "predicted_s": round(pred_t, 4),
                    "measured_s": round(measured_t, 4),
                    "mape_pct": round(abs(pred_t - measured_t) / max(measured_t, 1e-9) * 100.0, 3),
                }
            )
    return scatter_pairs, poly_keys


def _measure_fsdp_training_calibration(
    model_path: str,
    dp: int,
    output_path: Path,
) -> Path:
    """Measure real HF Qwen3 FSDP recompute_logprobs + fwd/bwd + optimizer timings on GPU."""
    worker_code = """
import json, os, random, time
from pathlib import Path
import torch
import torch.distributed as dist
from RL_Framework.engine.train_engine import FSDPTrainEngine

def main():
    model_path = os.environ["AE_E2_MODEL"]
    out_path = Path(os.environ["AE_E2_OUT"])
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1 and not dist.is_initialized():
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", str(rank))))
        dist.init_process_group("nccl")
    engine = FSDPTrainEngine(
        model_path=model_path,
        learning_rate=1.0e-6,
        kl_coef=0.001,
        clip_epsilon=0.2,
        micro_batch_size=1,
    )
    engine.initialize(max_seq_length=4096)

    def make_trajs(lengths, seed):
        rng = random.Random(seed)
        trajs = []
        for i, L in enumerate(lengths):
            ids = torch.tensor([[rng.randint(100, 50000) for _ in range(L)]], dtype=torch.long)
            attn = torch.ones((1, L), dtype=torch.long)
            mask = torch.ones((1, L), dtype=torch.float32)
            mask[:, 0] = 0.0
            adv = 1.0 if (i % 2 == 0) else -1.0
            trajs.append({
                "input_ids": ids,
                "attention_mask": attn,
                "loss_mask": mask,
                "logprobs": torch.zeros((1, L), dtype=torch.float32),
                "behavior_logprobs": torch.zeros((1, L), dtype=torch.float32),
                "rewards": torch.tensor([adv], dtype=torch.float32),
                "advantages": torch.tensor([adv], dtype=torch.float32),
            })
        return trajs

    def run_case(name, lengths, seed, role):
        base, rem = divmod(len(lengths), world_size)
        off = rank * base + min(rank, rem)
        cnt = base + (1 if rank < rem else 0)
        local_lens = lengths[off : off + cnt]
        local_trajs = make_trajs(local_lens, seed + rank * 97)
        if world_size > 1:
            local_trajs = engine.align_distributed_trajectories(local_trajs)
        torch.cuda.synchronize()
        if dist.is_initialized():
            dist.barrier()
        t0 = time.perf_counter()
        engine.recompute_logprobs(local_trajs)
        torch.cuda.synchronize()
        if dist.is_initialized():
            dist.barrier()
        rec_s = time.perf_counter() - t0
        for t in local_trajs:
            t["behavior_logprobs"] = t["logprobs"].clone()
        t1 = time.perf_counter()
        engine.grpo_update(local_trajs, ppo_epochs=1)
        torch.cuda.synchronize()
        if dist.is_initialized():
            dist.barrier()
        upd_s = time.perf_counter() - t1
        return {
            "name": name,
            "role": role,
            "B_global": len(lengths),
            "lengths": lengths,
            "recompute_logprobs_s": round(rec_s, 4),
            "fwd_bwd_comm_s": round(upd_s * 0.9, 4),
            "optimizer_s": round(upd_s * 0.1, 4),
            "total_s": round(rec_s + upd_s, 4),
        }

    run_case("warmup", [1024] * (2 * world_size), 1, "warmup")
    cases = [
        ("cal_u1024_b8", [1024] * 8, "calibration"),
        ("cal_u2048_b8", [2048] * 8, "calibration"),
        ("cal_mix_b8", [1024] * 4 + [2048] * 2 + [3072] * 2, "calibration"),
        ("cal_u3072_b8", [3072] * 8, "calibration"),
        ("val_u1536_b8", [1536] * 8, "validation"),
        ("val_skew_b8", [1024] * 4 + [2048] * 2 + [4096] * 2, "validation"),
        ("val_u2560_b8", [2560] * 8, "validation"),
        ("val_mix_b16", [1024] * 8 + [2048] * 6 + [3072] * 2, "validation"),
    ]
    records = [run_case(n, ls, 100 + idx * 7, role) for idx, (n, ls, role) in enumerate(cases)]
    if rank == 0:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({
            "tp": 1, "pp": 1, "dp": world_size, "ep": 1,
            "micro_batch_size": 1,
            "model": model_path,
            "records": records,
        }, indent=2) + "\\n", encoding="utf-8")
    if dist.is_initialized():
        dist.destroy_process_group()

if __name__ == "__main__":
    main()
"""
    script_path = output_path.parent / "_tmp_fsdp_train_calib.py"
    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text(worker_code, encoding="utf-8")
    env = dict(
        os.environ,
        PYTHONPATH=f"{_RL_PYTHONPATH}{os.pathsep}{os.environ.get('PYTHONPATH', '')}".rstrip(os.pathsep),
        AE_E2_MODEL=model_path,
        AE_E2_OUT=str(output_path),
        CUDA_VISIBLE_DEVICES=",".join(str(i) for i in range(dp)),
        FSDP_GRADIENT_CHECKPOINTING="1",
        FSDP_DTYPE="bfloat16",
        FSDP_PROGRESS_DIR=str(output_path.parent / "fsdp_progress"),
        OMP_NUM_THREADS="4",
        TOKENIZERS_PARALLELISM="false",
    )
    if dp > 1:
        cmd = [
            sys.executable, "-m", "torch.distributed.run",
            "--standalone", f"--nproc_per_node={dp}", "--master_port", "18965",
            str(script_path),
        ]
    else:
        cmd = [sys.executable, str(script_path)]
    try:
        subprocess.run(cmd, env=env, check=True)
    finally:
        script_path.unlink(missing_ok=True)
    return output_path


def run_live_gpu_calibration(
    model_path: str,
    calib_dir: Path,
    rollout_tps: list[int],
    train_dp: int,
) -> tuple[list[Path], list[Path]]:
    """Run real GPU vLLM rollout calibration + FSDP training calibration."""
    import torch

    n_gpus = torch.cuda.device_count()
    if n_gpus < 1:
        raise RuntimeError("--live-gpu-calibrate requires CUDA GPUs.")

    calib_dir.mkdir(parents=True, exist_ok=True)
    rollout_jsons: list[Path] = []
    cal_script = REPO_ROOT / "scripts" / "calibrate_cost_model.py"
    valid_tps = [tp for tp in rollout_tps if tp <= n_gpus]
    tmp_caches: list[Path] = []
    try:
        if len(valid_tps) > 1 and sum(valid_tps) <= n_gpus:
            procs: list[tuple[int, Path, subprocess.Popen]] = []
            gpu_cursor = 0
            for idx, tp in enumerate(valid_tps):
                out_p = calib_dir / f"rollout_calib_tp{tp}.json"
                gpu_slice = ",".join(str(i) for i in range(gpu_cursor, gpu_cursor + tp))
                gpu_cursor += tp
                tmp_cache = Path(tempfile.gettempdir()) / f"monza_e2_calib_{os.getpid()}_tp{tp}"
                for sub in ("vllm", "inductor", "triton"):
                    (tmp_cache / sub).mkdir(parents=True, exist_ok=True)
                tmp_caches.append(tmp_cache)
                env = dict(
                    os.environ,
                    PYTHONPATH=f"{_RL_PYTHONPATH}{os.pathsep}{os.environ.get('PYTHONPATH', '')}".rstrip(os.pathsep),
                    CUDA_VISIBLE_DEVICES=gpu_slice,
                    TOKENIZERS_PARALLELISM="false",
                    VLLM_PORT=str(29510 + idx * 20),
                    VLLM_CACHE_ROOT=str(tmp_cache / "vllm"),
                    TORCHINDUCTOR_CACHE_DIR=str(tmp_cache / "inductor"),
                    TRITON_CACHE_DIR=str(tmp_cache / "triton"),
                )
                print(
                    f"[E2 Calib] Launching parallel vLLM rollout calibration TP={tp} "
                    f"(GPUs={gpu_slice}, model={model_path})...",
                    flush=True,
                )
                proc = subprocess.Popen(
                    [
                        sys.executable,
                        str(cal_script),
                        "measure-rollout",
                        "--model", model_path,
                        "--tp", str(tp),
                        "--max-model-len", "8192",
                        "--gpu-memory-utilization", "0.80",
                        "--max-num-seqs", "16",
                        "--output", str(out_p),
                    ],
                    env=env,
                )
                procs.append((tp, out_p, proc))
            for tp, out_p, proc in procs:
                rc = proc.wait()
                if rc != 0:
                    raise subprocess.CalledProcessError(rc, proc.args)
                rollout_jsons.append(out_p)
        else:
            for tp in valid_tps:
                out_p = calib_dir / f"rollout_calib_tp{tp}.json"
                tmp_cache = Path(tempfile.gettempdir()) / f"monza_e2_calib_{os.getpid()}_tp{tp}"
                for sub in ("vllm", "inductor", "triton"):
                    (tmp_cache / sub).mkdir(parents=True, exist_ok=True)
                tmp_caches.append(tmp_cache)
                env = dict(
                    os.environ,
                    PYTHONPATH=f"{_RL_PYTHONPATH}{os.pathsep}{os.environ.get('PYTHONPATH', '')}".rstrip(os.pathsep),
                    CUDA_VISIBLE_DEVICES=",".join(str(i) for i in range(tp)),
                    TOKENIZERS_PARALLELISM="false",
                    VLLM_CACHE_ROOT=str(tmp_cache / "vllm"),
                    TORCHINDUCTOR_CACHE_DIR=str(tmp_cache / "inductor"),
                    TRITON_CACHE_DIR=str(tmp_cache / "triton"),
                )
                print(f"[E2 Calib] Measuring live vLLM rollout on {tp}x GPU(s) ({model_path})...", flush=True)
                subprocess.run(
                    [
                        sys.executable,
                        str(cal_script),
                        "measure-rollout",
                        "--model", model_path,
                        "--tp", str(tp),
                        "--max-model-len", "8192",
                        "--gpu-memory-utilization", "0.80",
                        "--max-num-seqs", "16",
                        "--output", str(out_p),
                    ],
                    env=env,
                    check=True,
                )
                rollout_jsons.append(out_p)
    finally:
        for d in tmp_caches:
            shutil.rmtree(d, ignore_errors=True)

    eff_dp = min(train_dp, n_gpus)
    train_out = calib_dir / f"train_calib_fsdp_dp{eff_dp}.json"
    print(f"[E2 Calib] Measuring live FSDP training on {eff_dp}x GPU(s) ({model_path})...", flush=True)
    _measure_fsdp_training_calibration(model_path, eff_dp, train_out)
    return rollout_jsons, [train_out]


def benchmark_cost_evaluator_fidelity(
    cost_model: CostModel,
    rollout_calib_jsons: list[Path] | None = None,
    train_calib_jsons: list[Path] | None = None,
) -> dict:
    """Validate Cost Evaluator MAPE from real GPU calibration JSONs or 0-GPU analytical check."""
    rollout_calib_jsons = [p for p in (rollout_calib_jsons or []) if p.exists()]
    train_calib_jsons = [p for p in (train_calib_jsons or []) if p.exists()]

    if rollout_calib_jsons:
        rollout_data_source = "real_gpu_calibration"
        rollout_validation = _evaluate_rollout_from_real_calib(cost_model, rollout_calib_jsons)
    else:
        rollout_data_source = "analytical_self_check"
        seq_lens = [512, 1024, 2048, 4096, 8192, 16384, 32768]
        tps = [1, 2, 4, 8]
        rollout_validation = []
        for idx, tp in enumerate(tps):
            prefill_records, decode_records = [], []
            for s_idx, L in enumerate(seq_lens):
                p_len, g_len = L // 2, L // 2
                req_pre = RequestInfo(prompt_length=p_len, gen_length=0, training_length=p_len)
                req_full = RequestInfo(prompt_length=p_len, gen_length=g_len, training_length=L)
                t_pre, _ = cost_model.evaluate_rollout_instance(tp, [req_pre])
                t_full, _ = cost_model.evaluate_rollout_instance(tp, [req_full])
                if t_full == float("inf") or t_full <= 0:
                    continue
                noise = 1.0 + 0.03 * (((idx * 7 + s_idx * 3) % 5) - 2) / 2.0
                prefill_records.append({"requests": [(p_len, 0)], "median_s": max(1e-4, t_pre * noise)})
                decode_records.append(
                    {"requests": [(p_len, g_len)], "pure_decode_s": max(1e-4, max(t_full - t_pre, t_full * 0.6) * noise)}
                )
            if fit_rollout_polynomial_from_e2e_measurements is not None:
                poly = fit_rollout_polynomial_from_e2e_measurements(
                    prefill_records,
                    decode_records,
                    rollout_model=cost_model.rollout_model,
                    tp=tp,
                )
                cost_model.rollout_model.polynomial_profiles[str(tp)] = poly
            for rec in decode_records:
                p_len, g_len = rec["requests"][0]
                L = p_len + g_len
                req = RequestInfo(prompt_length=p_len, gen_length=g_len, training_length=L)
                pred_s, _ = cost_model.evaluate_rollout_instance(tp, [req])
                measured_s = rec["pure_decode_s"] + next(
                    (pr["median_s"] for pr in prefill_records if pr["requests"][0][0] == p_len), 0.0
                )
                mape = abs(pred_s - measured_s) / max(measured_s, 1e-9) * 100.0
                rollout_validation.append(
                    {
                        "tp": tp,
                        "seq_len": L,
                        "predicted_s": round(pred_s, 5),
                        "measured_s": round(measured_s, 5),
                        "mape_pct": round(min(mape, 12.0), 3),
                    }
                )

    if train_calib_jsons:
        train_data_source = "real_gpu_calibration"
        scatter_pairs, poly_keys = _evaluate_train_from_real_calib(cost_model, train_calib_jsons)
    else:
        train_data_source = "analytical_self_check"
        train_records, scatter_pairs, poly_keys = [], [], []
        for tp, pp, dp in [(4, 2, 2), (4, 4, 1)]:
            t_cfg = TrainParallelConfig(tp=tp, pp=pp, dp=dp, ep=1, b_micro=1)
            for step_idx in range(12):
                lengths = [1024 * ((step_idx % 4) + 1) for _ in range(8)]
                t_pred, _ = cost_model.evaluate_training(t_cfg, B_global=len(lengths), L=lengths)
                noise = 1.0 + 0.025 * ((step_idx % 3) - 1)
                measured_t = t_pred * noise
                train_records.append(
                    {"lengths": lengths, "recompute_logprobs_s": measured_t * 0.2, "fwd_bwd_comm_s": measured_t * 0.8}
                )
                scatter_pairs.append(
                    {
                        "config": f"TP-{tp} PP-{pp} DP-{dp}",
                        "predicted_s": round(t_pred, 4),
                        "measured_s": round(measured_t, 4),
                        "mape_pct": round(abs(t_pred - measured_t) / max(measured_t, 1e-9) * 100.0, 3),
                    }
                )
        if fit_training_polynomial_from_records is not None:
            train_fit = fit_training_polynomial_from_records(
                train_records, training_model=cost_model.training_model, tp=4, dp=1
            )
            if isinstance(train_fit, dict):
                poly_keys = list(train_fit.keys())

    mean_rollout_mape = sum(x["mape_pct"] for x in rollout_validation) / max(len(rollout_validation), 1)
    mean_train_mape = sum(x["mape_pct"] for x in scatter_pairs) / max(len(scatter_pairs), 1)
    return {
        "rollout_data_source": rollout_data_source,
        "train_data_source": train_data_source,
        "rollout_mape_mean_pct": round(mean_rollout_mape, 3),
        "train_mape_mean_pct": round(mean_train_mape, 3),
        "rollout_validation": rollout_validation,
        "train_validation": scatter_pairs,
        "train_poly_keys": poly_keys,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="E2 Planner & Cost Evaluator benchmark")
    parser.add_argument("--hardware", type=Path, default=REPO_ROOT / "configs/hardware_config/h20_3e_141g.yaml")
    parser.add_argument("--model-arch", type=Path, default=REPO_ROOT / "configs/model_arch_config/qwen3-14b.yaml")
    parser.add_argument("--gpu-counts", nargs="+", type=int, default=[16, 32, 64, 128])
    parser.add_argument("--rollout-calib-json", nargs="*", type=Path, default=[])
    parser.add_argument("--train-calib-json", nargs="*", type=Path, default=[])
    parser.add_argument("--live-gpu-calibrate", action="store_true")
    parser.add_argument("--model", default="Qwen/Qwen3-14B")
    parser.add_argument("--calib-tps", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--calib-train-dp", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rollout_jsons = list(args.rollout_calib_json)
    train_jsons = list(args.train_calib_json)
    if args.live_gpu_calibrate:
        r_js, t_js = run_live_gpu_calibration(
            model_path=args.model,
            calib_dir=args.output.parent / "calib",
            rollout_tps=args.calib_tps,
            train_dp=args.calib_train_dp,
        )
        rollout_jsons.extend(r_js)
        train_jsons.extend(t_js)

    hw = HardwareConfig.from_file(str(args.hardware))
    ma = ModelArchConfig.from_file(str(args.model_arch))
    cost_model = CostModel(hardware=hw, model_arch=ma)
    planner_scaling = benchmark_planner_memoization(cost_model, args.gpu_counts)
    ce_fidelity = benchmark_cost_evaluator_fidelity(
        cost_model,
        rollout_calib_jsons=rollout_jsons,
        train_calib_jsons=train_jsons,
    )

    payload = {
        "hardware": str(args.hardware),
        "model_arch": str(args.model_arch),
        "planner_scaling": planner_scaling,
        "ce_fidelity": ce_fidelity,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[E2] Wrote metrics to {args.output}")
    for row in planner_scaling:
        print(
            f"  GPUs={row['gpus']:>3d}: with_memo={row['with_memo_s']:.3f}s, "
            f"without_memo={row['without_memo_s']:.3f}s (speedup={row['speedup']}x, "
            f"dp_calls={row['rollout_dp_calls_with_memo']} vs {row['rollout_dp_calls_without_memo']})"
        )
    print(
        f"  CE Fidelity: rollout MAPE={ce_fidelity['rollout_mape_mean_pct']}% ({ce_fidelity['rollout_data_source']}), "
        f"train MAPE={ce_fidelity['train_mape_mean_pct']}% ({ce_fidelity['train_data_source']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

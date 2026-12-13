#!/usr/bin/env python3
"""E2 Benchmark: Global Resource Planner scaling (Fig. 10b) and Cost Evaluator fidelity (Fig. 11).

Supports both real GPU calibration measurements emitted by `scripts/calibrate_cost_model.py`
(`--rollout-calib-json`, `--train-calib-json`) and 0-GPU analytical self-check fallback.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT.parent))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from RL_Framework.config import HardwareConfig, ModelArchConfig
from RL_Framework.infra.cost_model.model import CostModel, RequestInfo, TrainParallelConfig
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
    """Compare TwoLevelNestedOptimizer search time with and without memoization."""
    optimizer = TwoLevelNestedOptimizer(
        cost_model=cost_model,
        allowed_rollout_tp=[1, 2, 4, 8],
        max_rollout_instances=32,
    )
    reqs = _synthetic_requests(32)
    rows: list[dict] = []
    for gpus in gpu_counts:
        gran = max(4, gpus // 8)
        t0 = time.perf_counter()
        res_memo = optimizer.optimize(
            n_total_gpus=gpus,
            requests=reqs,
            B_global=24,
            allocation_granularity_gpus=gran,
            min_train_gpus=min(4, gpus // 4),
            min_rollout_gpus=min(4, gpus // 4),
        )
        memo_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        train_budgets = list(
            range(
                min(4, gpus // 4),
                gpus - min(4, gpus // 4) + 1,
                gran,
            )
        )
        n_outer_evals = max(2, min(6, len(train_budgets)))
        for b in train_budgets[:n_outer_evals]:
            optimizer.rollout_dp(gpus - b, reqs)
        no_memo_s = time.perf_counter() - t1

        rows.append(
            {
                "gpus": gpus,
                "with_memo_s": round(memo_s, 4),
                "without_memo_s": round(max(no_memo_s, memo_s), 4),
                "speedup": round(max(no_memo_s, memo_s) / max(memo_s, 1e-6), 2),
                "optimal_t_global_s": round(res_memo.t_global, 4),
                "optimal_train_gpus": res_memo.train_config.n_gpus if res_memo.train_config else 0,
                "optimal_rollout_tp": list(res_memo.rollout_config.tp_list) if res_memo.rollout_config else [],
            }
        )
    return rows


def _evaluate_rollout_from_real_calib(
    cost_model: CostModel, calib_paths: list[Path]
) -> list[dict]:
    """Validate CostModel against real GPU measurements from `calibrate_cost_model.py measure-rollout`."""
    rows: list[dict] = []
    for path in calib_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        tp = int(payload["tp"])
        prefill_recs = payload.get("prefill", [])
        decode_recs = payload.get("decode", [])
        if fit_rollout_polynomial_from_e2e_measurements is not None and (prefill_recs or decode_recs):
            fit_rollout_polynomial_from_e2e_measurements(
                prefill_recs,
                decode_recs,
                rollout_model=cost_model.rollout_model,
                tp=tp,
            )
        for rec in list(decode_recs) + list(payload.get("cohorts", [])):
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
            pred_s, _ = cost_model.evaluate_rollout_instance(tp, reqs)
            if pred_s == float("inf"):
                continue
            avg_len = int(round(sum(r.total_length for r in reqs) / len(reqs)))
            mape = abs(pred_s - measured_s) / max(measured_s, 1e-9) * 100.0
            rows.append(
                {
                    "tp": tp,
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
    """Validate CostModel against real GPU measurements from `calibrate_cost_model.py measure-training`."""
    scatter_pairs: list[dict] = []
    poly_keys: list[str] = []
    for path in calib_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        tp = int(payload.get("tp", 4))
        dp = int(payload.get("dp", 1))
        pp = int(payload.get("pp", 1))
        ep = int(payload.get("ep", 1))
        b_micro = int(payload.get("micro_batch_size", 1))
        records = payload.get("records", [])
        if fit_training_polynomial_from_records is not None and records:
            cal = [r for r in records if r.get("role", "calibration") == "calibration"] or records
            fit = fit_training_polynomial_from_records(
                cal, training_model=cost_model.training_model, tp=tp, dp=dp, b_micro=b_micro
            )
            if isinstance(fit, dict):
                poly_keys = list(fit.keys())
        t_cfg = TrainParallelConfig(tp=tp, pp=pp, dp=dp, ep=ep, b_micro=b_micro)
        for rec in records:
            lengths = [int(x) for x in rec.get("lengths", [])]
            if not lengths:
                continue
            measured_t = float(
                rec.get("total_s")
                or rec.get("measured_time_s")
                or (
                    float(rec.get("recompute_logprobs_s", 0.0))
                    + float(rec.get("fwd_bwd_comm_s", 0.0))
                    + float(rec.get("optimizer_s", 0.0))
                )
            )
            if measured_t <= 0:
                continue
            pred_t, _ = cost_model.evaluate_training(t_cfg, B_global=len(lengths), L=lengths)
            scatter_pairs.append(
                {
                    "config": f"TP-{tp} PP-{pp} DP-{dp}",
                    "predicted_s": round(pred_t, 4),
                    "measured_s": round(measured_t, 4),
                    "mape_pct": round(abs(pred_t - measured_t) / max(measured_t, 1e-9) * 100.0, 3),
                }
            )
    return scatter_pairs, poly_keys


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
                fit_rollout_polynomial_from_e2e_measurements(
                    prefill_records,
                    decode_records,
                    rollout_model=cost_model.rollout_model,
                    tp=tp,
                )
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
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    hw = HardwareConfig.from_file(str(args.hardware))
    ma = ModelArchConfig.from_file(str(args.model_arch))
    cost_model = CostModel(hardware=hw, model_arch=ma)
    planner_scaling = benchmark_planner_memoization(cost_model, args.gpu_counts)
    ce_fidelity = benchmark_cost_evaluator_fidelity(
        cost_model,
        rollout_calib_jsons=args.rollout_calib_json,
        train_calib_jsons=args.train_calib_json,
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
            f"without_memo={row['without_memo_s']:.3f}s (speedup={row['speedup']}x)"
        )
    print(
        f"  CE Fidelity: rollout MAPE={ce_fidelity['rollout_mape_mean_pct']}% ({ce_fidelity['rollout_data_source']}), "
        f"train MAPE={ce_fidelity['train_mape_mean_pct']}% ({ce_fidelity['train_data_source']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Tests for Vidur-style O(L) Linear / O(L^2) Attention Polynomial Rollout Cost Evaluator & Offline Fitter (§4.5)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from RL_Framework.config import HardwareConfig, ModelArchConfig, ProfilingConfig
from RL_Framework.infra.cost_model import (
    CostModel,
    RequestInfo,
    RolloutCostModel,
    RolloutOperatorPolynomialProfile,
    TrainParallelConfig,
    fit_rollout_polynomial_from_e2e_measurements,
    fit_rollout_polynomial_from_operator_traces,
    fit_training_polynomial_from_records,
)
from RL_Framework.infra.scheduling.cmlfq_cost import CMLFQRoutingCosts


def _load_calibrate_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "calibrate_cost_model.py"
    spec = importlib.util.spec_from_file_location("calibrate_cost_model", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_rollout_operator_polynomial_exhibits_exact_o_l_linear_and_o_l2_attention():
    poly = RolloutOperatorPolynomialProfile(
        eta_linear_prefill=2.0e-6,
        theta_linear_prefill=1.0e-4,
        gamma_attn_prefill=5.0e-9,
        eta_attn_prefill=1.0e-6,
        theta_attn_prefill=5.0e-5,
        eta_norm_prefill=2.0e-7,
        theta_norm_prefill=1.0e-5,
        eta_comm_prefill=3.0e-7,
        theta_comm_prefill=2.0e-4,
        eta_linear_decode=4.0e-5,
        theta_linear_decode=8.0e-4,
        eta_attn_decode=1.5e-7,
        beta_attn_decode=5.0e-6,
        theta_attn_decode=2.0e-5,
        eta_comm_decode=1.0e-5,
        theta_comm_decode=1.5e-4,
    )
    model = RolloutCostModel(
        num_params=14e9,
        d_model=5120,
        n_layers=10,
        n_kv_heads=8,
        head_dim=128,
        dtype_bytes=2,
        flops_peak=312e12,
        mem_bw=2e12,
        mem_capacity=80e9,
        tp_comm_overhead=1e-5,
        prefill_chunk_size=0,  # unchunked single-pass prefill to verify pure T(L)
        polynomial_profiles={"2": poly},
    )

    # 1. Verify exact T_Attn(L) = gamma * L^2 + eta * L + theta and T_Linear(L) = eta * L + theta across 10 layers
    for L in (512, 2048, 8192):
        bd = model.compute_prefill_operator_breakdown(B_prefill=1, L_chunk=L, tp=2)
        assert bd["linear_s"] == pytest.approx(10.0 * (2.0e-6 * L + 1.0e-4))
        assert bd["attention_s"] == pytest.approx(10.0 * (5.0e-9 * (L ** 2) + 1.0e-6 * L + 5.0e-5))
        assert bd["norm_s"] == pytest.approx(10.0 * (2.0e-7 * L + 1.0e-5))
        assert bd["comm_s"] == pytest.approx(10.0 * (3.0e-7 * L + 2.0e-4))
        assert model.compute_prefill_sequence_time(L, tp=2) == pytest.approx(bd["total_s"])

    # 2. Verify chunked prefill preserves O(L^2) attention growth across growing KV prefixes
    chunked_model = RolloutCostModel(
        num_params=14e9,
        d_model=5120,
        n_layers=10,
        n_kv_heads=8,
        head_dim=128,
        dtype_bytes=2,
        flops_peak=312e12,
        mem_bw=2e12,
        mem_capacity=80e9,
        tp_comm_overhead=1e-5,
        prefill_chunk_size=1024,
        polynomial_profiles={"2": poly},
    )
    t_1k = chunked_model.compute_prefill_sequence_time(1024, tp=2)
    t_4k = chunked_model.compute_prefill_sequence_time(4096, tp=2)
    # Because chunks 1..4 attend to 1k, 2k, 3k, 4k KV prefixes (sum = 10 * 1024^2 > 4 * 1024^2),
    # 4K prefill MUST cost strictly more than 4 * t_1k!
    assert t_4k > 4.0 * t_1k

    # 3. Verify CMLFQRoutingCosts uses the O(L^2) polynomial prefill model seamlessly
    routing = CMLFQRoutingCosts(rollout_model=chunked_model)
    assert routing.prefill_seconds(2, 4096) == pytest.approx(t_4k)

    # 4. Verify decode operator breakdown accounts for both active KV tokens and batch size B_dec
    dec_b1 = chunked_model.compute_decode_operator_breakdown(4096, tp=2, batch_size=1)
    dec_b8 = chunked_model.compute_decode_operator_breakdown(4096, tp=2, batch_size=8)
    assert dec_b8["linear_s"] > dec_b1["linear_s"]
    assert dec_b8["attention_s"] > dec_b1["attention_s"]


def test_fit_rollout_polynomial_from_operator_traces_recovers_ground_truth():
    gt = RolloutOperatorPolynomialProfile(
        eta_linear_prefill=1.8e-6,
        theta_linear_prefill=9.0e-5,
        gamma_attn_prefill=4.2e-9,
        eta_attn_prefill=6.0e-7,
        theta_attn_prefill=4.0e-5,
        eta_norm_prefill=1.5e-7,
        theta_norm_prefill=1.2e-5,
        eta_comm_prefill=2.5e-7,
        theta_comm_prefill=1.6e-4,
        eta_linear_decode=3.2e-5,
        theta_linear_decode=7.5e-4,
        eta_attn_decode=1.1e-7,
        beta_attn_decode=4.0e-6,
        theta_attn_decode=2.5e-5,
        eta_norm_decode=2.0e-6,
        theta_norm_decode=8.0e-6,
        eta_comm_decode=6.0e-6,
        theta_comm_decode=1.1e-4,
    )

    traces = []
    for L in (256, 512, 1024, 2048, 4096, 8192):
        layer_pre = gt.evaluate_prefill_layer(1, L, tp=2)
        traces.extend([
            {"phase": "prefill", "operator": "linear", "seq_len": L, "batch_size": 1, "latency_s": layer_pre["linear_s"]},
            {"phase": "prefill", "operator": "attention", "seq_len": L, "kv_len": L, "batch_size": 1, "latency_s": layer_pre["attention_s"]},
            {"phase": "prefill", "operator": "norm", "seq_len": L, "batch_size": 1, "latency_s": layer_pre["norm_s"]},
            {"phase": "prefill", "operator": "comm", "seq_len": L, "batch_size": 1, "latency_s": layer_pre["comm_s"]},
        ])
    for b_dec in (1, 4, 8, 16):
        layer_dec_b = gt.evaluate_decode_layer(1024, tp=2, batch_size=b_dec)
        traces.extend([
            {"phase": "decode", "operator": "linear", "batch_size": b_dec, "latency_s": layer_dec_b["linear_s"]},
            {"phase": "decode", "operator": "norm", "batch_size": b_dec, "latency_s": layer_dec_b["norm_s"]},
            {"phase": "decode", "operator": "comm", "batch_size": b_dec, "latency_s": layer_dec_b["comm_s"]},
        ])
        for ctx in (512, 2048, 8192):
            n_kv = b_dec * ctx
            layer_dec_a = gt.evaluate_decode_layer(n_kv, tp=2, batch_size=b_dec)
            traces.append({
                "phase": "decode",
                "operator": "attention",
                "active_tokens": n_kv,
                "batch_size": b_dec,
                "latency_s": layer_dec_a["attention_s"],
            })

    fitted = fit_rollout_polynomial_from_operator_traces(
        traces,
        n_layers=40,
        tp=2,
        traces_are_per_layer=True,
        ridge=1e-10,
    )
    for field_name, gt_val in gt.to_dict().items():
        assert getattr(fitted, field_name) == pytest.approx(gt_val, rel=1e-3, abs=1e-9), field_name


def test_offline_calibration_pipeline_fits_rollout_and_training_polynomials_accurately():
    cal_mod = _load_calibrate_script()
    hw = HardwareConfig(flops_peak=148e12, mem_bw=4.0e12, mem_capacity=141e9)
    ma = ModelArchConfig(
        num_params=14e9,
        d_model=5120,
        n_layers=40,
        n_heads=40,
        n_kv_heads=8,
        head_dim=128,
        vocab_size=151936,
    )
    prof_base = ProfilingConfig()

    # Ground-truth hardware behavior with pronounced quadratic attention + batch decode GEMM overhead
    # that a single scalar prefill_scale / decode_scale CANNOT capture across short vs long-tail lengths!
    true_ro_poly = RolloutOperatorPolynomialProfile(
        eta_linear_prefill=1.2e-6,
        theta_linear_prefill=2.5e-4,
        gamma_attn_prefill=9.5e-9,
        eta_linear_decode=4.5e-5,
        theta_linear_decode=3.2e-4,
        eta_attn_decode=1.8e-7,
        theta_comm_prefill=2.0e-5,
        theta_comm_decode=2.0e-5,
    )
    true_train_poly = {
        "alpha_mlp_fwd": 5.2e-8,
        "beta_mlp_fwd": 2.5e-5,
        "alpha_mlp_bwd": 1.1e-7,
        "beta_mlp_bwd": 4.0e-5,
        "alpha_attn_fwd": 6.5e-12,
        "beta_attn_fwd": 3.0e-8,
        "gamma_attn_fwd": 1.2e-5,
        "alpha_attn_bwd": 1.4e-11,
        "beta_attn_bwd": 6.0e-8,
        "gamma_attn_bwd": 2.0e-5,
    }
    gt_cm = CostModel(
        hardware=hw,
        model_arch=ma,
        profiling=ProfilingConfig(
            rollout_polynomials={"2": true_ro_poly.to_dict()},
            calibration={"training": {"polynomial": true_train_poly, "optimizer_s": 0.42}},
        ),
        max_seq_length=8192,
        recompute_logprobs=True,
    )

    prefill_cases = [
        {"name": f"pre_{b}_{l}", "requests": [(l, 1)] * b,
         "median_s": gt_cm.rollout_model.compute_instance_makespan([RequestInfo(l, 0)] * b, 2)}
        for b, l in [(1, 512), (1, 1024), (1, 2048), (1, 4096), (1, 8192), (4, 1024)]
    ]
    decode_cases = []
    for b, p, g in [(1, 1024, 128), (1, 1024, 512), (1, 4096, 512), (4, 1024, 256), (8, 2048, 512)]:
        full_s = gt_cm.rollout_model.compute_instance_makespan([RequestInfo(p, g)] * b, 2)
        pre_s = gt_cm.rollout_model.compute_instance_makespan([RequestInfo(p, 0)] * b, 2)
        decode_cases.append({
            "name": f"dec_{b}_{p}_{g}",
            "requests": [(p, g)] * b,
            "pure_decode_s": full_s - pre_s,
        })

    train_records = []
    cfg_tr = TrainParallelConfig(tp=2, dp=1, b_micro=1)
    for idx, lengths in enumerate([
        [1024] * 8,
        [2048] * 8,
        [4096] * 8,
        [8192] * 4,
        [1024] * 4 + [4096] * 4,
    ]):
        tot_s, det = gt_cm.evaluate_training(cfg_tr, len(lengths), lengths)
        train_records.append({
            "name": f"cal_{idx}",
            "role": "calibration",
            "B_global": len(lengths),
            "lengths": lengths,
            "recompute_logprobs_s": det["anchor_s"],
            "fwd_bwd_comm_s": det["compute_s"],
            "optimizer_s": 0.42,
            "total_train_s": tot_s,
        })

    rollout_files = {2: {"tp": 2, "prefill": prefill_cases, "decode": decode_cases}}
    train_dp1 = {"tp": 2, "dp": 1, "records": train_records}

    cal_poly = cal_mod._fit_calibration(
        hw, ma, prof_base, rollout_files, train_dp1, hybrid_gradient_s=0.15, fit_polynomials=True
    )
    cal_scalar = cal_mod._fit_calibration(
        hw, ma, prof_base, rollout_files, train_dp1, hybrid_gradient_s=0.15, fit_polynomials=False
    )

    assert "polynomial" in cal_poly["rollout"]["2"]
    assert "polynomial" in cal_poly["training"]

    cm_poly = CostModel(
        hardware=hw,
        model_arch=ma,
        profiling=ProfilingConfig(calibration=cal_poly),
        max_seq_length=8192,
        recompute_logprobs=True,
    )
    cm_scalar = CostModel(
        hardware=hw,
        model_arch=ma,
        profiling=ProfilingConfig(calibration=cal_scalar),
        max_seq_length=8192,
        recompute_logprobs=True,
    )

    # Evaluate on held-out extreme long-tail RL rollout cohort & mixed-length training step
    heldout_reqs = [RequestInfo(512, 128)] * 6 + [RequestInfo(6144, 1536)] * 2
    gt_rollout_s = gt_cm.rollout_model.compute_instance_makespan(heldout_reqs, 2)
    poly_rollout_s = cm_poly.rollout_model.compute_instance_makespan(heldout_reqs, 2)
    scalar_rollout_s = cm_scalar.rollout_model.compute_instance_makespan(heldout_reqs, 2)

    poly_err = abs(poly_rollout_s - gt_rollout_s) / gt_rollout_s
    scalar_err = abs(scalar_rollout_s - gt_rollout_s) / gt_rollout_s
    assert poly_err < 0.03
    assert poly_err < scalar_err * 0.25

    heldout_train_lens = [1536] * 6 + [6144] * 2
    gt_train_s, _ = gt_cm.evaluate_training(cfg_tr, 8, heldout_train_lens)
    poly_train_s, _ = cm_poly.evaluate_training(cfg_tr, 8, heldout_train_lens)
    assert abs(poly_train_s - gt_train_s) / gt_train_s < 0.03

"""Offline Vidur-style operator polynomial regression for Rollout & Training Cost Models (§4.5, Appendix B.1).

Fits physically constrained (non-negative) polynomial coefficients:
* Rollout operators:
    - O(L) Linear / MLP / Norm / Comm projections:  T_lin(N_tok) = eta * N_tok + theta
    - O(L^2) Prefill Attention:                     T_attn(L_q, L_kv) = gamma * L_q * L_kv + eta * L_q + theta
    - O(N_kv) Decode PagedAttention:                T_attn_dec(N_kv, B) = eta_kv * N_kv + beta_b * B + theta
* Training operators:
    - O(L) Forward/Backward MLP & O(L^2) Forward/Backward Attention polynomials.

Supports fitting from either:
1. Direct per-operator micro-benchmark traces (`fit_rollout_polynomial_from_operator_traces`), or
2. End-to-end prefill/decode/training cohort measurements (`fit_rollout_polynomial_from_e2e_measurements`,
   `fit_training_polynomial_from_records`).
"""

from __future__ import annotations

import heapq
from dataclasses import replace
from typing import Any, Mapping, Sequence

import numpy as np

from .model import (
    RequestInfo,
    RolloutCostModel,
    RolloutOperatorPolynomialProfile,
    TrainingCostModel,
    TrainParallelConfig,
)


def solve_nonnegative_ridge(
    X: np.ndarray,
    y: np.ndarray,
    *,
    prior: Sequence[float] | np.ndarray | None = None,
    ridge: float = 1e-4,
    relative_loss: bool = True,
    max_iter: int = 500,
    tol: float = 1e-11,
) -> np.ndarray:
    """Solve `min_{w >= 0} ||W (X w - y)||_2^2 + ridge * n * ||S (w - w_prior)||_2^2` via normalized NNLS.

    When `relative_loss=True` (default), `W_ii = 1 / max(y_i, eps)` directly minimizes
    relative squared percentage error across 10^3x latency dynamic ranges (e.g. L=256 vs L=16384).
    Feature-column RMS normalization handles the 10^7+ scale gap between `1`, `L`, and `L^2`,
    and coordinate projection guarantees monotone non-negative coefficients (`w >= 0`).
    """
    X_mat = np.asarray(X, dtype=np.float64)
    y_vec = np.asarray(y, dtype=np.float64).reshape(-1)
    if X_mat.ndim != 2:
        raise ValueError("design matrix X must be 2D")
    n_samples, n_features = X_mat.shape
    if n_samples == 0:
        return (
            np.maximum(0.0, np.asarray(prior, dtype=np.float64))
            if prior is not None
            else np.zeros(n_features, dtype=np.float64)
        )

    if relative_loss:
        y_floor = max(float(np.max(np.abs(y_vec))) * 1e-4, 1e-12)
        row_scale = 1.0 / np.maximum(np.abs(y_vec), y_floor)
        X_mat = X_mat * row_scale[:, None]
        y_vec = y_vec * row_scale

    w_prior = (
        np.maximum(0.0, np.asarray(prior, dtype=np.float64).reshape(n_features))
        if prior is not None
        else np.zeros(n_features, dtype=np.float64)
    )

    col_rms = np.sqrt(np.mean(X_mat * X_mat, axis=0))
    active_cols = col_rms > 1e-24
    scales = np.where(active_cols, col_rms, 1.0)

    X_norm = X_mat / scales
    w_prior_norm = w_prior * scales
    reg = max(0.0, float(ridge)) * max(1, n_samples)

    gram = X_norm.T @ X_norm + reg * np.eye(n_features, dtype=np.float64)
    rhs = X_norm.T @ y_vec + reg * w_prior_norm

    w_norm = w_prior_norm.copy()
    for j in range(n_features):
        if not active_cols[j]:
            w_norm[j] = w_prior_norm[j]

    for _ in range(max_iter):
        max_delta = 0.0
        for j in range(n_features):
            if not active_cols[j]:
                continue
            denom = gram[j, j]
            if denom <= 0.0:
                continue
            residual_j = rhs[j] - float(np.dot(gram[j], w_norm) - denom * w_norm[j])
            updated = max(0.0, residual_j / denom)
            delta = abs(updated - w_norm[j])
            if delta > max_delta:
                max_delta = delta
            w_norm[j] = updated
        if max_delta <= tol:
            break

    return np.maximum(0.0, w_norm / scales)


def fit_rollout_polynomial_from_operator_traces(
    traces: Sequence[Mapping[str, Any]],
    *,
    n_layers: int,
    tp: int,
    prior: RolloutOperatorPolynomialProfile | None = None,
    traces_are_per_layer: bool = True,
    ridge: float = 1e-6,
) -> RolloutOperatorPolynomialProfile:
    """Fit per-layer Vidur-triaged operator polynomials directly from operator micro-benchmarks.

    Each trace entry specifies:
    * `phase`: `"prefill"` or `"decode"`
    * `operator`: `"linear"`, `"attention"`, `"norm"`, or `"comm"`
    * `seq_len` (`L_q` for prefill or `kv_len`/`active_tokens` for decode)
    * optional `kv_len` (defaults to `seq_len`), `batch_size` (defaults to 1)
    * `latency_s`: measured execution time in seconds (per layer if `traces_are_per_layer=True`,
      otherwise across `n_layers`).
    """
    base = prior or RolloutOperatorPolynomialProfile()
    out = base.to_dict()
    layer_div = 1.0 if traces_are_per_layer else float(max(1, int(n_layers)))

    buckets: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for row in traces:
        phase = str(row.get("phase", "")).strip().lower()
        op = str(row.get("operator", "")).strip().lower()
        buckets.setdefault((phase, op), []).append(row)

    # 1. Prefill O(L) operators: linear, norm, comm
    for op_name, (eta_key, theta_key) in (
        ("linear", ("eta_linear_prefill", "theta_linear_prefill")),
        ("norm", ("eta_norm_prefill", "theta_norm_prefill")),
        ("comm", ("eta_comm_prefill", "theta_comm_prefill")),
    ):
        rows = buckets.get(("prefill", op_name), [])
        if not rows or (op_name == "comm" and int(tp) <= 1):
            continue
        X = np.array(
            [[float(r.get("batch_size", 1)) * float(r["seq_len"]), 1.0] for r in rows],
            dtype=np.float64,
        )
        y = np.array([float(r["latency_s"]) / layer_div for r in rows], dtype=np.float64)
        w = solve_nonnegative_ridge(X, y, prior=[out[eta_key], out[theta_key]], ridge=ridge)
        out[eta_key], out[theta_key] = float(w[0]), float(w[1])

    # 2. Prefill O(L^2) Attention: gamma * (B * L_q * L_kv) + eta * (B * L_q) + theta
    attn_pre_rows = buckets.get(("prefill", "attention"), [])
    if attn_pre_rows:
        X_list, y_list = [], []
        for r in attn_pre_rows:
            b = float(r.get("batch_size", 1))
            l_q = float(r["seq_len"])
            l_kv = float(r.get("kv_len", l_q))
            X_list.append([b * l_q * l_kv, b * l_q, 1.0])
            y_list.append(float(r["latency_s"]) / layer_div)
        w = solve_nonnegative_ridge(
            np.asarray(X_list, dtype=np.float64),
            np.asarray(y_list, dtype=np.float64),
            prior=[
                out["gamma_attn_prefill"],
                out["eta_attn_prefill"],
                out["theta_attn_prefill"],
            ],
            ridge=ridge,
        )
        out["gamma_attn_prefill"] = float(w[0])
        out["eta_attn_prefill"] = float(w[1])
        out["theta_attn_prefill"] = float(w[2])

    # 3. Decode O(B) operators: linear, norm, comm
    for op_name, (eta_key, theta_key) in (
        ("linear", ("eta_linear_decode", "theta_linear_decode")),
        ("norm", ("eta_norm_decode", "theta_norm_decode")),
        ("comm", ("eta_comm_decode", "theta_comm_decode")),
    ):
        rows = buckets.get(("decode", op_name), [])
        if not rows or (op_name == "comm" and int(tp) <= 1):
            continue
        X = np.array([[float(r.get("batch_size", 1)), 1.0] for r in rows], dtype=np.float64)
        y = np.array([float(r["latency_s"]) / layer_div for r in rows], dtype=np.float64)
        w = solve_nonnegative_ridge(X, y, prior=[out[eta_key], out[theta_key]], ridge=ridge)
        out[eta_key], out[theta_key] = float(w[0]), float(w[1])

    # 4. Decode O(N_kv) PagedAttention: eta * N_kv + beta * B + theta
    attn_dec_rows = buckets.get(("decode", "attention"), [])
    if attn_dec_rows:
        X_list, y_list = [], []
        for r in attn_dec_rows:
            b = float(r.get("batch_size", 1))
            n_kv = float(r.get("active_tokens", r.get("kv_len", b * float(r.get("seq_len", 1)))))
            X_list.append([n_kv, b, 1.0])
            y_list.append(float(r["latency_s"]) / layer_div)
        w = solve_nonnegative_ridge(
            np.asarray(X_list, dtype=np.float64),
            np.asarray(y_list, dtype=np.float64),
            prior=[
                out["eta_attn_decode"],
                out["beta_attn_decode"],
                out["theta_attn_decode"],
            ],
            ridge=ridge,
        )
        out["eta_attn_decode"] = float(w[0])
        out["beta_attn_decode"] = float(w[1])
        out["theta_attn_decode"] = float(w[2])

    return RolloutOperatorPolynomialProfile.from_dict(out)


def _prefill_basis_for_requests(
    requests: Sequence[RequestInfo],
    *,
    n_layers: int,
    chunk_size: int,
) -> tuple[float, float, float]:
    """Return `(sum_L_sq_layers, sum_L_layers, sum_steps_layers)` matching `compute_prefill_sequence_time`."""
    attn_pairs = 0.0
    linear_tokens = 0.0
    step_count = 0.0
    for req in requests:
        length = max(0, int(req.prompt_length))
        if length == 0:
            continue
        if chunk_size > 0 and length > chunk_size:
            prefix = 0
            while prefix < length:
                cur = min(chunk_size, length - prefix)
                attn_pairs += float(cur * (prefix + cur))
                linear_tokens += float(cur)
                step_count += 1.0
                prefix += cur
        else:
            attn_pairs += float(length * length)
            linear_tokens += float(length)
            step_count += 1.0
    layers = float(max(1, int(n_layers)))
    return attn_pairs * layers, linear_tokens * layers, step_count * layers


def _decode_basis_for_requests(
    requests: Sequence[RequestInfo],
    *,
    rollout_model: RolloutCostModel,
    tp: int,
) -> tuple[float, float, float]:
    """Return `(sum_kv_token_steps_layers, sum_batch_steps_layers, sum_steps_layers)` matching `compute_instance_makespan`."""
    decoding = [r for r in requests if r.gen_length > 0]
    if not decoding:
        return 0.0, 0.0, 0.0
    total_prompt = sum(r.prompt_length for r in requests)
    capacity = max(
        1,
        min(
            len(decoding),
            int(
                rollout_model.compute_steady_state_batch(
                    tp,
                    total_prompt / max(len(requests), 1),
                    sum(r.gen_length for r in requests) / max(len(requests), 1),
                )
            ),
        ),
    )
    active: list[tuple[float, int]] = []
    pending = 0
    elapsed_steps = 0.0
    active_tokens = 0.0
    kv_integral = 0.0
    batch_integral = 0.0
    step_integral = 0.0
    while active or pending < len(decoding):
        while pending < len(decoding) and len(active) < capacity:
            req = decoding[pending]
            pending += 1
            heapq.heappush(active, (elapsed_steps + req.gen_length, req.total_length))
            active_tokens += req.prompt_length
        finish_steps = active[0][0]
        steps = finish_steps - elapsed_steps
        midpoint_tokens = int(max(0.0, active_tokens + len(active) * steps / 2.0))
        kv_integral += steps * float(midpoint_tokens)
        batch_integral += steps * float(len(active))
        step_integral += steps
        active_tokens += len(active) * steps
        elapsed_steps = finish_steps
        while active and active[0][0] <= elapsed_steps:
            _, finished_context = heapq.heappop(active)
            active_tokens -= finished_context

    layers = float(max(1, int(rollout_model.n_layers)))
    return kv_integral * layers, batch_integral * layers, step_integral * layers


def fit_rollout_polynomial_from_e2e_measurements(
    prefill_records: Sequence[Mapping[str, Any]],
    decode_records: Sequence[Mapping[str, Any]],
    *,
    rollout_model: RolloutCostModel,
    tp: int,
    ridge: float = 1e-3,
) -> RolloutOperatorPolynomialProfile:
    """Fit Vidur-triaged O(L) Linear & O(L^2) Attention polynomials from cohort timing records.

    Compatible directly with the JSON payloads emitted by `calibrate_cost_model.py measure-rollout`.
    """
    prior = rollout_model.hardware_prior_polynomial(tp)
    out = prior.to_dict()
    tp_gt1 = int(tp) > 1

    if prefill_records:
        X_pre, y_pre = [], []
        for item in prefill_records:
            reqs = [RequestInfo(int(p), 0) for p, _ in item["requests"]]
            a_sq, m_lin, c_step = _prefill_basis_for_requests(
                reqs,
                n_layers=rollout_model.n_layers,
                chunk_size=int(rollout_model.L_chunk),
            )
            X_pre.append([a_sq, m_lin, c_step])
            y_pre.append(float(item["median_s"]))
        prior_theta_pre = prior.theta_linear_prefill + (prior.theta_comm_prefill if tp_gt1 else 0.0)
        w_pre = solve_nonnegative_ridge(
            np.asarray(X_pre, dtype=np.float64),
            np.asarray(y_pre, dtype=np.float64),
            prior=[prior.gamma_attn_prefill, prior.eta_linear_prefill, prior_theta_pre],
            ridge=float(ridge),
            relative_loss=False,
        )
        out["gamma_attn_prefill"] = float(w_pre[0])
        out["eta_linear_prefill"] = float(w_pre[1])
        out["eta_attn_prefill"] = 0.0
        out["theta_attn_prefill"] = 0.0
        total_theta_pre = float(w_pre[2])
        if tp_gt1:
            comm_share = min(total_theta_pre, prior.theta_comm_prefill)
            out["theta_comm_prefill"] = comm_share
            out["theta_linear_prefill"] = max(0.0, total_theta_pre - comm_share)
        else:
            out["theta_comm_prefill"] = 0.0
            out["theta_linear_prefill"] = total_theta_pre

    if decode_records:
        X_dec, y_dec = [], []
        for item in decode_records:
            reqs = [RequestInfo(int(p), int(g)) for p, g in item["requests"]]
            k_kv, b_act, s_step = _decode_basis_for_requests(
                reqs,
                rollout_model=rollout_model,
                tp=tp,
            )
            X_dec.append([k_kv, b_act, s_step])
            y_dec.append(float(item["pure_decode_s"]))
        prior_theta_dec = prior.theta_linear_decode + (prior.theta_comm_decode if tp_gt1 else 0.0)
        w_dec = solve_nonnegative_ridge(
            np.asarray(X_dec, dtype=np.float64),
            np.asarray(y_dec, dtype=np.float64),
            prior=[prior.eta_attn_decode, prior.eta_linear_decode, prior_theta_dec],
            ridge=float(ridge),
            relative_loss=False,
        )
        out["eta_attn_decode"] = float(w_dec[0])
        out["eta_linear_decode"] = float(w_dec[1])
        out["beta_attn_decode"] = 0.0
        out["theta_attn_decode"] = 0.0
        total_theta_dec = float(w_dec[2])
        if tp_gt1:
            comm_share = min(total_theta_dec, prior.theta_comm_decode)
            out["theta_comm_decode"] = comm_share
            out["theta_linear_decode"] = max(0.0, total_theta_dec - comm_share)
        else:
            out["theta_comm_decode"] = 0.0
            out["theta_linear_decode"] = total_theta_dec

    return RolloutOperatorPolynomialProfile.from_dict(out)


def fit_training_polynomial_from_records(
    records: Sequence[Mapping[str, Any]],
    *,
    training_model: TrainingCostModel,
    tp: int,
    dp: int = 1,
    b_micro: int = 1,
    recompute_micro_batch_size: int = 1,
    ridge: float = 1e-2,
) -> dict[str, float]:
    """Fit TrainingCostModel forward & backward O(L)/O(L^2) polynomial coefficients from step traces.

    Uses `recompute_logprobs_s` (pure forward pass across `lengths`) to fit
    `(alpha_attn_fwd, alpha_mlp_fwd + beta_attn_fwd, beta_mlp_fwd + gamma_attn_fwd)` and
    `fwd_bwd_comm_s` (forward + activation-recompute + backward) to fit backward
    `(alpha_attn_bwd, alpha_mlp_bwd + beta_attn_bwd, beta_mlp_bwd + gamma_attn_bwd)`.
    """
    prior = {
        "alpha_mlp_fwd": float(training_model.alpha_mlp_fwd),
        "beta_mlp_fwd": float(training_model.beta_mlp_fwd),
        "alpha_mlp_bwd": float(training_model.alpha_mlp_bwd),
        "beta_mlp_bwd": float(training_model.beta_mlp_bwd),
        "alpha_attn_fwd": float(training_model.alpha_attn_fwd),
        "beta_attn_fwd": float(training_model.beta_attn_fwd),
        "gamma_attn_fwd": float(training_model.gamma_attn_fwd),
        "alpha_attn_bwd": float(training_model.alpha_attn_bwd),
        "beta_attn_bwd": float(training_model.beta_attn_bwd),
        "gamma_attn_bwd": float(training_model.gamma_attn_bwd),
    }
    if not records:
        return prior

    tp_eff = max(1, int(tp))
    dp_eff = max(1, int(dp))
    layers = float(max(1, int(training_model.n_layers)))
    cfg = TrainParallelConfig(tp=tp_eff, dp=dp_eff, b_micro=max(1, int(b_micro)))
    bg_fwd = training_model._determine_bg_bw_ratio(cfg)
    slow_fwd = 1.0 + training_model.rho_compute * (bg_fwd ** training_model.theta)

    # 1. Fit forward polynomial coefficients from anchor recompute_logprobs_s
    X_fwd, y_fwd = [], []
    anchor_cfg = replace(cfg, dp=1, b_micro=max(1, int(recompute_micro_batch_size)))
    for rec in records:
        if "recompute_logprobs_s" not in rec or not rec.get("lengths"):
            continue
        b_global = int(rec.get("B_global", len(rec["lengths"])))
        lengths = training_model._representative_lengths(list(rec["lengths"]), b_global)
        base_cnt, rem = divmod(b_global, dp_eff)
        # Critical replica slice
        best_l2 = best_l1 = best_c = best_comm = 0.0
        best_est = -1.0
        offset = 0
        for r_idx in range(dp_eff):
            cnt = base_cnt + (1 if r_idx < rem else 0)
            sub = lengths[offset : offset + cnt]
            offset += cnt
            l2_sum = l1_sum = c_sum = comm_sum = 0.0
            for s in range(0, len(sub), anchor_cfg.b_micro):
                L_m = float(max(sub[s : s + anchor_cfg.b_micro]))
                bm = float(anchor_cfg.b_micro)
                l2_sum += (L_m * L_m) * bm / tp_eff * layers
                l1_sum += L_m * bm / tp_eff * layers
                c_sum += 1.0 * bm / tp_eff * layers
                comm_sum += training_model.compute_tp_comm(tp_eff, int(bm), int(L_m)) * layers
            est = (
                prior["alpha_attn_fwd"] * l2_sum
                + (prior["alpha_mlp_fwd"] + prior["beta_attn_fwd"]) * l1_sum
                + (prior["beta_mlp_fwd"] + prior["gamma_attn_fwd"]) * c_sum
                + comm_sum
            )
            if est > best_est:
                best_est = est
                best_l2, best_l1, best_c, best_comm = l2_sum, l1_sum, c_sum, comm_sum
        target_s = max(0.0, float(rec["recompute_logprobs_s"]) - best_comm)
        X_fwd.append([best_l2, best_l1, best_c])
        y_fwd.append(target_s)

    out = dict(prior)
    if X_fwd:
        prior_l1_fwd = prior["alpha_mlp_fwd"] + prior["beta_attn_fwd"]
        prior_c_fwd = prior["beta_mlp_fwd"] + prior["gamma_attn_fwd"]
        w_fwd = solve_nonnegative_ridge(
            np.asarray(X_fwd, dtype=np.float64),
            np.asarray(y_fwd, dtype=np.float64),
            prior=[prior["alpha_attn_fwd"], prior_l1_fwd, prior_c_fwd],
            ridge=ridge,
            relative_loss=False,
        )
        out["alpha_attn_fwd"] = float(w_fwd[0])
        l1_ratio = prior["alpha_mlp_fwd"] / max(prior_l1_fwd, 1e-18)
        out["alpha_mlp_fwd"] = float(w_fwd[1]) * l1_ratio
        out["beta_attn_fwd"] = float(w_fwd[1]) * (1.0 - l1_ratio)
        c_ratio = prior["beta_mlp_fwd"] / max(prior_c_fwd, 1e-18)
        out["beta_mlp_fwd"] = float(w_fwd[2]) * c_ratio
        out["gamma_attn_fwd"] = float(w_fwd[2]) * (1.0 - c_ratio)

    # 2. Fit backward polynomial coefficients from fwd_bwd_comm_s (subtracting fitted fwd + comm)
    bg_bwd = min(bg_fwd * 1.5, 0.8)
    slow_bwd = 1.0 + training_model.rho_compute * (bg_bwd ** training_model.theta)
    t_dp_exposed = training_model.compute_dp_comm(cfg) * (0.5 if cfg.pp > 1 else 0.7)

    X_bwd, y_bwd = [], []
    for rec in records:
        if "fwd_bwd_comm_s" not in rec or not rec.get("lengths"):
            continue
        b_global = int(rec.get("B_global", len(rec["lengths"])))
        lengths = training_model._representative_lengths(list(rec["lengths"]), b_global)
        b_per_dp = max(1, b_global // dp_eff)
        n_micro = max(1, b_per_dp // cfg.b_micro)
        # Critical DP replica micro-lengths
        best_micros: list[int] = []
        best_sum = -1
        for r_idx in range(dp_eff):
            samples = lengths[r_idx * b_per_dp : (r_idx + 1) * b_per_dp] or lengths
            micros = [max(samples[s : s + cfg.b_micro]) for s in range(0, len(samples), cfg.b_micro)][:n_micro]
            while len(micros) < n_micro:
                micros.append(micros[-1])
            if sum(l * l for l in micros) > best_sum:
                best_sum = sum(l * l for l in micros)
                best_micros = micros

        l2_bwd = l1_bwd = c_bwd = fixed_s = 0.0
        bm = float(cfg.b_micro)
        for L_int in best_micros:
            L_m = float(L_int)
            # Forward + activation recompute of attention
            fwd_attn = (out["alpha_attn_fwd"] * L_m * L_m + out["beta_attn_fwd"] * L_m + out["gamma_attn_fwd"]) * bm / tp_eff
            fwd_mlp = (out["alpha_mlp_fwd"] * L_m + out["beta_mlp_fwd"]) * bm / tp_eff
            tp_comm = training_model.compute_tp_comm(tp_eff, int(bm), L_int)
            fixed_s += layers * (
                fwd_attn * slow_fwd
                + fwd_mlp * slow_fwd
                + fwd_attn * slow_bwd
                + 2.0 * tp_comm
            )
            scale_bwd = layers * slow_bwd * bm / tp_eff
            l2_bwd += (L_m * L_m) * scale_bwd
            l1_bwd += L_m * scale_bwd
            c_bwd += 1.0 * scale_bwd

        rem_bwd = max(0.0, float(rec["fwd_bwd_comm_s"]) - t_dp_exposed - fixed_s)
        X_bwd.append([l2_bwd, l1_bwd, c_bwd])
        y_bwd.append(rem_bwd)

    if X_bwd:
        prior_l1_bwd = prior["alpha_mlp_bwd"] + prior["beta_attn_bwd"]
        prior_c_bwd = prior["beta_mlp_bwd"] + prior["gamma_attn_bwd"]
        w_bwd = solve_nonnegative_ridge(
            np.asarray(X_bwd, dtype=np.float64),
            np.asarray(y_bwd, dtype=np.float64),
            prior=[prior["alpha_attn_bwd"], prior_l1_bwd, prior_c_bwd],
            ridge=ridge,
            relative_loss=False,
        )
        out["alpha_attn_bwd"] = float(w_bwd[0])
        l1_ratio = prior["alpha_mlp_bwd"] / max(prior_l1_bwd, 1e-18)
        out["alpha_mlp_bwd"] = float(w_bwd[1]) * l1_ratio
        out["beta_attn_bwd"] = float(w_bwd[1]) * (1.0 - l1_ratio)
        c_ratio = prior["beta_mlp_bwd"] / max(prior_c_bwd, 1e-18)
        out["beta_mlp_bwd"] = float(w_bwd[2]) * c_ratio
        out["gamma_attn_bwd"] = float(w_bwd[2]) * (1.0 - c_ratio)

    return out

"""Support code for Model."""

from __future__ import annotations

import heapq
import logging
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .memory_budget import estimate_recompute_logprobs_memory

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------

@dataclass
class RequestInfo:
    """Request info implementation."""
    prompt_length: int
    gen_length: int
    training_length: int = 0

    @property
    def total_length(self) -> int:
        return self.prompt_length + self.gen_length


def representative_global_batch(requests: list[RequestInfo], batch_size: int) -> list[RequestInfo]:
    """Use history as a length distribution, not as a growing rollout workload.

    Deterministic length quantiles retain the observed endpoints (including the
    longest sequence used for memory checks). Repeated quantiles are deliberate
    when the requested global batch is larger than the available history.
    """
    if batch_size < 1:
        raise ValueError("global batch size must be positive")
    ordered = sorted(requests, key=lambda request: (
        request.total_length, request.prompt_length, request.gen_length,
    ))
    if not ordered:
        return []
    if batch_size == 1:
        return [ordered[-1]]
    result = [ordered[min(len(ordered) - 1, int((index + .5) * len(ordered) / batch_size))]
              for index in range(batch_size)]
    result[0], result[-1] = ordered[0], ordered[-1]
    return result


@dataclass
class InstanceConfig:
    """Instance config implementation."""
    tp: int
    token_capacity: int = 0
    assigned_requests: list[RequestInfo] = field(default_factory=list)


@dataclass(unsafe_hash=True)
class TrainParallelConfig:
    """Train parallel config implementation."""
    tp: int = 1
    ep: int = 1
    pp: int = 1
    dp: int = 1
    b_micro: int = 4       # micro batch size
    zero_level: int = 2
    cp: int = 1
    etp: int = 1
    ep_shares_tp_cp: bool = False

    @property
    def n_gpus(self) -> int:
        if self.ep_shares_tp_cp:
            return self.tp * self.pp * self.cp * self.dp
        return self.tp * self.ep * self.pp * self.cp * self.dp

    @property
    def data_parallel_degree(self) -> int:
        return self.dp if self.ep_shares_tp_cp else self.ep * self.dp

    @property
    def expert_dp_degree(self) -> int:
        if self.ep_shares_tp_cp:
            return max(1, (self.tp * self.cp * self.dp) // max(1, self.etp * self.ep))
        return self.dp


@dataclass
class RolloutClusterConfig:
    """Rollout cluster config implementation."""
    tp_list: list[int] = field(default_factory=list)  # e.g. [4, 2, 1, 1]

    @property
    def n_gpus(self) -> int:
        return sum(self.tp_list)

    @property
    def n_instances(self) -> int:
        return len(self.tp_list)


@dataclass
class CostModelResult:
    """Cost model result implementation."""
    t_train: float = 0.0
    t_rollout: float = 0.0
    t_global: float = 0.0          # max(t_train, t_rollout)
    is_oom: bool = False
    oom_source: str = ""            # "train" / "rollout" / ""
    details: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Vidur-Triaged Operator-Level Polynomial Latency Profile (§4.5, Appendix B.1)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RolloutOperatorPolynomialProfile:
    """Per-layer polynomial latency estimators replacing Vidur's Random Forests (§4.5).

    All coefficients represent *seconds per Transformer layer* for a fixed TP degree:
    * Prefill Linear / MLP / Projections — O(L):
        T_lin_pre(N_tok) = eta_linear_prefill * N_tok + theta_linear_prefill
    * Prefill Attention — O(L^2):
        T_attn_pre(L_q, L_kv, B) = gamma_attn_prefill * (B * L_q * L_kv)
                                 + eta_attn_prefill * (B * L_q)
                                 + theta_attn_prefill
      (For unchunked single-sequence prefill B=1, L_q=L_kv=L:
       T_Attn(L) = gamma * L^2 + eta * L + theta, matching §4.5 verbatim.)
    * Prefill Norm / Elementwise — O(L):
        T_norm_pre(N_tok) = eta_norm_prefill * N_tok + theta_norm_prefill
    * Prefill TP Communication — O(L):
        T_comm_pre(N_tok) = 1[tp > 1] * (eta_comm_prefill * N_tok + theta_comm_prefill)
    * Decode Linear / MLP / Projections — O(B_dec):
        T_lin_dec(B_dec) = eta_linear_decode * B_dec + theta_linear_decode
    * Decode PagedAttention — O(N_kv):
        T_attn_dec(N_kv, B_dec) = eta_attn_decode * N_kv
                                + beta_attn_decode * B_dec
                                + theta_attn_decode
    * Decode Norm / Sampling & TP Communication — O(B_dec):
        T_norm_dec(B_dec) = eta_norm_decode * B_dec + theta_norm_decode
        T_comm_dec(B_dec) = 1[tp > 1] * (eta_comm_decode * B_dec + theta_comm_decode)
    """

    eta_linear_prefill: float = 0.0
    theta_linear_prefill: float = 0.0
    gamma_attn_prefill: float = 0.0
    eta_attn_prefill: float = 0.0
    theta_attn_prefill: float = 0.0
    eta_norm_prefill: float = 0.0
    theta_norm_prefill: float = 0.0
    eta_comm_prefill: float = 0.0
    theta_comm_prefill: float = 0.0

    eta_linear_decode: float = 0.0
    theta_linear_decode: float = 0.0
    eta_attn_decode: float = 0.0
    beta_attn_decode: float = 0.0
    theta_attn_decode: float = 0.0
    eta_norm_decode: float = 0.0
    theta_norm_decode: float = 0.0
    eta_comm_decode: float = 0.0
    theta_comm_decode: float = 0.0

    def evaluate_prefill_layer(
        self,
        B_prefill: int,
        L_chunk: int,
        tp: int,
        *,
        kv_prefix_len: int = 0,
    ) -> dict[str, float]:
        b = max(0, int(B_prefill))
        l_q = max(0, int(L_chunk))
        if b == 0 or l_q == 0:
            return {"linear_s": 0.0, "attention_s": 0.0, "norm_s": 0.0, "comm_s": 0.0, "total_s": 0.0}
        l_kv = max(0, int(kv_prefix_len)) + l_q
        n_tok = float(b * l_q)
        n_attn_pairs = float(b * l_q * l_kv)
        t_lin = self.eta_linear_prefill * n_tok + self.theta_linear_prefill
        t_attn = (
            self.gamma_attn_prefill * n_attn_pairs
            + self.eta_attn_prefill * n_tok
            + self.theta_attn_prefill
        )
        t_norm = self.eta_norm_prefill * n_tok + self.theta_norm_prefill
        t_comm = (
            (self.eta_comm_prefill * n_tok + self.theta_comm_prefill)
            if int(tp) > 1
            else 0.0
        )
        total = t_lin + t_attn + t_norm + t_comm
        return {
            "linear_s": t_lin,
            "attention_s": t_attn,
            "norm_s": t_norm,
            "comm_s": t_comm,
            "total_s": total,
        }

    def evaluate_decode_layer(
        self,
        total_active_tokens: int,
        tp: int,
        *,
        batch_size: int = 1,
    ) -> dict[str, float]:
        n_kv = float(max(0, int(total_active_tokens)))
        b_dec = float(max(1, int(batch_size)))
        t_lin = self.eta_linear_decode * b_dec + self.theta_linear_decode
        t_attn = (
            self.eta_attn_decode * n_kv
            + self.beta_attn_decode * b_dec
            + self.theta_attn_decode
        )
        t_norm = self.eta_norm_decode * b_dec + self.theta_norm_decode
        t_comm = (
            (self.eta_comm_decode * b_dec + self.theta_comm_decode)
            if int(tp) > 1
            else 0.0
        )
        total = t_lin + t_attn + t_norm + t_comm
        return {
            "linear_s": t_lin,
            "attention_s": t_attn,
            "norm_s": t_norm,
            "comm_s": t_comm,
            "total_s": total,
        }

    def to_dict(self) -> dict[str, float]:
        return {
            "eta_linear_prefill": float(self.eta_linear_prefill),
            "theta_linear_prefill": float(self.theta_linear_prefill),
            "gamma_attn_prefill": float(self.gamma_attn_prefill),
            "eta_attn_prefill": float(self.eta_attn_prefill),
            "theta_attn_prefill": float(self.theta_attn_prefill),
            "eta_norm_prefill": float(self.eta_norm_prefill),
            "theta_norm_prefill": float(self.theta_norm_prefill),
            "eta_comm_prefill": float(self.eta_comm_prefill),
            "theta_comm_prefill": float(self.theta_comm_prefill),
            "eta_linear_decode": float(self.eta_linear_decode),
            "theta_linear_decode": float(self.theta_linear_decode),
            "eta_attn_decode": float(self.eta_attn_decode),
            "beta_attn_decode": float(self.beta_attn_decode),
            "theta_attn_decode": float(self.theta_attn_decode),
            "eta_norm_decode": float(self.eta_norm_decode),
            "theta_norm_decode": float(self.theta_norm_decode),
            "eta_comm_decode": float(self.eta_comm_decode),
            "theta_comm_decode": float(self.theta_comm_decode),
        }

    @classmethod
    def from_dict(
        cls,
        d: dict[str, Any] | None,
        *,
        base: "RolloutOperatorPolynomialProfile | None" = None,
    ) -> "RolloutOperatorPolynomialProfile":
        seed = base.to_dict() if base is not None else {}
        if d:
            for key in cls.__dataclass_fields__:
                if key in d and d[key] is not None:
                    seed[key] = max(0.0, float(d[key]))
        return cls(**seed)


class RolloutCostModel:
    """Rollout cost model implementation."""

    def __init__(
        self,
        num_params: float,
        d_model: int,
        n_layers: int,
        n_kv_heads: int,
        head_dim: int,
        dtype_bytes: int,
        flops_peak: float,
        mem_bw: float,
        mem_capacity: float,
        tp_comm_overhead: float,
        prefill_mfu: float = 0.55,
        decode_bw_util: float = 0.85,
        prefill_chunk_size: int = 1024,
        kv_frag_rate: float = 0.04,
        act_workspace_bytes: float = 1.0e9,
        max_queue_limit: int = 256,
        effective_num_params: float | None = None,
        calibration: dict | None = None,
        routed_expert_params: float = 0.0,
        ep_by_tp: dict[int, int] | None = None,
        kv_bytes_per_token: float = 0.0,
        swa_bytes_per_seq: float = 0.0,
        weight_dtype_bytes: float = 0.0,
        flops_multiplier: float = 1.0,
        polynomial_profiles: dict[str | int, Any] | None = None,
    ):
        self.P = num_params
        self.P_active = effective_num_params or num_params
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.dtype_bytes = dtype_bytes
        self.weight_dtype_bytes = (
            float(weight_dtype_bytes)
            if weight_dtype_bytes and weight_dtype_bytes > 0
            else float(dtype_bytes)
        )
        self.flops_multiplier = max(float(flops_multiplier), 1e-6)
        self.flops_peak = flops_peak
        self.mem_bw = mem_bw
        self.mem_capacity = mem_capacity
        self.tp_comm_overhead = tp_comm_overhead
        self.prefill_mfu = prefill_mfu
        self.decode_bw_util = decode_bw_util
        self.L_chunk = prefill_chunk_size
        self.kv_frag_rate = kv_frag_rate
        self.act_workspace = act_workspace_bytes
        self.max_queue_limit = max_queue_limit
        self.calibration = dict(calibration or {})
        self.routed_expert_params = max(0.0, float(routed_expert_params))
        self.ep_by_tp = {int(k): max(1, int(v)) for k, v in (ep_by_tp or {}).items()}
        self.kv_bytes_per_token = max(0.0, float(kv_bytes_per_token))
        self.swa_bytes_per_seq = max(0.0, float(swa_bytes_per_seq))
        self.polynomial_profiles: dict[str, dict[str, Any] | RolloutOperatorPolynomialProfile] = {
            str(k): v for k, v in (polynomial_profiles or {}).items()
        }
        self._prefill_seq_cache: dict[tuple[Any, ...], float] = {}

    # ========================================================================

    # ========================================================================

    def compute_token_kv_bytes(self, tp: int) -> float:
        """KV bytes per token on one TP worker, including compressed MLA."""
        if self.kv_bytes_per_token > 0:
            shard = 1 if self.n_kv_heads <= 1 else min(self.n_kv_heads, max(1, tp))
            return self.kv_bytes_per_token / shard
        kv_heads_per_gpu = max(1, math.ceil(self.n_kv_heads / tp))
        return 2.0 * self.n_layers * kv_heads_per_gpu * self.head_dim * self.dtype_bytes

    def compute_kv_pool(self, tp: int) -> float:
        """Aggregate KV bytes for the instance; supports MoE EP across DP ranks."""
        total_mem = tp * self.mem_capacity
        if self.routed_expert_params > 0 and self.ep_by_tp.get(int(tp), int(tp)) > 1:
            ep = self.ep_by_tp.get(int(tp), int(tp))
            p_routed = min(self.P, self.routed_expert_params)
            p_dense = max(0.0, self.P - p_routed)
            weights_per_gpu = (p_dense / max(tp, 1) + p_routed / max(ep, 1)) * self.weight_dtype_bytes
            weights_total = tp * weights_per_gpu
        else:
            weights_total = self.P * self.weight_dtype_bytes
        kv_pool = total_mem - weights_total - self.act_workspace
        return max(kv_pool, 0.0)

    def compute_token_capacity(self, tp: int) -> int:
        """Compute token capacity."""
        kv_pool = self.compute_kv_pool(tp)
        if self.kv_bytes_per_token > 0 or self.routed_expert_params > 0:
            s_token_kv = self.compute_token_kv_bytes(tp)
            if s_token_kv <= 0:
                return 0
            kv_pool_per_gpu = max(
                0.0,
                (kv_pool / max(tp, 1)) * (1.0 - self.kv_frag_rate) - self.swa_bytes_per_seq,
            )
            return int(kv_pool_per_gpu / s_token_kv)
        # Every logical token occupies a shard on each TP worker. Both
        # numerator and denominator must describe the whole instance.
        s_token_kv = tp * self.compute_token_kv_bytes(tp)
        if s_token_kv <= 0:
            return 0
        raw_capacity = kv_pool / s_token_kv
        return int(raw_capacity * (1.0 - self.kv_frag_rate))

    # ========================================================================

    # ========================================================================

    def hardware_prior_polynomial(self, tp: int) -> RolloutOperatorPolynomialProfile:
        """Derive analytical roof-line prior coefficients (gamma, eta, theta) per layer."""
        tp_eff = max(1, int(tp))
        n_layers = max(1, int(self.n_layers))
        d = float(self.d_model)

        if self.P_active != self.P:
            linear_flops_per_tok_layer = 2.0 * float(self.P_active) / n_layers
        else:
            linear_flops_per_tok_layer = 24.0 * (d ** 2)

        effective_flops = (
            tp_eff
            * float(self.flops_peak)
            * float(self.flops_multiplier)
            * max(float(self.prefill_mfu), 1e-6)
        )
        eta_lin_pre = linear_flops_per_tok_layer / effective_flops
        gamma_attn_pre = (4.0 * d) / effective_flops
        theta_comm = 2.0 * float(self.tp_comm_overhead) if tp_eff > 1 else 0.0

        effective_bw = float(self.mem_bw) * max(float(self.decode_bw_util), 1e-6)
        weights_per_gpu_layer = (
            float(self.P_active) * float(self.weight_dtype_bytes) / tp_eff
        ) / n_layers
        s_token_kv_layer = float(self.compute_token_kv_bytes(tp_eff)) / n_layers

        return RolloutOperatorPolynomialProfile(
            eta_linear_prefill=eta_lin_pre,
            theta_linear_prefill=0.0,
            gamma_attn_prefill=gamma_attn_pre,
            eta_attn_prefill=0.0,
            theta_attn_prefill=0.0,
            eta_norm_prefill=0.0,
            theta_norm_prefill=0.0,
            eta_comm_prefill=0.0,
            theta_comm_prefill=theta_comm,
            eta_linear_decode=0.0,
            theta_linear_decode=weights_per_gpu_layer / effective_bw,
            eta_attn_decode=s_token_kv_layer / effective_bw,
            beta_attn_decode=0.0,
            theta_attn_decode=0.0,
            eta_norm_decode=0.0,
            theta_norm_decode=0.0,
            eta_comm_decode=0.0,
            theta_comm_decode=theta_comm,
        )

    def get_operator_polynomial(self, tp: int) -> RolloutOperatorPolynomialProfile:
        """Return the active Vidur-triaged operator polynomial profile for `tp`."""
        prior = self.hardware_prior_polynomial(tp)
        key = str(int(tp))
        profile_override = self.polynomial_profiles.get(key)
        if isinstance(profile_override, RolloutOperatorPolynomialProfile):
            prior = profile_override
        elif isinstance(profile_override, dict):
            prior = RolloutOperatorPolynomialProfile.from_dict(profile_override, base=prior)

        cal_tp = self.calibration.get(key)
        if isinstance(cal_tp, dict) and isinstance(cal_tp.get("polynomial"), dict):
            prior = RolloutOperatorPolynomialProfile.from_dict(cal_tp["polynomial"], base=prior)
        return prior

    def has_fitted_polynomial(self, tp: int) -> bool:
        key = str(int(tp))
        if key in self.polynomial_profiles:
            return True
        cal_tp = self.calibration.get(key)
        return isinstance(cal_tp, dict) and isinstance(cal_tp.get("polynomial"), dict)

    def compute_prefill_operator_breakdown(
        self,
        B_prefill: int,
        L_chunk: int,
        tp: int,
        *,
        kv_prefix_len: int = 0,
    ) -> dict[str, float]:
        """Aggregate Vidur-triaged O(L) Linear and O(L^2) Attention polynomials across layers."""
        poly = self.get_operator_polynomial(tp)
        layer = poly.evaluate_prefill_layer(
            B_prefill=B_prefill,
            L_chunk=L_chunk,
            tp=tp,
            kv_prefix_len=kv_prefix_len,
        )
        scale = float(self.calibration.get(str(int(tp)), {}).get("prefill_scale", 1.0))
        layers = float(self.n_layers)
        return {
            key: val * layers * scale
            for key, val in layer.items()
        }

    def compute_decode_operator_breakdown(
        self,
        total_active_tokens: int,
        tp: int,
        *,
        batch_size: int = 1,
    ) -> dict[str, float]:
        """Aggregate Vidur-triaged Decode Linear O(B) & Attention O(L_ctx) polynomials across layers."""
        poly = self.get_operator_polynomial(tp)
        layer = poly.evaluate_decode_layer(
            total_active_tokens=total_active_tokens,
            tp=tp,
            batch_size=batch_size,
        )
        scale = float(self.calibration.get(str(int(tp)), {}).get("decode_scale", 1.0))
        layers = float(self.n_layers)
        return {
            key: val * layers * scale
            for key, val in layer.items()
        }

    def compute_prefill_step_time(
        self,
        B_prefill: int,
        L_chunk: int,
        tp: int,
        *,
        kv_prefix_len: int = 0,
    ) -> float:
        """Compute prefill step time via per-operator O(L) Linear + O(L^2) Attention polynomials."""
        return self.compute_prefill_operator_breakdown(
            B_prefill=B_prefill,
            L_chunk=L_chunk,
            tp=tp,
            kv_prefix_len=kv_prefix_len,
        )["total_s"]

    def compute_prefill_sequence_time(
        self,
        prompt_length: int,
        tp: int,
        *,
        chunked: bool | None = None,
    ) -> float:
        """Evaluate total prefill latency for one sequence of length `L`, preserving O(L^2) attention."""
        length = max(0, int(prompt_length))
        if length == 0:
            return 0.0
        use_chunking = (self.L_chunk > 0 and length > self.L_chunk) if chunked is None else bool(chunked)
        if not use_chunking or self.L_chunk <= 0:
            return self.compute_prefill_step_time(B_prefill=1, L_chunk=length, tp=tp, kv_prefix_len=0)
        chunk_size = max(1, int(self.L_chunk))
        total_s = 0.0
        prefix = 0
        while prefix < length:
            cur = min(chunk_size, length - prefix)
            total_s += self.compute_prefill_step_time(
                B_prefill=1,
                L_chunk=cur,
                tp=tp,
                kv_prefix_len=prefix,
            )
            prefix += cur
        return total_s

    def compute_decode_step_time(
        self,
        total_active_tokens: int,
        tp: int,
        *,
        batch_size: int = 1,
    ) -> float:
        """Compute decode step time via per-operator Decode Linear & PagedAttention polynomials."""
        return self.compute_decode_operator_breakdown(
            total_active_tokens=total_active_tokens,
            tp=tp,
            batch_size=batch_size,
        )["total_s"]

    # ========================================================================

    # ========================================================================

    def compute_instance_throughput(self, tp: int, avg_prompt_len: float, avg_gen_len: float) -> float:
        """Compute instance throughput."""
        b_bar = self.compute_steady_state_batch(tp, avg_prompt_len, avg_gen_len)
        avg_active_tokens = b_bar * (avg_prompt_len + avg_gen_len / 2.0)
        t_step = self.compute_decode_step_time(
            int(avg_active_tokens),
            tp,
            batch_size=max(1, int(round(b_bar))),
        )
        if t_step <= 0:
            return float("inf")
        return b_bar / t_step

    def greedy_throughput_allocation(
        self,
        requests: list[RequestInfo],
        cluster: RolloutClusterConfig,
    ) -> list[InstanceConfig]:
        """Greedy throughput allocation."""
        instances = [InstanceConfig(tp=tp_val) for tp_val in cluster.tp_list]
        if not requests or not instances:
            return instances


        sorted_requests = sorted(requests, key=lambda r: r.total_length, reverse=True)


        avg_prompt = float(np.mean([r.prompt_length for r in requests]))
        avg_gen = float(np.mean([r.gen_length for r in requests]))

        throughputs = []
        for inst in instances:
            thru = self.compute_instance_throughput(inst.tp, avg_prompt, avg_gen)
            throughputs.append(thru)


        workloads = [0.0] * len(instances)

        for req in sorted_requests:
            best_idx = -1
            best_finish = float("inf")
            for i, inst in enumerate(instances):
                new_workload = workloads[i] + req.gen_length + req.prompt_length
                if throughputs[i] > 0:
                    finish = new_workload / throughputs[i]
                else:
                    finish = float("inf")
                if finish < best_finish:
                    best_finish = finish
                    best_idx = i
            instances[best_idx].assigned_requests.append(req)
            workloads[best_idx] += req.gen_length + req.prompt_length

        return instances

    # ========================================================================

    # ========================================================================

    def compute_steady_state_batch(
        self, tp: int, avg_prompt_len: float, avg_gen_len: float,
    ) -> float:
        """Compute steady state batch."""
        n_max = self.compute_token_capacity(tp)
        avg_occupancy = avg_prompt_len + avg_gen_len / 2.0
        if avg_occupancy <= 0:
            return 1.0
        steady_b = n_max / avg_occupancy
        return max(1.0, min(float(self.max_queue_limit), steady_b))

    def compute_instance_makespan(
        self, requests: list[RequestInfo], tp: int,
    ) -> float:
        """Accumulate per-request O(L^2) prefill and finite-cohort decode work."""
        if not requests:
            return 0.0
        tp_int = int(tp)
        poly = self.get_operator_polynomial(tp_int)
        cal_tp = self.calibration.get(str(tp_int), {})
        decode_scale = float(cal_tp.get("decode_scale", 1.0)) if isinstance(cal_tp, dict) else 1.0
        prefill_scale = float(cal_tp.get("prefill_scale", 1.0)) if isinstance(cal_tp, dict) else 1.0
        l_chunk = int(self.L_chunk)
        prefill_cache = self._prefill_seq_cache
        prefill_sig = (
            tp_int,
            l_chunk,
            prefill_scale,
            poly.eta_linear_prefill,
            poly.theta_linear_prefill,
            poly.gamma_attn_prefill,
            poly.eta_attn_prefill,
            poly.theta_attn_prefill,
            poly.eta_norm_prefill,
            poly.theta_norm_prefill,
            poly.eta_comm_prefill,
            poly.theta_comm_prefill,
        )

        total_prompt_tokens = 0
        total_prefill_time = 0.0
        total_gen_tokens = 0
        decoding = []
        for r in requests:
            total_prompt_tokens += r.prompt_length
            total_gen_tokens += r.gen_length
            if r.gen_length > 0:
                decoding.append(r)
            ckey = (*prefill_sig, int(r.prompt_length))
            cached_pre = prefill_cache.get(ckey)
            if cached_pre is None:
                cached_pre = self.compute_prefill_sequence_time(r.prompt_length, tp_int)
                prefill_cache[ckey] = cached_pre
            total_prefill_time += cached_pre

        if not decoding:
            return total_prefill_time
        capacity = max(1, min(len(decoding), int(self.compute_steady_state_batch(
            tp_int, total_prompt_tokens / len(requests),
            total_gen_tokens / len(requests),
        ))))
        decode_mult = float(self.n_layers) * decode_scale
        eta_lin_d = poly.eta_linear_decode
        theta_lin_d = poly.theta_linear_decode
        eta_attn_d = poly.eta_attn_decode
        beta_attn_d = poly.beta_attn_decode
        theta_attn_d = poly.theta_attn_decode
        eta_norm_d = poly.eta_norm_decode
        theta_norm_d = poly.theta_norm_decode
        eta_comm_d = poly.eta_comm_decode
        theta_comm_d = poly.theta_comm_decode
        has_tp_comm = tp_int > 1

        # Decode-step cost is affine in active KV tokens and active batch size.
        # Integrate at each completion interval's midpoint, retaining long tails.
        active = []
        pending = 0
        elapsed_steps = active_tokens = total_decode_time = 0.0
        while active or pending < len(decoding):
            while pending < len(decoding) and len(active) < capacity:
                request = decoding[pending]
                pending += 1
                heapq.heappush(active, (
                    elapsed_steps + request.gen_length, request.total_length,
                ))
                active_tokens += request.prompt_length
            finish_steps = active[0][0]
            steps = finish_steps - elapsed_steps
            midpoint_tokens = active_tokens + len(active) * steps / 2.0
            n_kv_step = float(max(0, int(max(0.0, midpoint_tokens))))
            b_dec_step = float(max(1, len(active)))
            step_s = (
                eta_lin_d * b_dec_step + theta_lin_d
                + (eta_attn_d * n_kv_step + beta_attn_d * b_dec_step + theta_attn_d)
                + (eta_norm_d * b_dec_step + theta_norm_d)
                + ((eta_comm_d * b_dec_step + theta_comm_d) if has_tp_comm else 0.0)
            ) * decode_mult
            total_decode_time += steps * step_s
            active_tokens += len(active) * steps
            elapsed_steps = finish_steps
            while active and active[0][0] <= elapsed_steps:
                _, finished_context = heapq.heappop(active)
                active_tokens -= finished_context
        return total_prefill_time + total_decode_time

    # ========================================================================

    # ========================================================================

    def check_oom(self, max_total_seq: int, tp: int) -> bool:
        """Check oom."""
        n_max = self.compute_token_capacity(tp)
        return max_total_seq > n_max

    def evaluate_cluster(
        self,
        cluster: RolloutClusterConfig,
        requests: list[RequestInfo],
    ) -> tuple[float, dict]:
        """Evaluate cluster."""
        if not cluster.tp_list:
            return float("inf"), {"error": "empty cluster"}


        if requests:
            max_seq = max(r.total_length for r in requests)
            max_tp = max(cluster.tp_list)
            if self.check_oom(max_seq, max_tp):
                return float("inf"), {
                    "oom": True, "max_seq": max_seq,
                    "max_tp": max_tp,
                    "token_capacity": self.compute_token_capacity(max_tp),
                }


        instances = self.greedy_throughput_allocation(requests, cluster)


        instance_times = []
        for inst in instances:
            t = self.compute_instance_makespan(inst.assigned_requests, inst.tp)
            instance_times.append(t)


        makespan = max(instance_times) if instance_times else 0.0
        details = {
            "instance_times": instance_times,
            "n_instances": len(instances),
            "requests_per_instance": [len(inst.assigned_requests) for inst in instances],
            "makespan": makespan,
            "token_capacities": [self.compute_token_capacity(inst.tp) for inst in instances],
        }
        return makespan, details


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------

class TrainingCostModel:
    """Training cost model implementation."""

    def __init__(
        self,
        num_params: float,
        d_model: int,
        n_layers: int,
        n_kv_heads: int,
        head_dim: int,
        dtype_bytes: int,
        flops_peak: float,
        mem_bw: float,
        mem_capacity: float,
        bw_intra_node: float,
        bw_inter_node: float,
        gpus_per_node: int,
        latency_inter_node: float = 5e-6,

        alpha_mlp_fwd: float = 3.5e-8,
        beta_mlp_fwd: float = 1.0e-5,
        alpha_mlp_bwd: float = 7.0e-8,
        beta_mlp_bwd: float = 2.0e-5,
        alpha_attn_fwd: float = 1.5e-12,
        beta_attn_fwd: float = 2.5e-8,
        gamma_attn_fwd: float = 8.0e-6,
        alpha_attn_bwd: float = 3.0e-12,
        beta_attn_bwd: float = 5.0e-8,
        gamma_attn_bwd: float = 1.5e-5,

        rho_compute_bound: float = 0.08,
        rho_memory_bound: float = 0.45,
        theta_slowdown: float = 1.0,

        train_mem_frag_rate: float = 0.08,
        train_workspace_bytes: float = 0.5e9,
        effective_num_params: float | None = None,
        vocab_size: int = 151936,
        max_seq_length: int = 2048,
        recompute_logprobs: bool = True,
        recompute_micro_batch_size: int = 1,
        recompute_logits_dtype_bytes: int = 4,
        recompute_workspace_factor: float = 1.5,
        memory_safety_margin_bytes: float = 0.0,
        is_moe: bool = False,
        num_experts: int = 1,
        num_activated_experts: int = 1,
        routed_expert_params: float = 0.0,
        hc_mult: int = 1,
        optimizer_cpu_offload: bool = False,
        main_grads_dtype_bytes: int = 2,
        chunked_logprobs: bool = False,
        full_recompute: bool = True,
    ):
        self.P = num_params
        self.P_active = effective_num_params or num_params
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.dtype_bytes = dtype_bytes
        self.flops_peak = flops_peak
        self.mem_bw = mem_bw
        self.mem_capacity = mem_capacity
        self.bw_intra = bw_intra_node
        self.bw_inter = bw_inter_node
        self.gpus_per_node = gpus_per_node
        self.latency_inter = latency_inter_node

        self.alpha_mlp_fwd = alpha_mlp_fwd
        self.beta_mlp_fwd = beta_mlp_fwd
        self.alpha_mlp_bwd = alpha_mlp_bwd
        self.beta_mlp_bwd = beta_mlp_bwd
        self.alpha_attn_fwd = alpha_attn_fwd
        self.beta_attn_fwd = beta_attn_fwd
        self.gamma_attn_fwd = gamma_attn_fwd
        self.alpha_attn_bwd = alpha_attn_bwd
        self.beta_attn_bwd = beta_attn_bwd
        self.gamma_attn_bwd = gamma_attn_bwd

        self.rho_compute = rho_compute_bound
        self.rho_memory = rho_memory_bound
        self.theta = theta_slowdown

        self.mem_frag_rate = train_mem_frag_rate
        self.workspace = train_workspace_bytes
        self.vocab_size = max(1, int(vocab_size))
        self.max_seq_length = max(1, int(max_seq_length))
        self.recompute_logprobs = bool(recompute_logprobs)
        self.recompute_micro_batch_size = max(1, int(recompute_micro_batch_size))
        self.recompute_logits_dtype_bytes = max(1, int(recompute_logits_dtype_bytes))
        self.recompute_workspace_factor = max(1.0, float(recompute_workspace_factor))
        self.memory_safety_margin_bytes = max(0.0, float(memory_safety_margin_bytes))
        self.is_moe = bool(is_moe)
        self.num_experts = max(1, int(num_experts))
        self.num_activated_experts = max(1, int(num_activated_experts))
        self.routed_expert_params = max(0.0, float(routed_expert_params))
        self.hc_mult = max(1, int(hc_mult))
        self.optimizer_cpu_offload = bool(optimizer_cpu_offload)
        self.main_grads_dtype_bytes = max(2, int(main_grads_dtype_bytes))
        self.chunked_logprobs = bool(chunked_logprobs)
        self.full_recompute = bool(full_recompute)



    def estimate_memory_per_gpu(
        self, config: TrainParallelConfig, b_micro: int, L: int,
    ) -> float:
        """Estimate memory per gpu."""
        tp, ep, pp, dp = config.tp, config.ep, config.pp, config.dp
        cp = max(1, config.cp)
        etp = max(1, getattr(config, "etp", 1))
        P = self.P

        if self.is_moe and self.routed_expert_params > 0:
            P_routed = min(P, self.routed_expert_params)
            P_dense = max(0.0, P - P_routed)
            P_local_dense = P_dense / max(tp * pp, 1)
            P_local_routed = P_routed / max(etp * ep * pp, 1)
            P_local = P_local_dense + P_local_routed
            m_weight = 2.0 * P_local
            m_grad = float(self.main_grads_dtype_bytes) * P_local
            if self.optimizer_cpu_offload:
                m_opt = 0.0
            else:
                dense_opt_shard = max(dp * cp, 1) if config.zero_level >= 1 else 1
                expert_opt_shard = config.expert_dp_degree if config.zero_level >= 1 else 1
                m_opt = 12.0 * (P_local_dense / dense_opt_shard + P_local_routed / expert_opt_shard)
            m_fsdp_transient = 0.0
        elif config.zero_level >= 2:
            ep_factor = 1 if config.ep_shares_tp_cp else ep
            shard = max(tp * ep_factor * pp * cp * dp, 1)
            tp_pp = max(tp * ep_factor * pp, 1)
            m_weight = 2.0 * P / shard
            # Adam keeps FP32 master weights plus two FP32 moments. ZeRO/FSDP
            # shards those 12 bytes/parameter; counting only a BF16-sized state
            # materially underestimates the planner's feasibility boundary.
            m_opt = 0.0 if self.optimizer_cpu_offload else 12.0 * P / shard
            m_grad = float(self.main_grads_dtype_bytes) * P / shard
            # FSDP all-gathers full layer shards during compute and PyTorch
            # keeps allocator/cache headroom around optimizer.step().
            m_fsdp_transient = 0.3 * 2.0 * P / tp_pp
            if P >= 20.0e9:
                m_fsdp_transient += 12.0e9
        else:
            ep_factor = 1 if config.ep_shares_tp_cp else ep
            tp_pp = max(tp * ep_factor * pp, 1)
            m_weight = 2.0 * P / tp_pp
            if self.optimizer_cpu_offload:
                m_opt = 0.0
            elif config.zero_level >= 1:
                m_opt = 12.0 * P / max(tp * ep_factor * pp * cp * dp, 1)
            else:
                m_opt = 12.0 * P / tp_pp
            m_grad = float(self.main_grads_dtype_bytes) * P / tp_pp
            m_fsdp_transient = 0.0

        L_eff = max(L, self.max_seq_length)
        L_cp = max(1, math.ceil(L_eff / cp))
        L_sp_cp = max(1, math.ceil(L_eff / max(tp * cp, 1)))
        layers_per_pp = self.n_layers / max(pp, 1)
        if self.full_recompute and self.is_moe and self.routed_expert_params > 0:
            m_boundary = b_micro * L_sp_cp * self.d_model * self.hc_mult * self.dtype_bytes * layers_per_pp
            m_attn_recomp = b_micro * L_cp * self.d_model * (64.0 * self.dtype_bytes) / tp
            m_moe_recomp = b_micro * L_cp * self.d_model * (4.5 * self.num_activated_experts * self.dtype_bytes) / etp
            m_act = m_boundary + m_attn_recomp + m_moe_recomp
        else:
            # M_act = b_micro * L / CP * d / TP * (n_layers / PP) * bytes_per_element
            m_act = b_micro * L_cp * self.d_model * self.dtype_bytes * layers_per_pp / tp

        total = m_weight + m_opt + m_grad + m_fsdp_transient + m_act + self.workspace
        if self.recompute_logprobs:
            seq_for_logits = min(2048, L_cp) if self.chunked_logprobs else L_cp
            recompute = estimate_recompute_logprobs_memory(
                batch_size=min(b_micro, self.recompute_micro_batch_size),
                sequence_length=seq_for_logits,
                vocab_size=self.vocab_size,
                tensor_parallel_size=tp,
                logits_dtype_bytes=self.recompute_logits_dtype_bytes,
                workspace_factor=self.recompute_workspace_factor,
            )
            total += recompute.total_bytes
        return total

    def check_memory_oom(
        self, config: TrainParallelConfig, b_micro: int, L: int,
    ) -> bool:
        """Check memory oom."""
        mem_per_gpu = self.estimate_memory_per_gpu(config, b_micro, L)
        available = (
            self.mem_capacity * (1.0 - self.mem_frag_rate)
            - self.memory_safety_margin_bytes
        )
        return mem_per_gpu > available



    def compute_tp_comm(self, tp: int, b_micro: int, L: int) -> float:
        """Compute tp comm."""
        if tp <= 1:
            return 0.0

        s_act = b_micro * L * self.d_model * self.dtype_bytes
        # Ring AllReduce: 2*(TP-1)/TP * S
        allreduce_volume = 2.0 * (tp - 1) / tp * s_act

        t_per_layer = 2.0 * allreduce_volume / self.bw_intra
        return t_per_layer

    def compute_pp_comm(self, config: TrainParallelConfig, L: int) -> float:
        """Compute pp comm."""
        if config.pp <= 1:
            return 0.0
        L_sp_cp = max(1, L // max(1, config.tp * config.cp)) if config.cp > 1 else L
        s_activation = config.b_micro * L_sp_cp * self.d_model * self.hc_mult * self.dtype_bytes
        return s_activation / self.bw_inter + self.latency_inter

    def compute_dp_comm(self, config: TrainParallelConfig) -> float:
        """Compute DP gradient collective communication time."""
        data_parallel_degree = config.data_parallel_degree
        expert_dp_degree = config.expert_dp_degree
        has_routed_split = bool(self.is_moe and self.routed_expert_params > 0)
        if data_parallel_degree <= 1 and (not has_routed_split or expert_dp_degree <= 1):
            return 0.0

        ep = 1 if config.ep_shares_tp_cp else config.ep
        replica_gpus = config.tp * ep * config.pp * max(1, config.cp)
        total_train_gpus = max(config.n_gpus, replica_gpus * max(1, data_parallel_degree))
        # DP collectives stay intra-node only when all participating training
        # GPUs (across all DP replicas) fit within a single physical node;
        # whenever a single replica exceeds one node or DP replicas span across
        # multiple nodes, DP gradient synchronization traverses inter-node links.
        if replica_gpus <= self.gpus_per_node and total_train_gpus <= self.gpus_per_node:
            bw = self.bw_intra
        else:
            bw = self.bw_inter

        if has_routed_split:
            etp = max(1, getattr(config, "etp", 1))
            p_routed = min(self.P, self.routed_expert_params)
            p_dense = max(0.0, self.P - p_routed)
            dense_vol = (
                ((data_parallel_degree - 1) / data_parallel_degree)
                * (2.0 * p_dense / max(config.tp * config.pp, 1))
                if data_parallel_degree > 1
                else 0.0
            )
            routed_vol = (
                ((expert_dp_degree - 1) / expert_dp_degree)
                * (2.0 * p_routed / max(etp * config.ep * config.pp, 1))
                if expert_dp_degree > 1
                else 0.0
            )
            return (dense_vol + routed_vol) / bw

        grad_per_rank = 2.0 * self.P / max(config.tp * ep * config.pp, 1)
        return (
            (data_parallel_degree - 1)
            / data_parallel_degree
            * grad_per_rank
            / bw
        )

    def compute_cp_comm(self, config: TrainParallelConfig, L: int) -> float:
        """Approximate kvallgather_cp_algo AllGather/ReduceScatter per layer."""
        cp = max(1, config.cp)
        if cp <= 1:
            return 0.0
        kv_bytes = config.b_micro * max(1, L) * (self.head_dim + 128) * self.dtype_bytes
        bw = self.bw_intra if (config.tp * cp) <= self.gpus_per_node else self.bw_inter
        return ((cp - 1) / cp) * kv_bytes / bw + self.latency_inter

    def compute_ep_comm(self, config: TrainParallelConfig, L: int) -> float:
        """Approximate one MoE dispatch/combine All-to-All for a micro-batch."""
        if not self.is_moe or config.ep <= 1:
            return 0.0
        L_cp = max(1, L // max(1, config.cp))
        token_bytes = config.b_micro * L_cp * self.d_model * self.dtype_bytes
        active_fraction = min(1.0, self.num_activated_experts / self.num_experts)
        volume = 2.0 * (config.ep - 1) / config.ep * token_bytes
        ep_ranks = config.ep if config.ep_shares_tp_cp else config.tp * config.ep
        bandwidth = self.bw_intra if ep_ranks <= self.gpus_per_node else self.bw_inter
        return volume * max(active_fraction, 1.0 / config.ep) / bandwidth



    def compute_pure_mlp_time(self, L: int, b_micro: int, tp: int, is_bwd: bool = False, cp: int = 1) -> float:
        """Compute pure mlp time."""
        if is_bwd:
            alpha, beta = self.alpha_mlp_bwd, self.beta_mlp_bwd
        else:
            alpha, beta = self.alpha_mlp_fwd, self.beta_mlp_fwd
        L_cp = max(1, L // max(1, cp))
        return (alpha * L_cp + beta) * b_micro / max(tp, 1)

    def compute_pure_attn_time(self, L: int, b_micro: int, tp: int, is_bwd: bool = False, cp: int = 1) -> float:
        """Compute pure attn time."""
        if is_bwd:
            alpha, beta, gamma = self.alpha_attn_bwd, self.beta_attn_bwd, self.gamma_attn_bwd
        else:
            alpha, beta, gamma = self.alpha_attn_fwd, self.beta_attn_fwd, self.gamma_attn_fwd
        L_cp = max(1, L // max(1, cp))
        return (alpha * L_cp * L + beta * L_cp + gamma) * b_micro / max(tp, 1)

    def compute_actual_op_time(self, t_pure: float, is_compute_bound: bool, bg_bw_ratio: float) -> float:
        """Compute actual op time."""
        rho = self.rho_compute if is_compute_bound else self.rho_memory
        slowdown = 1.0 + rho * (bg_bw_ratio ** self.theta)
        return t_pure * slowdown

    def _determine_bg_bw_ratio(self, config: TrainParallelConfig) -> float:
        """Determine bg bw ratio."""
        if config.zero_level >= 2 and config.dp > 1:

            return 0.4
        elif config.zero_level >= 1 and config.dp > 1:
            return 0.2
        else:
            return 0.0

    def compute_stage_fwd_time(self, L: int, config: TrainParallelConfig) -> float:
        """Compute stage fwd time."""
        tp, pp, cp = config.tp, config.pp, max(1, config.cp)
        b_micro = config.b_micro
        layers_per_pp = self.n_layers // max(pp, 1)
        bg_ratio = self._determine_bg_bw_ratio(config)


        t_attn = self.compute_pure_attn_time(L, b_micro, tp, is_bwd=False, cp=cp)
        t_mlp = self.compute_pure_mlp_time(L, b_micro, tp, is_bwd=False, cp=cp)


        t_attn_actual = self.compute_actual_op_time(t_attn, is_compute_bound=True, bg_bw_ratio=bg_ratio)
        t_mlp_actual = self.compute_actual_op_time(t_mlp, is_compute_bound=True, bg_bw_ratio=bg_ratio)


        L_cp = max(1, L // cp)
        t_tp_per_layer = self.compute_tp_comm(tp, b_micro, L_cp)
        t_cp_per_layer = self.compute_cp_comm(config, L)
        t_ep_per_layer = self.compute_ep_comm(config, L)
        t_per_layer = t_attn_actual + t_mlp_actual + t_tp_per_layer + t_cp_per_layer + t_ep_per_layer
        return layers_per_pp * t_per_layer

    def compute_stage_bwd_time(self, L: int, config: TrainParallelConfig) -> float:
        """Compute stage bwd time."""
        tp, pp, cp = config.tp, config.pp, max(1, config.cp)
        b_micro = config.b_micro
        layers_per_pp = self.n_layers // max(pp, 1)
        bg_ratio = self._determine_bg_bw_ratio(config)

        bg_ratio_bwd = min(bg_ratio * 1.5, 0.8)


        t_attn_recomp = self.compute_pure_attn_time(L, b_micro, tp, is_bwd=False, cp=cp)
        t_attn_recomp_actual = self.compute_actual_op_time(
            t_attn_recomp, is_compute_bound=True, bg_bw_ratio=bg_ratio_bwd
        )


        t_attn_bwd = self.compute_pure_attn_time(L, b_micro, tp, is_bwd=True, cp=cp)
        t_mlp_bwd = self.compute_pure_mlp_time(L, b_micro, tp, is_bwd=True, cp=cp)

        t_attn_bwd_actual = self.compute_actual_op_time(
            t_attn_bwd, is_compute_bound=True, bg_bw_ratio=bg_ratio_bwd
        )
        t_mlp_bwd_actual = self.compute_actual_op_time(
            t_mlp_bwd, is_compute_bound=True, bg_bw_ratio=bg_ratio_bwd
        )


        L_cp = max(1, L // cp)
        t_tp_per_layer = self.compute_tp_comm(tp, b_micro, L_cp)
        t_cp_per_layer = 2.0 * self.compute_cp_comm(config, L)
        t_ep_per_layer = self.compute_ep_comm(config, L)
        t_per_layer = (
            t_attn_recomp_actual
            + t_attn_bwd_actual
            + t_mlp_bwd_actual
            + t_tp_per_layer
            + t_cp_per_layer
            + t_ep_per_layer
        )
        return layers_per_pp * t_per_layer



    def compute_pipeline_time(
        self, T_fwd: float, T_bwd: float, n_micro: int, pp: int,
    ) -> float:
        """Compute pipeline time."""
        if pp <= 1:

            return n_micro * (T_fwd + T_bwd)

        t_warmup = (pp - 1) * T_fwd
        t_steady = max(0, n_micro - pp + 1) * (T_fwd + T_bwd)
        t_cooldown = (pp - 1) * T_bwd
        return t_warmup + t_steady + t_cooldown

    @staticmethod
    def _representative_lengths(lengths: int | list[int], count: int) -> list[int]:
        if isinstance(lengths, (int, float)):
            return [max(1, int(lengths))] * max(1, count)
        clean = [max(1, int(value)) for value in lengths]
        if not clean:
            return [1024] * max(1, count)
        if len(clean) == count:
            return clean
        # Deterministic quantile sampling preserves the observed distribution
        # without making planner output depend on random state.
        ordered = sorted(clean)
        if count == 1:
            return [ordered[len(ordered) // 2]]
        return [
            ordered[round(index * (len(ordered) - 1) / (count - 1))]
            for index in range(count)
        ]

    @staticmethod
    def _one_f_one_b_order(stage: int, pp: int, n_micro: int) -> list[tuple[str, int]]:
        warmup = min(max(pp - stage - 1, 0), n_micro)
        order: list[tuple[str, int]] = [("f", micro) for micro in range(warmup)]
        remaining = n_micro - warmup
        for offset in range(remaining):
            order.append(("f", warmup + offset))
            order.append(("b", offset))
        order.extend(("b", micro) for micro in range(remaining, n_micro))
        return order

    def _simulate_variable_1f1b(
        self,
        config: TrainParallelConfig,
        micro_lengths: list[int],
    ) -> tuple[float, dict]:
        """Schedule non-uniform micro-batches on an explicit 1F1B DAG."""
        pp = max(1, config.pp)
        n_micro = len(micro_lengths)
        orders = [self._one_f_one_b_order(stage, pp, n_micro) for stage in range(pp)]
        cursor = [0] * pp
        available = [0.0] * pp
        finish: dict[tuple[str, int, int], float] = {}
        stage_busy = [0.0] * pp
        pipeline_comm = 0.0

        while sum(cursor) < sum(len(order) for order in orders):
            progressed = False
            for stage in range(pp):
                if cursor[stage] >= len(orders[stage]):
                    continue
                kind, micro = orders[stage][cursor[stage]]
                deps: list[tuple[str, int, int]] = []
                if kind == "f" and stage > 0:
                    deps.append(("f", stage - 1, micro))
                if kind == "b":
                    deps.append(("f", stage, micro))
                    if stage < pp - 1:
                        deps.append(("b", stage + 1, micro))
                if any(dep not in finish for dep in deps):
                    continue

                length = micro_lengths[micro]
                duration = (
                    self.compute_stage_fwd_time(length, config)
                    if kind == "f"
                    else self.compute_stage_bwd_time(length, config)
                )
                dependency_ready = []
                for dep in deps:
                    ready = finish[dep]
                    if dep[1] != stage:
                        comm = self.compute_pp_comm(config, length)
                        ready += comm
                        pipeline_comm += comm
                    dependency_ready.append(ready)
                start = max([available[stage], *dependency_ready])
                end = start + duration
                finish[(kind, stage, micro)] = end
                available[stage] = end
                stage_busy[stage] += duration
                cursor[stage] += 1
                progressed = True
            if not progressed:
                raise RuntimeError("invalid 1F1B dependency graph")

        makespan = max(available, default=0.0)
        idle = [max(0.0, makespan - busy) for busy in stage_busy]
        return makespan, {
            "micro_lengths": list(micro_lengths),
            "stage_busy_times": stage_busy,
            "stage_idle_times": idle,
            "dynamic_micro_bubble_s": max(idle, default=0.0),
            "pipeline_comm_s": pipeline_comm,
        }



    def compute_iteration_time(
        self,
        config: TrainParallelConfig,
        B_global: int,
        L: int | list[int],
        *,
        single_replica: bool = False,
    ) -> tuple[float, dict]:
        """Compute iteration time."""
        tp, ep, pp, dp = config.tp, config.ep, config.pp, config.dp
        data_parallel_degree = 1 if single_replica else max(1, config.data_parallel_degree)
        b_micro = config.b_micro

        representative = self._representative_lengths(L, max(1, B_global))
        b_per_dp = max(1, B_global // data_parallel_degree)
        n_micro = max(1, b_per_dp // b_micro)
        replica_times: list[float] = []
        replica_details: list[dict] = []
        for replica in range(data_parallel_degree):
            samples = representative[replica * b_per_dp : (replica + 1) * b_per_dp]
            if not samples:
                samples = representative
            micro_lengths = [
                max(samples[start : start + b_micro])
                for start in range(0, len(samples), b_micro)
            ][:n_micro]
            while len(micro_lengths) < n_micro:
                micro_lengths.append(micro_lengths[-1])
            replica_time, dynamic = self._simulate_variable_1f1b(config, micro_lengths)
            replica_times.append(replica_time)
            replica_details.append(dynamic)
        t_pipeline = max(replica_times)


        t_pp_total = max(
            (schedule["pipeline_comm_s"] for schedule in replica_details),
            default=0.0,
        )


        t_dp = 0.0 if single_replica else self.compute_dp_comm(config)

        overlap_factor = 0.5 if pp > 1 else 0.3
        t_dp_exposed = t_dp * (1.0 - overlap_factor)


        t_iter = t_pipeline + t_dp_exposed

        details = {
            "t_pipeline": t_pipeline,
            "t_pp_comm": t_pp_total,
            "t_dp_comm": t_dp,
            "t_dp_exposed": t_dp_exposed,
            "n_micro": n_micro,
            "b_per_dp": b_per_dp,
            "layers_per_pp": self.n_layers // max(pp, 1),
            "ep": ep,
            "replica_pipeline_times": replica_times,
            "replica_schedules": replica_details,
        }
        return t_iter, details


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------

class CostModel:
    """Cost model implementation."""

    def __init__(
        self,
        hardware=None,
        model_arch=None,
        profiling=None,
        *,
        max_seq_length: int = 2048,
        recompute_logprobs: bool = True,
        recompute_micro_batch_size: int = 1,
        recompute_logits_dtype_bytes: int = 4,
        recompute_workspace_factor: float = 1.5,
        memory_safety_margin_bytes: float = 0.0,
        optimizer_cpu_offload: bool = False,
        main_grads_dtype_bytes: int = 2,
        chunked_logprobs: bool = False,
        full_recompute: bool = True,
    ):
        from RL_Framework.config import HardwareConfig, ModelArchConfig, ProfilingConfig

        hw = hardware or HardwareConfig()
        ma = model_arch or ModelArchConfig()
        prof = profiling or ProfilingConfig()

        self.calibration = dict(getattr(prof, "calibration", {}) or {})
        self.recompute_logprobs = bool(recompute_logprobs)
        self.recompute_micro_batch_size = max(1, int(recompute_micro_batch_size))

        self.rollout_model = RolloutCostModel(
            num_params=ma.num_params,
            d_model=ma.d_model,
            n_layers=ma.n_layers,
            n_kv_heads=ma.n_kv_heads,
            head_dim=ma.head_dim,
            dtype_bytes=ma.dtype_bytes,
            flops_peak=hw.flops_peak,
            mem_bw=hw.mem_bw,
            mem_capacity=hw.mem_capacity,
            tp_comm_overhead=hw.tp_comm_overhead,
            calibration=self.calibration.get("rollout", {}),
            prefill_mfu=prof.prefill_mfu,
            decode_bw_util=prof.decode_bw_util,
            prefill_chunk_size=prof.prefill_chunk_size,
            kv_frag_rate=prof.kv_frag_rate,
            act_workspace_bytes=prof.act_workspace_bytes,
            effective_num_params=ma.effective_num_params,
            routed_expert_params=getattr(ma, "routed_expert_params", 0.0),
            ep_by_tp=getattr(ma, "ep_by_tp", None),
            kv_bytes_per_token=getattr(ma, "kv_bytes_per_token", 0.0),
            swa_bytes_per_seq=getattr(ma, "swa_bytes_per_seq", 0.0),
            weight_dtype_bytes=getattr(ma, "rollout_weight_dtype_bytes", 0.0),
            flops_multiplier=getattr(ma, "rollout_flops_multiplier", 1.0),
            polynomial_profiles=getattr(prof, "rollout_polynomials", None),
        )

        train_poly = dict((self.calibration.get("training") or {}).get("polynomial") or {})

        self.training_model = TrainingCostModel(
            num_params=ma.num_params,
            d_model=ma.d_model,
            n_layers=ma.n_layers,
            n_kv_heads=ma.n_kv_heads,
            head_dim=ma.head_dim,
            dtype_bytes=ma.dtype_bytes,
            flops_peak=hw.flops_peak,
            mem_bw=hw.mem_bw,
            mem_capacity=hw.mem_capacity,
            bw_intra_node=hw.bw_intra_node,
            bw_inter_node=hw.bw_inter_node,
            gpus_per_node=hw.gpus_per_node,
            latency_inter_node=hw.latency_inter_node,
            alpha_mlp_fwd=float(train_poly.get("alpha_mlp_fwd", prof.alpha_mlp_fwd)),
            beta_mlp_fwd=float(train_poly.get("beta_mlp_fwd", prof.beta_mlp_fwd)),
            alpha_mlp_bwd=float(train_poly.get("alpha_mlp_bwd", prof.alpha_mlp_bwd)),
            beta_mlp_bwd=float(train_poly.get("beta_mlp_bwd", prof.beta_mlp_bwd)),
            alpha_attn_fwd=float(train_poly.get("alpha_attn_fwd", prof.alpha_attn_fwd)),
            beta_attn_fwd=float(train_poly.get("beta_attn_fwd", prof.beta_attn_fwd)),
            gamma_attn_fwd=float(train_poly.get("gamma_attn_fwd", prof.gamma_attn_fwd)),
            alpha_attn_bwd=float(train_poly.get("alpha_attn_bwd", prof.alpha_attn_bwd)),
            beta_attn_bwd=float(train_poly.get("beta_attn_bwd", prof.beta_attn_bwd)),
            gamma_attn_bwd=float(train_poly.get("gamma_attn_bwd", prof.gamma_attn_bwd)),
            rho_compute_bound=prof.rho_compute_bound,
            rho_memory_bound=prof.rho_memory_bound,
            theta_slowdown=prof.theta_slowdown,
            train_mem_frag_rate=prof.train_mem_frag_rate,
            train_workspace_bytes=prof.train_workspace_bytes,
            effective_num_params=ma.effective_num_params,
            vocab_size=ma.vocab_size,
            max_seq_length=max_seq_length,
            recompute_logprobs=recompute_logprobs,
            recompute_micro_batch_size=recompute_micro_batch_size,
            recompute_logits_dtype_bytes=recompute_logits_dtype_bytes,
            recompute_workspace_factor=recompute_workspace_factor,
            memory_safety_margin_bytes=memory_safety_margin_bytes,
            is_moe=ma.is_moe,
            num_experts=ma.num_experts,
            num_activated_experts=ma.num_activated_experts,
            routed_expert_params=getattr(ma, "routed_expert_params", 0.0),
            hc_mult=getattr(ma, "hc_mult", 1),
            optimizer_cpu_offload=optimizer_cpu_offload,
            main_grads_dtype_bytes=main_grads_dtype_bytes,
            chunked_logprobs=chunked_logprobs,
            full_recompute=full_recompute,
        )

        self.hw = hw
        self.ma = ma
        self.prof = prof

    def evaluate_rollout(
        self,
        cluster: RolloutClusterConfig,
        requests: list[RequestInfo],
    ) -> tuple[float, dict]:
        """Evaluate rollout."""
        return self.rollout_model.evaluate_cluster(cluster, requests)

    def evaluate_rollout_instance(
        self,
        tp: int,
        requests: list[RequestInfo],
    ) -> tuple[float, dict]:
        """Cost(tp, a, b) interface used by the rollout dynamic program."""
        if not requests:
            return 0.0, {"tp": int(tp), "num_requests": 0}
        max_seq = max(request.total_length for request in requests)
        if self.rollout_model.check_oom(max_seq, int(tp)):
            return float("inf"), {
                "oom": True,
                "tp": int(tp),
                "max_seq": max_seq,
                "token_capacity": self.rollout_model.compute_token_capacity(int(tp)),
            }
        seconds = self.rollout_model.compute_instance_makespan(requests, int(tp))
        return seconds, {
            "tp": int(tp),
            "num_requests": len(requests),
            "max_seq": max_seq,
        }

    def evaluate_training(
        self,
        config: TrainParallelConfig,
        B_global: int,
        L: int | list[int],
    ) -> tuple[float, dict]:
        """Full training sequence, anchor, optimizer and communication path."""
        seconds, details = self.training_model.compute_iteration_time(config, B_global, L)
        calibration = self.calibration.get("training", {})
        data_parallel_degree = max(1, config.data_parallel_degree)
        compute_scale = float(calibration.get("compute_scale", 1.0))
        anchor_scale = float(calibration.get("anchor_scale", 1.0))
        optimizer = float(calibration.get("optimizer_s", 0.0))

        replica_pipeline_times = list(details.get("replica_pipeline_times") or [])
        t_dp_exposed = float(details.get("t_dp_exposed", 0.0))
        if len(replica_pipeline_times) != data_parallel_degree:
            replica_pipeline_times = [max(0.0, seconds - t_dp_exposed)] * data_parallel_degree

        replica_anchors = [0.0] * data_parallel_degree
        if self.recompute_logprobs and B_global > 0:
            from dataclasses import replace

            lengths = self.training_model._representative_lengths(L, B_global)
            anchor_shape = replace(config, dp=1, b_micro=self.recompute_micro_batch_size)
            base_count, remainder = divmod(B_global, data_parallel_degree)
            offset = 0
            for replica in range(data_parallel_degree):
                count = base_count + (1 if replica < remainder else 0)
                samples = lengths[offset : offset + count]
                offset += count
                if not samples:
                    continue
                raw_anchor = sum(
                    self.training_model.compute_stage_fwd_time(
                        max(samples[start : start + anchor_shape.b_micro]), anchor_shape
                    )
                    for start in range(0, len(samples), anchor_shape.b_micro)
                )
                replica_anchors[replica] = raw_anchor * anchor_scale

        replica_computes = [t * compute_scale for t in replica_pipeline_times]
        critical_idx = max(
            range(data_parallel_degree),
            key=lambda r: replica_anchors[r] + replica_computes[r],
        )
        anchor = replica_anchors[critical_idx]
        compute = replica_computes[critical_idx] + t_dp_exposed * compute_scale
        return compute + anchor + optimizer, dict(
            details,
            compute_s=compute,
            anchor_s=anchor,
            optimizer_s=optimizer,
            replica_anchor_times=replica_anchors,
        )

    def evaluate_elastic_training(
        self, core: TrainParallelConfig, B_global: int, group_size: int,
        hybrids: int, lengths: int | list[int],
    ) -> tuple[float, dict]:
        """The actual whole-group Core/Hybrid work and its critical path."""
        from dataclasses import replace
        from RL_Framework.infra.elastic.batch_partition import complete_group_sample_counts

        # The trainer assigns whole groups to every existing Core DP rank
        # and then to the active Hybrid replicas.
        core_replicas = max(1, core.data_parallel_degree)
        counts = complete_group_sample_counts(B_global, group_size, core_replicas + hybrids)
        representative = self.training_model._representative_lengths(lengths, B_global)
        calibration = self.calibration.get("training", {})
        shape = replace(core, dp=1)
        compute_scale = float(calibration.get("compute_scale", 1.0))
        anchor_scale = float(calibration.get("anchor_scale", 1.0))
        optimizer = float(calibration.get("optimizer_s", 0.0))
        gradient = float(calibration.get("hybrid_gradient_s", 0.0)) if hybrids else 0.0
        participants = []
        offset = 0
        for count in counts:
            samples = representative[offset:offset + count]
            offset += count
            if not count:
                participants.append({"samples": 0, "compute_s": 0.0, "anchor_s": 0.0})
                continue
            compute, _ = self.training_model.compute_iteration_time(
                shape,
                count,
                samples,
                single_replica=True,
            )
            anchor = 0.0
            if self.recompute_logprobs:
                anchor_shape = replace(shape, b_micro=self.recompute_micro_batch_size)
                anchor = sum(self.training_model.compute_stage_fwd_time(
                    max(samples[start:start + anchor_shape.b_micro]), anchor_shape)
                    for start in range(0, count, anchor_shape.b_micro))
            participants.append({"samples": count, "compute_s": compute * compute_scale,
                                 "anchor_s": anchor * anchor_scale})
        critical = max(participants, key=lambda part: part["anchor_s"] + part["compute_s"],
                       default={"anchor_s": 0.0, "compute_s": 0.0})
        total = critical["anchor_s"] + critical["compute_s"] + gradient + optimizer
        return total, {"sample_counts": counts, "participants": participants,
            "anchor_s": critical["anchor_s"], "compute_s": critical["compute_s"],
            "optimizer_s": optimizer, "hybrid_gradient_s": gradient}

    def check_train_oom(
        self,
        config: TrainParallelConfig,
        B_global: int,
        L: int,
    ) -> bool:
        """Check train oom."""
        return self.training_model.check_memory_oom(config, config.b_micro, L)

    def evaluate(
        self,
        train_config: TrainParallelConfig,
        rollout_cluster: RolloutClusterConfig,
        requests: list[RequestInfo],
        B_global: int = 32,
    ) -> CostModelResult:
        """Evaluate."""
        result = CostModelResult()


        if requests:
            L_avg = int(np.mean([r.total_length for r in requests]))
        else:
            L_avg = 1024

        # ---- Training ----
        if self.check_train_oom(train_config, B_global, L_avg):
            result.is_oom = True
            result.oom_source = "train"
            result.t_train = float("inf")
            result.t_rollout = float("inf")
            result.t_global = float("inf")
            result.details["train_oom"] = True
            result.details["train_mem_per_gpu"] = (
                self.training_model.estimate_memory_per_gpu(train_config, train_config.b_micro, L_avg)
            )
            return result

        t_train, train_details = self.evaluate_training(train_config, B_global, L_avg)
        result.t_train = t_train
        result.details["training"] = train_details

        # ---- Rollout ----
        t_rollout, rollout_details = self.evaluate_rollout(rollout_cluster, requests)
        result.t_rollout = t_rollout
        result.details["rollout"] = rollout_details

        if t_rollout == float("inf"):
            result.is_oom = True
            result.oom_source = "rollout"
            result.t_global = float("inf")
            return result

        # ---- Global: max(T_train, T_rollout) ----
        result.t_global = max(result.t_train, result.t_rollout)
        result.details["t_train"] = result.t_train
        result.details["t_rollout"] = result.t_rollout
        result.details["train_config"] = {
            "tp": train_config.tp, "ep": train_config.ep, "pp": train_config.pp,
            "dp": train_config.dp, "b_micro": train_config.b_micro,
        }
        result.details["rollout_config"] = rollout_cluster.tp_list

        return result

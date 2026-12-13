import math

from RL_Framework.config import (
    AsyncRLConfig,
    GlobalResourcePlannerConfig,
    HardwareConfig,
    ModelArchConfig,
    ProfilingConfig,
)
from RL_Framework.infra.cost_model.global_resource_planner import GlobalResourcePlanner
from RL_Framework.infra.cost_model.model import (
    CostModel,
    RequestInfo,
    TrainParallelConfig,
)
from RL_Framework.infra.cost_model.optimizer import generate_training_configs


def test_train_parallel_config_ep_shares_tp_cp_and_etp1():
    tc = TrainParallelConfig(
        tp=8, pp=2, cp=4, dp=2, ep=32, etp=1, ep_shares_tp_cp=True, b_micro=1
    )
    assert tc.n_gpus == 128
    assert tc.expert_dp_degree == 2

    configs = generate_training_configs(
        n_total_gpus=64,
        allowed_tp=[8],
        allowed_pp=[2],
        allowed_cp=[2, 4],
        allowed_ep=[16, 32, 64],
        is_moe=True,
        num_experts=256,
        moe_ep_shares_tp_cp=True,
        expert_tensor_parallel_size=1,
        micro_batch_sizes=[1],
    )
    tuples = {(c.tp, c.pp, c.cp, c.dp, c.ep, c.n_gpus) for c in configs}
    assert (8, 2, 4, 1, 32, 64) in tuples
    assert (8, 2, 2, 1, 16, 32) in tuples
    assert (8, 2, 2, 1, 64, 32) not in tuples


def test_dsv4_128k_memory_cp_scaling_and_rollout_capacity():
    hw = HardwareConfig(gpus_per_node=8, mem_capacity=65.4e9)
    ma = ModelArchConfig(
        num_params=290.5e9,
        active_num_params=20.0e9,
        routed_expert_params=277.0e9,
        d_model=4096,
        n_layers=43,
        n_heads=64,
        n_kv_heads=1,
        head_dim=512,
        vocab_size=129280,
        is_moe=True,
        num_experts=256,
        num_activated_experts=6,
        hc_mult=4,
        kv_bytes_per_token=34560.0,
        swa_bytes_per_seq=4.2e6,
        ep_by_tp={4: 16, 8: 32},
    )
    prof = ProfilingConfig(train_workspace_bytes=2.5e9, act_workspace_bytes=4.0e9)
    cm_npu_opt = CostModel(
        hardware=hw, model_arch=ma, profiling=prof,
        max_seq_length=131072, recompute_logprobs=True,
        memory_safety_margin_bytes=6.0e9,
        optimizer_cpu_offload=False, main_grads_dtype_bytes=2,
        chunked_logprobs=False, full_recompute=True,
    )
    cm_cpu_opt = CostModel(
        hardware=hw, model_arch=ma, profiling=prof,
        max_seq_length=131072, recompute_logprobs=True,
        memory_safety_margin_bytes=6.0e9,
        optimizer_cpu_offload=True, main_grads_dtype_bytes=2,
        chunked_logprobs=True, full_recompute=True,
    )
    tc_cp1 = TrainParallelConfig(tp=8, pp=2, cp=1, dp=4, ep=32, etp=1, ep_shares_tp_cp=True, b_micro=1)
    tc_cp4_dp2 = TrainParallelConfig(tp=8, pp=2, cp=4, dp=2, ep=32, etp=1, ep_shares_tp_cp=True, b_micro=1)
    tc_cp4 = TrainParallelConfig(tp=8, pp=2, cp=4, dp=1, ep=32, etp=1, ep_shares_tp_cp=True, b_micro=1)
    tc_cp8 = TrainParallelConfig(tp=8, pp=2, cp=8, dp=1, ep=64, etp=1, ep_shares_tp_cp=True, b_micro=1)

    mem_cp1 = cm_cpu_opt.training_model.estimate_memory_per_gpu(tc_cp1, 1, 131072)
    mem_huawei_cp4 = cm_npu_opt.training_model.estimate_memory_per_gpu(tc_cp4_dp2, 1, 131072)
    mem_cp4 = cm_cpu_opt.training_model.estimate_memory_per_gpu(tc_cp4, 1, 131072)
    mem_cp8 = cm_cpu_opt.training_model.estimate_memory_per_gpu(tc_cp8, 1, 131072)
    assert mem_huawei_cp4 > mem_cp4 > mem_cp8
    assert mem_cp1 > mem_cp4
    assert cm_npu_opt.check_train_oom(tc_cp4_dp2, 32, 131072)
    assert not cm_npu_opt.check_train_oom(tc_cp8, 32, 131072)
    assert not cm_cpu_opt.check_train_oom(tc_cp4, 32, 131072)
    assert not cm_cpu_opt.check_train_oom(tc_cp8, 32, 131072)

    cap_tp4 = cm_cpu_opt.rollout_model.compute_token_capacity(4)
    cap_tp8 = cm_cpu_opt.rollout_model.compute_token_capacity(8)
    assert cap_tp8 > 2 * 131072
    assert cap_tp8 > cap_tp4


def test_grp_128_npu_selects_cp_and_heterogeneous_rollout():
    hw = HardwareConfig(
        gpus_per_node=8, mem_capacity=65.4e9, flops_peak=320e12, mem_bw=1.6e12,
        bw_intra_node=392e9, bw_inter_node=50e9, tp_comm_overhead=2e-5,
    )
    ma = ModelArchConfig(
        num_params=290.5e9, active_num_params=20.0e9, routed_expert_params=277.0e9,
        d_model=4096, n_layers=43, n_heads=64, n_kv_heads=1, head_dim=512,
        vocab_size=129280, is_moe=True, num_experts=256, num_activated_experts=6,
        hc_mult=4, kv_bytes_per_token=34560.0, swa_bytes_per_seq=4.2e6,
        ep_by_tp={4: 16, 8: 32},
    )
    cfg = AsyncRLConfig(
        model_path="/tmp/dsv4", n_total_gpus=128, train_gpus=64, rollout_gpus=64, vllm_tp_size=8,
        batch_size=32, micro_batch_size=1, max_seq_length=131072,
        train_backend="megatron_core", megatron_model_family="default",
        megatron_use_transformer_engine=True,
        megatron_optimizer_cpu_offload=True, megatron_grad_reduce_in_fp32=False,
        train_tp_size=8, train_pp_size=2, train_cp_size=4, train_ep_size=32,
        expert_tensor_parallel_size=1,
        hardware=hw, model_arch=ma,
        profiling=ProfilingConfig(train_workspace_bytes=2.5e9, act_workspace_bytes=4.0e9),
        global_resource_planner=GlobalResourcePlannerConfig(
            enabled=True, warmup_steps=0, min_history_size=1,
            allowed_train_tp=[8], allowed_train_pp=[2], allowed_train_cp=[1, 2, 4, 8],
            allowed_train_ep=[16, 32, 64], allowed_rollout_tp=[4, 8],
            moe_ep_shares_tp_cp=True, chunked_logprobs=True,
            require_heterogeneous_rollout_tp=True, allocation_granularity_gpus=64,
            min_train_gpus=64, min_rollout_gpus=64, micro_batch_sizes=[1],
            memory_budget_safety_margin_bytes=6.0e9,
        ),
    )
    planner = GlobalResourcePlanner.from_config(cfg)
    reqs = [RequestInfo(prompt_length=90000, gen_length=30000) for _ in range(16)] + [
        RequestInfo(prompt_length=4000, gen_length=4000) for _ in range(16)
    ]
    batch_dicts = [{"prompt_length": x.prompt_length, "gen_length": x.gen_length} for x in reqs]
    decision = planner.plan_if_needed(step=0, config=cfg, batch=batch_dicts)
    plan = decision.candidate_plan or decision.current_plan
    assert plan is not None
    assert plan.train_config.cp in (2, 4, 8)
    assert plan.train_config.ep_shares_tp_cp is True
    assert set(plan.rollout_config.tp_list) == {4, 8}
    assert sum(plan.rollout_config.tp_list) == plan.rollout_gpus
    assert plan.train_gpus + plan.rollout_gpus == 128
    assert math.isfinite(plan.t_global)


def test_dsv4_w8a8_rollout_capacity_and_speedup():
    hw = HardwareConfig(
        gpus_per_node=8, mem_capacity=65.4e9, flops_peak=320e12, mem_bw=1.6e12,
        bw_intra_node=392e9, bw_inter_node=50e9, tp_comm_overhead=2e-5,
    )
    prof = ProfilingConfig(kv_frag_rate=0.04, act_workspace_bytes=4.0e9)
    ma_bf16 = ModelArchConfig(
        num_params=290.5e9, active_num_params=20.0e9, routed_expert_params=277.0e9,
        d_model=4096, n_layers=43, n_heads=64, n_kv_heads=1, head_dim=512,
        vocab_size=129280, is_moe=True, num_experts=256, num_activated_experts=6,
        hc_mult=4, kv_bytes_per_token=34560.0, swa_bytes_per_seq=4.2e6,
        ep_by_tp={4: 8, 8: 8},
    )
    ma_w8a8 = ModelArchConfig(
        num_params=290.5e9, active_num_params=20.0e9, routed_expert_params=277.0e9,
        d_model=4096, n_layers=43, n_heads=64, n_kv_heads=1, head_dim=512,
        vocab_size=129280, is_moe=True, num_experts=256, num_activated_experts=6,
        hc_mult=4, kv_bytes_per_token=34560.0, swa_bytes_per_seq=4.2e6,
        ep_by_tp={4: 8, 8: 8}, rollout_weight_dtype_bytes=1.08, rollout_flops_multiplier=1.6,
    )
    cm_bf16 = CostModel(hardware=hw, model_arch=ma_bf16, profiling=prof, max_seq_length=131072)
    cm_w8a8 = CostModel(hardware=hw, model_arch=ma_w8a8, profiling=prof, max_seq_length=131072)
    # BF16 cannot fit single-node 8x64GB (ep=8 -> 70.8GB weights/card > 65.4GB), W8A8 fits ~39.2GB weights/card!
    assert cm_bf16.rollout_model.compute_token_capacity(8) == 0
    assert cm_w8a8.rollout_model.compute_token_capacity(8) > 131072
    assert cm_w8a8.rollout_model.compute_token_capacity(4) > 32768
    t_w8a8 = cm_w8a8.rollout_model.compute_prefill_step_time(1, 1024, 8)
    t_bf16 = cm_bf16.rollout_model.compute_prefill_step_time(1, 1024, 8)
    assert t_w8a8 < t_bf16


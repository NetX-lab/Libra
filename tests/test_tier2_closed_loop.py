"""CPU-safe unit and dry-run tests for Tier 2 (8-GPU / 4-GPU closed loop & Google Colab)."""

import asyncio
import importlib.util
import json
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch

from repro.tier2_four_gpu_closed_loop.launch_4gpu import (
    COLAB_TIER_PRESETS,
    REPO_ROOT,
    build_run_plan,
    materialize_run_plan,
)
from RL_Framework.config import AsyncRLConfig
from RL_Framework.engine.train_engine import _resolve_train_dtype
from RL_Framework.infra.scheduling.cmlfq_cost_scheduler import CMLFQCostScheduler
from RL_Framework.infra.scheduling.factory import SchedulerFactory
from RL_Framework.infra.scheduling.load_balance import LoadBalanceScheduler


SAMPLE_DATASET = (
    REPO_ROOT / "repro/tier2_four_gpu_closed_loop/sample_data/dapo_math_mini.jsonl"
)
COST_PROFILE = (
    REPO_ROOT / "repro/tier2_four_gpu_closed_loop/sample_data/dapo_cost_profile.json"
)
CONFIG_8GPU = REPO_ROOT / "repro/tier2_four_gpu_closed_loop/config_8gpu_qwen3_4b.yaml"
CONFIG_4GPU = REPO_ROOT / "repro/tier2_four_gpu_closed_loop/config_4gpu_qwen3_4b.yaml"
CONFIG_COLAB = REPO_ROOT / "repro/tier2_four_gpu_closed_loop/config_colab_1gpu.yaml"
COLAB_NOTEBOOK = (
    REPO_ROOT / "repro/tier2_four_gpu_closed_loop/colab_quickstart.ipynb"
)
LAUNCH_SCRIPT = REPO_ROOT / "repro/tier2_four_gpu_closed_loop/launch_4gpu.py"
RUN_8GPU_SH = REPO_ROOT / "repro/tier2_four_gpu_closed_loop/run_8gpu.sh"


def test_dapo_math_mini_dataset():
    lines = SAMPLE_DATASET.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 64

    prompt_ids: set[str] = set()
    box_re = re.compile(r"\\boxed\s*\{(.*?)\}", re.DOTALL)
    has_grader = importlib.util.find_spec("latex2sympy2") is not None
    if has_grader:
        from RL_Framework.env.dapo_math_reward import dapo_math_reward_fn

    for raw in lines:
        row = json.loads(raw)
        assert row["prompt_id"]
        assert row["prompt_id"] not in prompt_ids
        prompt_ids.add(row["prompt_id"])
        assert row["question"].strip()
        assert row["ground_truth"] == row["answer"]
        assert int(row["ground_truth"]) >= 0
        assert row["data_source"] == "dapo_math_mini"
        completion = f"Let us solve carefully.\nFinal answer: \\boxed{{{row['ground_truth']}}}."
        extracted = box_re.findall(completion)
        assert extracted and extracted[-1] == row["ground_truth"]
        if has_grader:
            assert (
                dapo_math_reward_fn(
                    row["question"],
                    completion,
                    ground_truth=row["ground_truth"],
                )
                == 1.0
            )


def test_static_tier2_and_colab_yaml_configs():
    cfg_4gpu = AsyncRLConfig.from_yaml(str(CONFIG_4GPU))
    assert cfg_4gpu.train_gpus == 1
    assert cfg_4gpu.rollout_gpus == 3
    assert cfg_4gpu.rollout_weight_reload_method == "inplace"
    instances_4gpu = cfg_4gpu.heterogeneous_rollout.instances
    assert [(i.tp, i.port) for i in instances_4gpu] == [(1, 18920), (2, 18921)]
    sched_4gpu = SchedulerFactory.create(
        cfg_4gpu.heterogeneous_rollout.scheduling.scheduler_type,
        cfg_4gpu.heterogeneous_rollout,
    )
    assert isinstance(sched_4gpu, CMLFQCostScheduler)

    cfg_colab = AsyncRLConfig.from_yaml(str(CONFIG_COLAB))
    assert cfg_colab.train_gpus == 1
    assert cfg_colab.rollout_gpus == 1
    assert cfg_colab.rollout_weight_reload_method == "inplace"
    assert len(cfg_colab.heterogeneous_rollout.instances) == 1
    assert cfg_colab.heterogeneous_rollout.instances[0].tp == 1
    sched_colab = SchedulerFactory.create(
        cfg_colab.heterogeneous_rollout.scheduling.scheduler_type,
        cfg_colab.heterogeneous_rollout,
    )
    assert isinstance(sched_colab, LoadBalanceScheduler)


def test_launch_4gpu_dry_run_slurm_free(tmp_path: Path):
    env = dict(os.environ)
    env.pop("SLURM_JOB_ID", None)

    out_dir = tmp_path / "ab_runs"
    proc = subprocess.run(
        [
            sys.executable,
            str(LAUNCH_SCRIPT),
            "--mode",
            "4gpu",
            "--policy",
            "all",
            "--gpus",
            "0,1,2,3",
            "--output-dir",
            str(out_dir),
            "--dry-run",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Dry-Run Launch Plan" in proc.stdout

    for expected_dir in ("round_robin_42", "least_connections_42", "cmlfq_cost_42"):
        run_dir = out_dir / expected_dir
        assert (run_dir / "config.yaml").is_file()
        assert (run_dir / "launch_plan.json").is_file()
        loaded = AsyncRLConfig.from_yaml(str(run_dir / "config.yaml"))
        assert loaded.train_gpus == 1
        assert loaded.rollout_gpus == 3

        plan = json.loads((run_dir / "launch_plan.json").read_text(encoding="utf-8"))
        assert plan["train_spec"]["cuda_visible_devices"] == "0"
        assert plan["train_spec"]["env_overrides"] == {
            "RANK": "0",
            "LOCAL_RANK": "0",
            "WORLD_SIZE": "1",
        }
        assert [s["cuda_visible_devices"] for s in plan["rollout_specs"]] == ["1", "2,3"]
        assert [s["port"] for s in plan["rollout_specs"]] == [18920, 18921]

    offload_plan = build_run_plan(
        mode="4gpu",
        policy="cmlfq_cost",
        gpus=[4, 5, 6, 7],
        output_dir=tmp_path / "offload",
        dataset_path=SAMPLE_DATASET,
        kv_backend="cpu_offload",
    )
    materialize_run_plan(offload_plan)
    assert "LIBRA_KV_STORAGE_PATH" in offload_plan["env_overrides"]
    assert offload_plan["train_spec"]["cuda_visible_devices"] == "4"
    assert [s["cuda_visible_devices"] for s in offload_plan["rollout_specs"]] == [
        "5",
        "6,7",
    ]
    assert "--kv-transfer-config" in offload_plan["rollout_specs"][0]["command"]
    assert "LibraCPUOffloadConnector" in " ".join(
        offload_plan["rollout_specs"][0]["command"]
    )


@pytest.mark.parametrize("tier", list(COLAB_TIER_PRESETS.keys()))
def test_launch_colab_1gpu_tiers_dry_run(tmp_path: Path, tier: str):
    plan = build_run_plan(
        mode="colab-1gpu",
        policy="least_connections",
        gpus=[0],
        output_dir=tmp_path / tier,
        dataset_path=SAMPLE_DATASET,
        colab_tier=tier,
    )
    materialize_run_plan(plan)

    loaded = AsyncRLConfig.from_yaml(plan["config_path"])
    assert loaded.train_gpus == 1
    assert loaded.rollout_gpus == 1
    assert len(plan["rollout_specs"]) == 1
    assert plan["rollout_specs"][0]["cuda_visible_devices"] == "0"
    assert plan["train_spec"]["cuda_visible_devices"] == "0"

    if tier == "t4":
        assert plan["vllm_dtype"] == "half"
        assert plan["fsdp_dtype"] == "float32"
        assert plan["env_overrides"]["FSDP_DTYPE"] == "float32"
        assert plan["model"] == "Qwen/Qwen2.5-0.5B-Instruct"
        assert loaded.heterogeneous_rollout.gpu_memory_utilization == 0.30
    else:
        assert plan["vllm_dtype"] == "bfloat16"
        assert plan["fsdp_dtype"] == "bfloat16"

    if tier == "t4":
        proc = subprocess.run(
            [
                sys.executable,
                str(LAUNCH_SCRIPT),
                "--mode",
                "colab-1gpu",
                "--colab-tier",
                "t4",
                "--output-dir",
                str(tmp_path / "cli_t4"),
                "--dry-run",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        assert "colab-1gpu" in proc.stdout


def test_colab_notebook_structure():
    nb = json.loads(COLAB_NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    cell_types = [c["cell_type"] for c in nb["cells"]]
    assert "markdown" in cell_types
    assert "code" in cell_types

    all_text = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "colab.research.google.com/github/NetX-lab/Libra/blob/main/repro/tier2_four_gpu_closed_loop/colab_quickstart.ipynb" in all_text
    assert "repro/tier2_four_gpu_closed_loop/launch_4gpu.py" in all_text
    assert "--mode colab-1gpu" in all_text
    assert "repro/tier1_zero_gpu_replay/run_replay.py" in all_text
    assert "latex2sympy2" in all_text


def test_resolve_train_dtype(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FSDP_DTYPE", "float32")
    assert _resolve_train_dtype() is torch.float32

    monkeypatch.setenv("FSDP_DTYPE", "float16")
    assert _resolve_train_dtype() is torch.float16

    monkeypatch.setenv("FSDP_DTYPE", "bf16")
    assert _resolve_train_dtype() is torch.bfloat16

    monkeypatch.setenv("FSDP_DTYPE", "auto")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    assert _resolve_train_dtype() is torch.float32

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    assert _resolve_train_dtype() is torch.bfloat16

    monkeypatch.setenv("FSDP_DTYPE", "invalid_precision")
    with pytest.raises(ValueError, match="FSDP_DTYPE"):
        _resolve_train_dtype()


def test_dapo_math_workflow_populates_cmlfq_cost_distribution(
    monkeypatch: pytest.MonkeyPatch,
):
    if importlib.util.find_spec("latex2sympy2") is None:
        fake_l2s = types.ModuleType("latex2sympy2")
        fake_l2s.latex2sympy = lambda expr: expr  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "latex2sympy2", fake_l2s)
    if importlib.util.find_spec("word2number") is None:
        fake_w2n_pkg = types.ModuleType("word2number")
        fake_w2n = types.ModuleType("word2number.w2n")
        fake_w2n.word_to_num = lambda text: int(text)  # type: ignore[attr-defined]
        fake_w2n_pkg.w2n = fake_w2n  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "word2number", fake_w2n_pkg)
        monkeypatch.setitem(sys.modules, "word2number.w2n", fake_w2n)

    from RL_Framework.engine.heterogeneous_engine import HeterogeneousRolloutEngine
    from RL_Framework.workflow.dapo_math import DAPOMathWorkflow

    class _CharTokenizer:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return [ord(ch) for ch in text]

        def decode(self, tokens: list[int], skip_special_tokens: bool = True) -> str:
            del skip_special_tokens
            return "".join(chr(tok) for tok in tokens)

        def apply_chat_template(self, messages, **kwargs) -> str:
            del kwargs
            return "\n".join(msg["content"] for msg in messages)

    class _MockVLLM:
        def __init__(self, tokenizer: _CharTokenizer):
            self.base_url = "http://127.0.0.1:0"
            self._tokenizer = tokenizer

        async def generate(self, **kwargs):
            prompt = kwargs.get("prompt", "")
            # Fail Turn 1 ("DAPO-Math Validator" absent) -> succeed Turn 2 after feedback.
            if "DAPO-Math Validator" in prompt:
                text = "Revising the algebra step: $2x = 6$, so \\boxed{3}."
            else:
                text = "Initial attempt: $2x + 7 = 13$ gives \\boxed{999}."
            toks = self._tokenizer.encode(text)
            return {
                "text": text,
                "tokens": toks,
                "logprobs": [-0.1] * len(toks),
                "finish_reason": "stop",
            }

    class _RecordingEngine:
        def __init__(self, inner: HeterogeneousRolloutEngine):
            self._inner = inner
            self.route_infos: list[dict] = []

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

        async def generate(self, **kwargs):
            out = await self._inner.generate(**kwargs)
            self.route_infos.append(dict(out.get("_schedule_info", {})))
            return out

    cfg = AsyncRLConfig.from_yaml(str(CONFIG_4GPU))
    cfg.heterogeneous_rollout.scheduling.cmlfq_tree_path = ""
    cfg.heterogeneous_rollout.scheduling.cmlfq_kv_backend = "recompute"

    hetero = HeterogeneousRolloutEngine.from_config(cfg)
    tok = _CharTokenizer()
    hetero.engines = [_MockVLLM(tok), _MockVLLM(tok)]
    recorder = _RecordingEngine(hetero)

    workflow = DAPOMathWorkflow(
        tokenizer=tok,
        max_turns=2,
        max_new_tokens=512,
        max_seq_length=2048,
        max_prompt_tokens=256,
    )
    row = {
        "prompt_id": "dapo_mini_00",
        "question": "Solve for $x$: $2x + 7 = 13$.",
        "ground_truth": "3",
        "answer": "3",
    }

    async def _run_two():
        ep1 = await workflow.run_episode(recorder, row, version=0)
        dist_after_ep1 = hetero.scheduler.prefix_tree.residual_distribution(
            "dapo_mini_00",
            [hetero.scheduler._tool_registry.extract(ep1["tool_returns"][0])],
            hetero.scheduler._bucket_thresholds,
        )
        ep2 = await workflow.run_episode(recorder, row, version=0)
        return ep1, dist_after_ep1, ep2

    ep1, dist_after_ep1, ep2 = asyncio.run(_run_two())
    assert ep1["n_turns"] == 2
    assert ep2["n_turns"] == 2
    assert hetero.scheduler.prefix_tree.remaining_unit == "model_generated_tokens"
    assert dist_after_ep1, "Expected non-empty residual distribution after Episode 1"
    # Episode 2 Turn 2 is the 4th generate() call overall (indices 0,1 = ep1; 2,3 = ep2).
    assert len(recorder.route_infos) == 4
    assert recorder.route_infos[3]["reason"] == "distribution_cost"
    assert recorder.route_infos[3]["estimated_decode_seconds"] > 0.0


def test_static_tier2_8gpu_yaml_and_cost_profile():
    assert COST_PROFILE.is_file()
    cfg_8gpu = AsyncRLConfig.from_yaml(str(CONFIG_8GPU))
    assert cfg_8gpu.train_gpus == 1
    assert cfg_8gpu.rollout_gpus == 7
    assert cfg_8gpu.rollout_weight_reload_method == "inplace"
    instances_8gpu = cfg_8gpu.heterogeneous_rollout.instances
    assert [(i.tp, i.port) for i in instances_8gpu] == [
        (1, 18920),
        (2, 18921),
        (4, 18922),
    ]
    sched_8gpu = SchedulerFactory.create(
        cfg_8gpu.heterogeneous_rollout.scheduling.scheduler_type,
        cfg_8gpu.heterogeneous_rollout,
    )
    assert isinstance(sched_8gpu, CMLFQCostScheduler)
    assert set(sched_8gpu._bucket_thresholds.keys()) == {"short", "medium", "long"}


def test_launch_8gpu_dry_run_and_seeded_trees(tmp_path: Path):
    subprocess.run(["bash", "-n", str(RUN_8GPU_SH)], check=True)

    env = dict(os.environ)
    env.pop("SLURM_JOB_ID", None)
    out_dir = tmp_path / "ab_8gpu"
    proc = subprocess.run(
        [
            sys.executable,
            str(LAUNCH_SCRIPT),
            "--mode",
            "8gpu",
            "--policy",
            "all",
            "--gpus",
            "0,1,2,3,4,5,6,7",
            "--output-dir",
            str(out_dir),
            "--dry-run",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Mode: `8gpu`" in proc.stdout

    for expected_dir in (
        "round_robin_42",
        "least_connections_42",
        "cmlfq_42",
        "cmlfq_cost_42",
    ):
        run_dir = out_dir / expected_dir
        assert (run_dir / "config.yaml").is_file()
        assert (run_dir / "launch_plan.json").is_file()
        loaded = AsyncRLConfig.from_yaml(str(run_dir / "config.yaml"))
        assert loaded.train_gpus == 1
        assert loaded.rollout_gpus == 7
        assert loaded.micro_batch_size == 1

        plan = json.loads((run_dir / "launch_plan.json").read_text(encoding="utf-8"))
        assert plan["train_spec"]["cuda_visible_devices"] == "0"
        assert [s["cuda_visible_devices"] for s in plan["rollout_specs"]] == [
            "1",
            "2,3",
            "4,5,6,7",
        ]
        assert [s["port"] for s in plan["rollout_specs"]] == [18920, 18921, 18922]
        assert "--enable-prefix-caching" in plan["rollout_specs"][0]["command"]
        assert "--enforce-eager" not in plan["rollout_specs"][0]["command"]

    cmlfq_tree = json.loads((out_dir / "cmlfq_42" / "tree.json").read_text(encoding="utf-8"))
    assert cmlfq_tree["remaining_unit"] == "context_tokens"
    cost_tree = json.loads(
        (out_dir / "cmlfq_cost_42" / "tree.json").read_text(encoding="utf-8")
    )
    assert cost_tree["remaining_unit"] == "model_generated_tokens"


def test_8gpu_three_tier_routing_with_seeded_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    if importlib.util.find_spec("latex2sympy2") is None:
        fake_l2s = types.ModuleType("latex2sympy2")
        fake_l2s.latex2sympy = lambda expr: expr  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "latex2sympy2", fake_l2s)
    if importlib.util.find_spec("word2number") is None:
        fake_w2n_pkg = types.ModuleType("word2number")
        fake_w2n = types.ModuleType("word2number.w2n")
        fake_w2n.word_to_num = lambda text: int(text)  # type: ignore[attr-defined]
        fake_w2n_pkg.w2n = fake_w2n  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "word2number", fake_w2n_pkg)
        monkeypatch.setitem(sys.modules, "word2number.w2n", fake_w2n)

    from RL_Framework.engine.heterogeneous_engine import HeterogeneousRolloutEngine
    from RL_Framework.workflow.dapo_math import DAPOMathWorkflow

    class _CharTokenizer:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return [ord(ch) for ch in text]

        def decode(self, tokens: list[int], skip_special_tokens: bool = True) -> str:
            del skip_special_tokens
            return "".join(chr(tok) for tok in tokens)

        def apply_chat_template(self, messages, **kwargs) -> str:
            del kwargs
            return "\n".join(msg["content"] for msg in messages)

    class _FixedMockVLLM:
        def __init__(self, tokenizer: _CharTokenizer):
            self.base_url = "http://127.0.0.1:0"
            self._tokenizer = tokenizer

        async def generate(self, **kwargs):
            text = "Reasoning without box yet."
            toks = self._tokenizer.encode(text)
            return {
                "text": text,
                "tokens": toks,
                "logprobs": [-0.1] * len(toks),
                "finish_reason": "length",
            }

    class _RecordingEngine:
        def __init__(self, inner: HeterogeneousRolloutEngine):
            self._inner = inner
            self.route_infos: list[dict] = []

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

        async def generate(self, **kwargs):
            out = await self._inner.generate(**kwargs)
            self.route_infos.append(dict(out.get("_schedule_info", {})))
            return out

    rows_by_arch: dict[str, dict] = {}
    for raw in SAMPLE_DATASET.read_text(encoding="utf-8").splitlines():
        row = json.loads(raw)
        rows_by_arch.setdefault(row["archetype"], row)
    assert set(rows_by_arch) == {
        "short_clean",
        "short_recover",
        "medium",
        "long_unambig",
        "long_cascading",
    }

    tok = _CharTokenizer()
    workflow = DAPOMathWorkflow(
        tokenizer=tok,
        max_turns=3,
        max_new_tokens=1792,
        max_seq_length=6144,
        max_prompt_tokens=512,
    )

    tp_routes_by_policy: dict[str, dict[str, list[int]]] = {}
    for policy in ("cmlfq", "cmlfq_cost"):
        plan = build_run_plan(
            mode="8gpu",
            policy=policy,
            gpus=list(range(8)),
            output_dir=tmp_path / policy,
            dataset_path=SAMPLE_DATASET,
        )
        materialize_run_plan(plan)
        cfg = AsyncRLConfig.from_yaml(plan["config_path"])
        hetero = HeterogeneousRolloutEngine.from_config(cfg)
        hetero.engines = [_FixedMockVLLM(tok) for _ in range(3)]
        rec = _RecordingEngine(hetero)

        tp_routes: dict[str, list[int]] = {}
        for arch in (
            "short_clean",
            "short_recover",
            "medium",
            "long_unambig",
            "long_cascading",
        ):
            before = len(rec.route_infos)
            asyncio.run(workflow.run_episode(rec, rows_by_arch[arch], version=0))
            tp_routes[arch] = [r["tp_degree"] for r in rec.route_infos[before:]]
        tp_routes_by_policy[policy] = tp_routes

    assert tp_routes_by_policy["cmlfq"]["short_clean"] == [1]
    assert tp_routes_by_policy["cmlfq"]["short_recover"] == [1, 1, 1]
    assert tp_routes_by_policy["cmlfq"]["medium"] == [1, 2]
    assert tp_routes_by_policy["cmlfq"]["long_unambig"] == [1, 4, 4]
    assert tp_routes_by_policy["cmlfq"]["long_cascading"] == [1, 1, 4]

    assert tp_routes_by_policy["cmlfq_cost"]["short_clean"] == [1]
    assert tp_routes_by_policy["cmlfq_cost"]["short_recover"] == [1, 1, 1]
    assert tp_routes_by_policy["cmlfq_cost"]["medium"] == [1, 2]
    assert tp_routes_by_policy["cmlfq_cost"]["long_unambig"] == [1, 4, 4]
    assert tp_routes_by_policy["cmlfq_cost"]["long_cascading"] == [1, 4, 4]


def test_benchmark_grp_dry_run_and_preflight_selection(tmp_path: Path) -> None:
    """GRP benchmark Phase 1 + Phase 2 dry-run selects 1 train + TP=[4,2,1] on 8 GPUs."""
    from types import SimpleNamespace

    from repro.tier2_four_gpu_closed_loop import benchmark_grp, launch_4gpu

    args = SimpleNamespace(
        model=benchmark_grp.DEFAULT_MODEL,
        dataset=str(launch_4gpu.DEFAULT_DATASET),
        output_dir=str(tmp_path / "grp_dry"),
        steps=None,
        batch_size=None,
        n_samples=2,
        sync_interval=None,
        seed=42,
        base_port=18920,
        gpu_memory_utilization=None,
        max_model_len=None,
        max_new_tokens=None,
        timeout_s=60.0,
        python_bin=sys.executable,
        plans=None,
        force=False,
        plan_only=False,
        dry_run=True,
    )
    summary = benchmark_grp.run_benchmark(args)
    assert (tmp_path / "grp_dry" / "grp_summary.json").exists()

    phase1 = summary["phase1_preflight_planning"]
    assert phase1["preflight_applied"] is True
    assert phase1["best_plan"]["train"]["n_gpus"] == 1
    assert phase1["best_plan"]["rollout"]["tp_list"] == [4, 2, 1]

    evals = phase1["plan_evaluations"]
    assert (
        evals["grp_optimal_1train_7rollout_hetero"]["predicted_t_global_s"]
        < evals["fixed_2train_6rollout_tp2"]["predicted_t_global_s"]
        < evals["fixed_4train_4rollout_tp1"]["predicted_t_global_s"]
    )

    plans = summary["phase2_materialized_plans"]
    assert set(plans) == {
        "fixed_4train_4rollout_tp1",
        "fixed_2train_6rollout_tp2",
        "grp_optimal_1train_7rollout_hetero",
    }
    assert plans["fixed_4train_4rollout_tp1"]["rollout_tp_list"] == [1, 1, 1, 1]
    assert plans["fixed_4train_4rollout_tp1"]["prefix_affinity"] is True
    assert plans["fixed_2train_6rollout_tp2"]["rollout_tp_list"] == [2, 2, 2]
    assert plans["fixed_2train_6rollout_tp2"]["prefix_affinity"] is True
    assert plans["grp_optimal_1train_7rollout_hetero"]["rollout_tp_list"] == [1, 2, 4]
    assert plans["grp_optimal_1train_7rollout_hetero"]["prefix_affinity"] is False
    assert all(p["config_validated"] for p in plans.values())


def test_benchmark_ehp_dry_run_and_elastic_lifecycle(tmp_path: Path) -> None:
    """EHP benchmark Phase 1 + Phase 2 + CPU Phase 3 dry-run checks lifecycle & gradient parity."""
    from types import SimpleNamespace

    from repro.tier2_four_gpu_closed_loop import benchmark_ehp

    args = SimpleNamespace(
        model=benchmark_ehp.DEFAULT_MODEL,
        dataset=str(benchmark_ehp.DEFAULT_DATASET),
        output_dir=str(tmp_path / "ehp_dry"),
        steps=2,
        warmup_steps=0,
        groups_per_batch=4,
        group_size=4,
        seq_len=64,
        micro_batch_size=2,
        lr=1e-4,
        seed=42,
        dry_run=True,
    )
    summary = benchmark_ehp.run_benchmark(args)
    assert (tmp_path / "ehp_dry" / "ehp_summary.json").exists()

    p1 = summary["phase1_cost_model"]
    assert p1["passed"] is True
    assert p1["lending_capacity_checks"]["borrow_3_from_tp1_tp2_reserve_4"] == 3
    assert p1["lending_capacity_checks"]["borrow_blocked_exceeds_reserve"] == 0
    assert (
        p1["bounded_update_time_estimates"]["borrow_3_gpus"]["bounded_update_time_s"]
        < p1["bounded_update_time_estimates"]["borrow_0_gpus"]["bounded_update_time_s"]
    )

    p2 = summary["phase2_lifecycle_and_ipc"]
    assert p2["passed"] is True
    assert p2["zero_sync_guard_passed"] is True
    assert p2["ipc_received_count"] == 3
    assert abs(p2["reduced_mean_verified"] - 2.5) < 1e-5

    p3 = summary["phase3_elastic_training"]
    assert p3["mode"] == "dry_run_cpu"
    for mode_name in ("static_core_1gpu", "ehp_borrow_1gpu", "ehp_borrow_3gpus"):
        assert p3["runs"][mode_name]["grad_norm_diff_vs_static"] < 1e-5
    assert p3["runs"]["ehp_borrow_1gpu"]["ipc_acks"] == 2
    assert p3["runs"]["ehp_borrow_3gpus"]["ipc_acks"] == 6



def test_la_mlfq_multiturn_reactive_length_promotion_and_inter_epoch_history():
    """LA-MLFQ promotes multi-turn trajectories once input_tokens exceeds short_th."""
    from RL_Framework.infra.scheduling.la_mlfq import LAMLFQScheduler

    sched = LAMLFQScheduler(
        buckets={
            "short": {"tp_degrees": [1], "max_tokens": 4200},
            "long": {"tp_degrees": [4], "max_tokens": 40960},
        },
        length_thresholds={"short": 4200, "long": 40960},
        migration_threshold=4200,
        history_ttl=5,
    )
    sched.register_instance(0, "tp1", 1)
    sched.register_instance(1, "tp4", 4)

    # Turn 0 (short context) -> routes to short (TP=1) and records "short" in history_table.
    r0 = sched.schedule(input_tokens=256, prompt_id="dapo_mt_001", n_samples=1, epoch=0)
    assert r0.tp_degree == 1
    assert r0.category == "short"
    sched.on_request_done(
        instance_index=r0.instance_index,
        prompt_id="dapo_mt_001",
        final_bucket=r0.category,
        output_tokens=256,
        reserved_tokens=r0.reserved_tokens,
    )
    assert sched.history_table.lookup("dapo_mt_001", current_epoch=0) == "short"

    # Turn 2 after generating 4,200 tokens (context = 4,712 > 4,200) -> promotes to long (TP=4).
    r2 = sched.schedule(input_tokens=4712, prompt_id="dapo_mt_001", n_samples=1, epoch=0)
    assert r2.tp_degree == 4
    assert r2.category == "long"
    assert r2.reason == "length_promotion"
    sched.on_request_done(
        instance_index=r2.instance_index,
        prompt_id="dapo_mt_001",
        final_bucket=r2.category,
        output_tokens=8800,
        reserved_tokens=r2.reserved_tokens,
    )
    assert sched.history_table.lookup("dapo_mt_001", current_epoch=0) == "long"

    # An early-finishing sibling rollout in "short" must not downgrade "long" back to "short".
    r_sib = sched.schedule(input_tokens=256, prompt_id="dapo_mt_001", n_samples=1, epoch=1)
    assert r_sib.tp_degree == 4
    assert r_sib.category == "long"
    assert r_sib.reason == "history_hit"
    sched.on_request_done(
        instance_index=r_sib.instance_index,
        prompt_id="dapo_mt_001",
        final_bucket="short",
        output_tokens=200,
        reserved_tokens=r_sib.reserved_tokens,
    )
    assert sched.history_table.lookup("dapo_mt_001", current_epoch=1) == "long"


def test_benchmark_grp_enables_cuda_graphs_and_prefix_caching_on_recompute(
    tmp_path: Path,
) -> None:
    """GRP Phase 2 recompute plans must enable CUDA graphs & prefix caching without CPU-offload flags."""
    from repro.tier2_four_gpu_closed_loop import benchmark_grp, launch_4gpu

    for spec in benchmark_grp.GRP_ALLOCATIONS:
        plan = benchmark_grp.build_grp_allocation_plan(
            spec,
            output_dir=tmp_path / "grp_cmd_check",
            dataset_path=launch_4gpu.DEFAULT_DATASET,
            model_path=None,
            steps=4,
            batch_size=16,
            n_samples=2,
            sync_interval=4,
            seed=42,
            base_port=18920,
            gpu_memory_utilization=None,
            max_model_len=None,
            max_new_tokens=None,
            python_bin=sys.executable,
        )
        assert plan["kv_storage_dir"] is None
        for rspec in plan["rollout_specs"]:
            cmd = rspec["command"]
            assert "--enable-prefix-caching" in cmd
            assert "--enforce-eager" not in cmd
            assert "--kv-transfer-config" not in cmd


def test_mode1_qwen3_32b_longtail_preset_and_static_yaml(tmp_path: Path) -> None:
    """Verify Mode 1 & Mode 2 Qwen3-32B long-tail 5-policy dry-run, trees, dataset, and arch YAML."""
    from RL_Framework.infra.scheduling.cmlfq_prefix_tree import CausalPrefixTree
    from RL_Framework.infra.scheduling.cmlfq_tool_state import (
        ExecutionStatus,
        PayloadSizeClass,
        ToolReturnState,
    )
    from RL_Framework.infra.scheduling.la_mlfq import LAMLFQScheduler
    from RL_Framework.scripts.summarize_scheduler_rl import summarize

    static_32b_yaml = (
        REPO_ROOT / "repro/tier2_four_gpu_closed_loop/config_qwen3_32b_longtail.yaml"
    )
    assert static_32b_yaml.is_file()
    cfg_static = AsyncRLConfig.from_yaml(str(static_32b_yaml))
    assert cfg_static.train_gpus == 4
    assert cfg_static.train_dp_size == 4
    assert cfg_static.rollout_gpus == 7
    assert cfg_static.max_seq_length == 40960
    assert cfg_static.heterogeneous_rollout.gpu_memory_utilization == 0.80
    assert cfg_static.model_arch.n_layers == 64
    assert cfg_static.model_arch.d_model == 5120
    assert cfg_static.model_arch.intermediate_size == 25600

    out_3tier = tmp_path / "q3_32b_3tier"
    proc = subprocess.run(
        [
            sys.executable,
            str(LAUNCH_SCRIPT),
            "--mode",
            "8gpu",
            "--preset",
            "qwen3-32b-longtail",
            "--policy",
            "all",
            "--rollout-host",
            "10.0.0.2",
            "--train-gpus",
            "0,1,2,3",
            "--gpus",
            "0,1,2,3,4,5,6",
            "--output-dir",
            str(out_3tier),
            "--dry-run",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Preset: `qwen3-32b-longtail`" in proc.stdout

    expected_policies = (
        "round_robin",
        "least_connections",
        "la_mlfq",
        "cmlfq",
        "cmlfq_cost",
    )
    for pol in expected_policies:
        run_dir = out_3tier / f"{pol}_42"
        loaded = AsyncRLConfig.from_yaml(str(run_dir / "config.yaml"))
        assert loaded.train_gpus == 4
        assert loaded.train_dp_size == 4
        assert loaded.rollout_gpus == 7
        assert loaded.max_seq_length == 40960
        assert loaded.heterogeneous_rollout.gpu_memory_utilization == 0.80
        assert [i.host for i in loaded.heterogeneous_rollout.instances] == [
            "10.0.0.2"
        ] * 3
        sched = SchedulerFactory.create(
            loaded.heterogeneous_rollout.scheduling.scheduler_type,
            loaded.heterogeneous_rollout,
        )
        if pol == "la_mlfq":
            assert isinstance(sched, LAMLFQScheduler)

        plan = json.loads((run_dir / "launch_plan.json").read_text(encoding="utf-8"))
        assert plan["train_spec"]["cuda_visible_devices"] == "0,1,2,3"
        assert "--nproc_per_node=4" in plan["train_spec"]["command"]
        for rspec in plan["rollout_specs"]:
            cmd = rspec["command"]
            assert "--max-num-seqs" in cmd
            assert cmd[cmd.index("--max-num-seqs") + 1] == "48"
            assert "--enable-prefix-caching" in cmd

        ds_file = run_dir / "dapo_qwen3_32b_3tier.jsonl"
        assert ds_file.is_file()
        rows = [json.loads(line) for line in ds_file.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 48
        assert all(isinstance(r["payload_size_class"], list) for r in rows)
        assert max(sum(r["turn_max_tokens"]) for r in rows) == 22056

    # Verify bimodal [small:failure] disagreement & Turn-3 long retention in seeded 3-tier tree.
    sf = ToolReturnState(
        "dapo_math_validator", PayloadSizeClass.SizeSmall, ExecutionStatus.ToolFailure
    )
    lf = ToolReturnState(
        "dapo_math_validator", PayloadSizeClass.SizeLarge, ExecutionStatus.ToolFailure
    )
    tree = CausalPrefixTree()
    tree.load(str(out_3tier / "cmlfq_cost_42" / "tree.json"))
    th_3tier = {"short": 1200, "medium": 5800, "long": 40960}
    node_sf = tree.lookup_with_fallback("__unseen__", [sf])
    node_lf3 = tree.lookup_with_fallback("__unseen__", [lf, lf, lf])
    assert tree.get_bucket_for_node(node_sf, th_3tier) is None
    assert tree.get_bucket_for_node(node_lf3, th_3tier) == "long"

    # Also check single-node 8-GPU 2-tier 32B plan (4 train + 3 rollout = 7 GPUs) & 1-step summarize.
    plan_2tier = build_run_plan(
        mode="4gpu",
        preset="qwen3-32b-longtail",
        policy="cmlfq_cost",
        gpus=[0, 1, 2, 3, 4, 5, 6],
        output_dir=tmp_path / "q3_32b_2tier",
        dataset_path=SAMPLE_DATASET,
    )
    materialize_run_plan(plan_2tier)
    assert plan_2tier["train_spec"]["cuda_visible_devices"] == "0,1,2,3"
    assert [s["cuda_visible_devices"] for s in plan_2tier["rollout_specs"]] == [
        "4",
        "5,6",
    ]

    # Verify summarize() handles 1-step trials cleanly and counts observed_tp_migrations.
    synth_root = tmp_path / "sum_1step"
    rdir = synth_root / "cmlfq_cost_42"
    (rdir / "control").mkdir(parents=True)
    (rdir / "control" / "ack_0.json").write_text("{}", encoding="utf-8")
    (rdir / "control" / "ack_1.json").write_text("{}", encoding="utf-8")
    (rdir / "completed.json").write_text(
        json.dumps({"start": 0.0, "end": 10.0, "total_steps": 1, "seed": 42}),
        encoding="utf-8",
    )
    (rdir / "steps.jsonl").write_text(
        json.dumps(
            {
                "step": 0,
                "generated_tokens": 1000,
                "stats": {
                    "step_time": 10.0,
                    "n_trajectories": 16,
                    "n_updates": 1,
                    "rollout_time": 6.0,
                    "train_time": 3.0,
                    "recompute_logprob_time": 0.0,
                    "weight_sync_time": 1.0,
                    "reward_mean": 0.5,
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (rdir / "generations.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"route": {"request_id": "req1", "tp_degree": 1}}),
                json.dumps({"route": {"request_id": "req1", "tp_degree": 4}}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    sum_out = summarize(synth_root)
    assert sum_out["runs"][0]["observed_tp_migrations"] == 1
    assert sum_out["runs"][0]["after_first_step_samples_per_second"] == pytest.approx(1.6)

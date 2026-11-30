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


def test_colab_quickstart_notebook_cells_compile_and_are_py310_safe() -> None:
    """Validate every code cell in colab_quickstart.ipynb compiles on Python 3.10/3.11."""
    import ast

    nb_path = REPO_ROOT / "repro" / "tier2_four_gpu_closed_loop" / "colab_quickstart.ipynb"
    notebook = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in notebook["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) == 4

    for idx, cell in enumerate(code_cells):
        raw_lines = cell.get("source", [])
        py_lines: list[str] = []
        in_shell_cont = False
        for line in raw_lines:
            stripped = line.lstrip()
            if in_shell_cont or stripped.startswith(("!", "%")):
                indent = line[: len(line) - len(stripped)]
                newline = "\n" if line.endswith("\n") else ""
                if not in_shell_cont:
                    py_lines.append(f"{indent}pass{newline}")
                elif newline:
                    py_lines.append(newline)
                in_shell_cont = line.rstrip("\n").endswith("\\")
            else:
                py_lines.append(line)
        source = "".join(py_lines)
        tree = compile(source, f"colab_cell_{idx}", "exec", flags=ast.PyCF_ONLY_AST)
        # Disallow PEP 701 nested identical quotes in f-strings (fails on Colab Python 3.10/3.11).
        for line_no, line in enumerate(py_lines, start=1):
            if 'f"' in line and '["' in line and line.index('f"') < line.index('["'):
                raise AssertionError(
                    f"Cell {idx} line {line_no} uses PEP 701 nested double quotes in f-string: {line!r}"
                )
        compile(tree, f"colab_cell_{idx}", "exec")



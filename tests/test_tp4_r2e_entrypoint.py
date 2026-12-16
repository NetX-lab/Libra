"""Exercise the documented Slurm command through the trainer module boundary."""

import importlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from types import SimpleNamespace

import pytest

from RL_Framework.config import load_config
from RL_Framework.examples import r2e_gym_1938329 as example


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("waterlevel", [False, True], ids=["default", "tp4-waterlevel"])
def test_slurm_wrapper_passes_bound_preset_to_formal_trainer(tmp_path, monkeypatch, waterlevel):
    # Stand in for the four allocated nodes. The real wrapper supervises the
    # rollout ready/stop handshake and launches the training step normally.
    scontrol = tmp_path / "scontrol"
    scontrol.write_text("#!/bin/sh\nprintf '%s\\n' core tp4 tp2 tp1\n")
    scontrol.chmod(0o755)
    srun_py = tmp_path / "srun.py"
    srun_py.write_text("""
import json, sys, time
from pathlib import Path
args = sys.argv[1:]
if "--node" in args:
    host = args[args.index("--node") + 1]
    Path(f"node-{host}.ready.json").write_text("[]")
    while not Path("controllers.stop").exists():
        time.sleep(.05)
else:
    Path("train-argv.json").write_text(json.dumps(args))
""")
    srun = tmp_path / "srun"
    srun.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(srun_py))} \"$@\"\n")
    srun.chmod(0o755)

    run, model, tasks = tmp_path / "run", tmp_path / "model", tmp_path / "tasks.jsonl"
    model.mkdir()
    tasks.touch()
    command = ["bash", ROOT / "scripts/submit_r2e_qwen3_14b_16gpu.slurm",
               "--source", ROOT, "--model", model, "--tasks", tasks, "--run-dir", run]
    if waterlevel:
        command.extend(["--config", ROOT / "configs/r2e_qwen3_14b_16gpu_tp4_waterlevel.yaml"])
    env = dict(os.environ, PYTHON=sys.executable, PATH=f"{tmp_path}:{os.environ['PATH']}",
               SLURM_JOB_ID="1", SLURM_GPUS_ON_NODE="4", SLURM_JOB_NODELIST="node[1-4]")
    subprocess.run(command, check=True, cwd=tmp_path, env=env, timeout=60)
    argv = json.loads((run / "train-argv.json").read_text())
    assert "--nodelist=core" in argv and "--nproc-per-node=4" in argv
    module = argv.index("--module") + 1
    assert argv[module:] == [
        "RL_Framework.examples.r2e_gym_1938329", "--config", str(run / "planned.yaml"), "--tasks", str(tasks)]

    calls = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("RL_Framework.examples.r2e_gym_async_rl.main", lambda **kwargs: calls.append(kwargs))
    importlib.import_module(argv[module]).main(argv[module + 1:])
    [training] = calls
    assert training["trainer_factory"] is example.HeldoutTrainer and training["data_path"] == str(tasks)
    config = training["config"]
    assert config.model_path == str(model) and config.rollout_nccl_host == "core"
    assert (config.train_tp_size, config.train_dp_size, config.batch_size, config.n_samples) == (4, 1, 96, 4)
    assert (config.total_steps, config.eval_interval, config.sync_interval) == (100, 0 if waterlevel else 20, 1)
    assert config.weight_sync_mode == "nccl"
    services = config.heterogeneous_rollout.instances
    assert [(s.host, s.gpus) for s in services] == [
        ("tp4", [0, 1, 2, 3]), ("tp2", [0, 1]), ("tp2", [2, 3]),
        ("tp1", [0]), ("tp1", [1]), ("tp1", [2]), ("tp1", [3])]
    planner = config.global_resource_planner
    assert planner.tp4_waterlevel_enabled is waterlevel
    assert planner.gradient_transport_backend == ("nccl" if waterlevel else "decoupled_ring")
    if waterlevel:
        assert planner.tp4_loan_target == services[0].instance_id
        assert planner.tp4_survivor_service_ids == [s.instance_id for s in services[1:]]
        assert (planner.tp4_borrow_threshold, planner.tp4_retain_threshold, planner.tp4_survivor_capacity) == (80, 80, 80)


def test_slurm_grp_uses_selected_core_processes_and_rollout_controllers(tmp_path):
    scontrol = tmp_path / "scontrol"
    scontrol.write_text("#!/bin/sh\nprintf '%s\\n' train-a train-b rollout\n")
    scontrol.chmod(0o755)
    cfg = load_config(str(ROOT / "configs/r2e_qwen3_14b_16gpu.yaml"))
    cfg.megatron_streaming_export = False
    planner = cfg.global_resource_planner
    planner.tp4_waterlevel_enabled = True
    planner.initial_allocation_strategy = "grp"
    planner.gradient_transport_backend = "nccl"
    planner.allowed_train_tp = [2]
    planner.allowed_train_pp = [1, 2]
    planner.min_train_gpus = 8
    planner.min_rollout_gpus = 4
    planner.rollout_node_tp_pattern = [2, 2]
    planner.trajectory_capacity_by_routes = {"rollout-1": 192}
    preset = tmp_path / "preset.yaml"
    cfg.to_yaml(str(preset))
    profile = tmp_path / "history.jsonl"
    profile.write_text('{"input_len": 2000, "output_len": 1000}\n')
    run = tmp_path / "planned"
    subprocess.run(["bash", ROOT / "scripts/submit_r2e_qwen3_14b_16gpu.slurm",
                    "--source", ROOT, "--model", tmp_path, "--tasks", profile, "--config", preset,
                    "--history-jsonl", profile, "--run-dir", run, "--plan-only"], check=True,
                   env=dict(os.environ, PYTHON=sys.executable, PATH=f"{tmp_path}:{os.environ['PATH']}",
                            SLURM_GPUS_ON_NODE="4", SLURM_JOB_ID="1", SLURM_JOB_NODELIST="node[1-3]"))
    planned = load_config(str(run / "planned.yaml"))
    placement = json.loads((run / "placement.json").read_text())
    assert (planned.train_tp_size, planned.train_dp_size, planned.train_pp_size) == (2, 4, 1)
    assert planned.max_concurrent_rollouts == 96
    assert planned.global_resource_planner.trajectory_capacity_by_routes == {"rollout-1": 192}
    assert not planned.megatron_streaming_export
    assert not planned.global_resource_planner.gradient_server_public_host
    assert planned.global_resource_planner.initial_allocation_applied
    assert placement["training_world_size"] == planned.train_gpus == 8
    assert set(placement["core_commands"]) == {"train-a", "train-b"}
    for index, node in enumerate(["train-a", "train-b"]):
        argv = placement["core_commands"][node]
        assert {f"--node-rank={index}", "--nnodes=2", "--nproc-per-node=4", f"--nodelist={node}",
                "--master-addr=train-a", "CUDA_VISIBLE_DEVICES=0,1,2,3"}.issubset(argv)
    assert set(placement["controller_commands"]) == {"rollout"}
    assert "--nodelist=rollout" in placement["controller_commands"]["rollout"]
    assert [(s.host, s.gpus) for s in planned.heterogeneous_rollout.instances] == [
        ("rollout", [0, 1]), ("rollout", [2, 3])]


@pytest.mark.parametrize(("interval", "expected"), [(0, []), (2, [0, 2])])
def test_short_waterlevel_run_honors_evaluation_interval(tmp_path, monkeypatch, interval, expected):
    monkeypatch.chdir(tmp_path)
    config = load_config(str(ROOT / "configs/r2e_qwen3_14b_16gpu_tp4_waterlevel.yaml"))
    config.total_steps, config.eval_interval = 3, interval
    trainer = example.HeldoutTrainer.__new__(example.HeldoutTrainer)
    path = tmp_path / "short.yaml"
    config.to_yaml(str(path))
    calls = []
    monkeypatch.setattr("RL_Framework.examples.r2e_gym_async_rl.main", lambda **kwargs: calls.append(kwargs))
    example.main(["--config", str(path), "--tasks", str(tmp_path / "tasks.jsonl")])
    trainer.config, trainer.is_main_process = calls[0]["config"], True
    trainer.train_engine = SimpleNamespace(optimizer_revision=0)
    published, evaluated = [], []
    monkeypatch.setattr(example.AsyncRLTrainer, "setup", lambda self, workflow: None)
    trainer._sync_weights_nccl = published.append
    trainer._needs_publication = lambda revision: False
    trainer._evaluate = lambda workflow, revision: evaluated.append(revision)
    trainer.setup(None)
    for step in range(config.total_steps):
        trainer.train_engine.optimizer_revision += 1
        trainer._run_periodic_evaluation(None, None, step)
    assert published == [0] and evaluated == expected


def test_evaluation_uses_each_entrypoints_publication_boundary():
    trainer = example.AsyncRLTrainer.__new__(example.AsyncRLTrainer)
    r2e = example.HeldoutTrainer.__new__(example.HeldoutTrainer)
    trainer.config = r2e.config = SimpleNamespace(
        eval_interval=2, global_resource_planner=SimpleNamespace(tp4_waterlevel_enabled=True))
    for entry, updates in ((trainer, [3]), (r2e, [2, 4])):
        assert [step + 1 for step in range(4) if entry._evaluation_due(step)] == updates

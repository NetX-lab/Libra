"""Launch the native R2E-Gym trainer on the selected Core and rollout GPUs."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time


LAUNCH_IDENTITY = ("run_id", "generation", "launch_owner")


def write_json(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def bind_placement(config, nodes, model, run_dir, *, gpus_per_host=4, tasks=None, history_jsonl=None):
    from RL_Framework.scripts.materialize_r2e_cluster import materialize_cluster, materialize_planned_cluster

    config.model_path = config.tokenizer_path = str(model)
    planner = config.global_resource_planner
    if planner.initial_allocation_strategy == "grp":
        from RL_Framework.scripts.plan_initial_grp_placement import load_startup_history

        history, source, profile_path, summary = load_startup_history(
            config, history_jsonl=str(history_jsonl or ""),
            profile_dataset_jsonl=planner.startup_profile_dataset_jsonl or str(tasks or ""),
            profile_output_jsonl=planner.startup_profile_history_jsonl or str(run_dir / "startup-profile.jsonl"),
            profile_summary_json=planner.startup_profile_summary_json or str(run_dir / "startup-summary.json"))
        config, placement = materialize_cluster(config, nodes, history=history, gpus_per_host=gpus_per_host)
        placement.update(history_source=source, history_jsonl=profile_path, profile_summary=summary)
    elif planner.initial_allocation_strategy == "configured":
        config, placement = materialize_planned_cluster(config, nodes, gpus_per_host, configured=True)
    else:
        raise ValueError(f"Unknown initial allocation strategy: {planner.initial_allocation_strategy}")
    planner = config.global_resource_planner
    config.master_addr = config.rollout_nccl_host = placement["train_hosts"][0]
    config.log_dir = str(run_dir / "logs")
    config.sync_path = str(run_dir / "weights")
    config.rollout_weight_sync_control_dir = str(run_dir / "control")
    config.phase_trace_dir = str(run_dir / "phases")
    config.history_output_dir = str(run_dir / "history")

    rollout = config.heterogeneous_rollout
    rollout.scheduling.cmlfq_tree_path = str(run_dir / "cmlfq/tree.json")
    rollout.scheduling.cmlfq_shared_load_dir = str(run_dir / "cmlfq/load")

    if planner.tp4_waterlevel_enabled and planner.tp4_loan_target:
        services = {item.instance_id: item for item in rollout.instances}
        target = services.get(planner.tp4_loan_target)
        if target is None or target.tp != config.train_tp_size:
            raise ValueError("The explicit loan target must supply one complete Hybrid replica")
        survivors = sorted(services.keys() - {target.instance_id})
        if (planner.tp4_survivor_service_ids or planner.tp4_survivor_capacity) and (
                sorted(planner.tp4_survivor_service_ids) != survivors
                or not 0 < planner.tp4_survivor_capacity <= config.max_concurrent_rollouts):
            raise ValueError("The explicit survivor IDs and trajectory capacity must match the bound layout")
        capacity = planner.trajectory_capacity_by_routes.get(",".join(survivors), planner.tp4_survivor_capacity)
        if planner.tp4_survivor_capacity and capacity != planner.tp4_survivor_capacity:
            raise ValueError("Conflicting trajectory capacities for the explicitly configured survivor services")
    planner.gradient_server_host = "0.0.0.0"
    planner.gradient_server_public_host = config.master_addr if len(placement["train_hosts"]) == 1 else ""
    planner.hybrid_worker_python = sys.executable
    planner.hybrid_worker_remote_control_enabled = True
    planner.hybrid_worker_task_dir = str(run_dir / "hybrid")
    planner.hybrid_worker_remote_control_dir = planner.hybrid_worker_task_dir
    planner.runtime_rollout_log_dir = str(run_dir / "rollouts")
    planner.runtime_rollout_manifest_path = str(run_dir / "rollout-layout.json")
    planner.runtime_rollout_pid_registry_path = str(run_dir / "rollout-pids.jsonl")
    planner.runtime_length_profile_jsonl = str(run_dir / "length-profile.jsonl")
    planner.simulator_cache_dir = str(run_dir / "simulator-cache")

    return config, placement


def slurm_step(host, *args, gpus_per_host, cpus=4):
    return ["srun", "--overlap", "--nodes=1", "--ntasks=1", f"--nodelist={host}",
            f"--gres=gpu:{gpus_per_host}", f"--cpus-per-task={cpus}", "--cpu-bind=none", *map(str, args)]


def train_command(placement, host, config_path, tasks, master_port):
    hosts = placement["train_hosts"]
    devices = placement["train_gpu_ids"][host]
    ranks = (["--standalone"] if len(hosts) == 1 else
             [f"--nnodes={len(hosts)}", f"--node-rank={hosts.index(host)}",
              f"--master-addr={hosts[0]}", f"--master-port={master_port}"])
    return slurm_step(host, "env", "CUDA_VISIBLE_DEVICES=" + ",".join(map(str, devices)),
                      sys.executable, "-B", "-m", "torch.distributed.run", *ranks,
                      f"--nproc-per-node={len(devices)}", "--module", "RL_Framework.examples.r2e_gym_1938329",
                      "--config", config_path, "--tasks", tasks, gpus_per_host=placement["gpus_per_host"], cpus=24)


def launch_host():
    return os.environ.get("SLURMD_NODENAME") or socket.gethostname()


def same_host(left, right):
    return left.split(".", 1)[0] == right.split(".", 1)[0]


class NodeWorkers:
    """Run and acknowledge only the Hybrid processes this rollout node owns."""

    def __init__(self, task_dir, host, gpus, *, standby_config=None):
        self.task_dir, self.host, self.gpus = task_dir, host, gpus
        self.workers = {}
        self.standby_config = standby_config
        self.standby = None
        self.parked_workers = {}
        task_dir.mkdir(parents=True, exist_ok=True)

    def launch(self, worker, request):
        gpus = request["gpus"]
        if not gpus or len(set(gpus)) != len(gpus) or not set(gpus) <= self.gpus:
            raise ValueError("Hybrid request must use distinct GPUs from this rollout node")
        if worker in self.workers:
            raise RuntimeError("This node already owns a process for the Hybrid worker")
        devices = ",".join(map(str, gpus))
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": devices, "PLANNED_CUDA_VISIBLE_DEVICES": devices}
        log_path = self.task_dir / f"{worker}.controller.log"
        placement = tuple(gpus)
        reusable = None
        for previous_gpus, parked in list(self.parked_workers.items()):
            if not set(previous_gpus).intersection(placement):
                continue
            proc, previous, _ = parked
            if (previous_gpus == placement and proc.poll() is None and request["run_id"] == previous["run_id"]
                    and request["target_core_id"] == previous["target_core_id"]):
                reusable = parked
            else:
                self._shutdown_resident(proc, previous)
                del self.parked_workers[previous_gpus]
        if reusable is not None:
            from RL_Framework.infra.elastic.parked_runtime import loan_directory
            proc, previous, _ = reusable
            directory = loan_directory(self.task_dir, previous["launch_owner"])
            write_json(directory / "wake.json", request)
            del self.parked_workers[placement]
            preparation = "parked"
        elif self.standby and self.standby.activate(request, log_path):
            proc = self.standby.proc
            self.standby = None
            preparation = "cpu_standby"
        else:
            if self.standby:
                self.standby.stop()
                self.standby = None
            with log_path.open("a", encoding="utf-8") as log:
                proc = subprocess.Popen(["bash", "-c", request["command"]], env=env,
                                        stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            preparation = "cold"
        self.workers[worker] = (proc, request, log_path)
        print(f"HYBRID_LAUNCH worker={worker} host={self.host} gpus={gpus} preparation={preparation} "
              f"generation={request.get('generation')} pid={proc.pid} time={time.time():.6f}", flush=True)
        return "started", {"pid": proc.pid, "preparation": preparation, **{key: request[key] for key in LAUNCH_IDENTITY if key in request}}

    def stop(self, worker, request):
        from RL_Framework.infra.elastic.rollout_process import stop_owned_session

        pending = self.task_dir / f".launch_{worker}.json"
        started = self.task_dir / f".launch_{worker}.started"
        proc, launch, _ = self.workers.get(worker, (None, None, None))
        queued = read_json(pending) if pending.exists() else None
        owned = launch or queued
        if owned is not None and any(request.get(key) != owned[key]
                                     for key in ("host", *LAUNCH_IDENTITY) if key in owned):
            raise RuntimeError("Stop request does not identify the owned Hybrid launch")
        parked = False
        if proc is not None:
            if int(request.get("pid", -1)) > 0 and int(request["pid"]) != proc.pid:
                raise RuntimeError("Stop request PID differs from the owned Hybrid process")
            if request.get("park"):
                from RL_Framework.infra.elastic.parked_runtime import loan_directory
                if "--parkable" not in launch.get("worker_argv", ()):
                    raise RuntimeError("the owned Hybrid worker does not support parking")
                directory = loan_directory(self.task_dir, launch["launch_owner"])
                directory.mkdir(exist_ok=True)
                (directory / "park").touch()
                deadline = time.monotonic() + 60
                ranks = [directory / f"parked-{rank}.json" for rank in range(len(launch["gpus"]))]
                while not all(path.is_file() for path in ranks):
                    if proc.poll() is not None or time.monotonic() >= deadline:
                        raise RuntimeError("Hybrid ranks failed to park before rollout return")
                    time.sleep(.05)
                self.parked_workers[tuple(launch["gpus"])] = self.workers[worker]
                parked = True
            elif "--parkable" in launch.get("worker_argv", ()):
                self._shutdown_resident(proc, launch)
            else:
                stop_owned_session(proc)
            self.workers.pop(worker)
        elif started.exists():
            raise RuntimeError("Hybrid launch is recorded but its process is no longer owned")
        if queued is not None and (launch is None or queued == launch):
            pending.unlink()
        started.unlink(missing_ok=True)
        return "done", {"pid": proc.pid if proc is not None else -1,
                        "exited": not parked, **({"parked": True} if parked else {}), "finished_at": time.time(),
                        **{key: owned[key] for key in LAUNCH_IDENTITY if owned and key in owned}}

    def poll(self):
        if self.standby_config and not self.workers and not self.parked_workers:
            from RL_Framework.infra.elastic.cpu_standby import CpuStandby
            if self.standby is None:
                self.standby = CpuStandby(self.task_dir, self.host, self.gpus, *self.standby_config)
            self.standby.update()
        # Process stops first so a cancelled launch can be withdrawn without starting it.
        for action, handle in (("stop", self.stop), ("launch", self.launch)):
            for pending in self.task_dir.glob(f".{action}_*.json"):
                try:
                    request = read_json(pending)
                    worker = request["worker_id"]
                    if not same_host(request["host"], self.host) or pending.name != f".{action}_{worker}.json":
                        continue
                    running = pending.with_suffix(".running")
                    pending.replace(running)
                except FileNotFoundError:
                    continue
                reply = {"worker_id": worker, "host": self.host}
                if action == "stop":
                    reply["request_id"] = request["request_id"]
                try:
                    result, fields = handle(worker, request)
                    reply.update(fields)
                except (OSError, RuntimeError, ValueError) as exc:
                    result = "error"
                    reply["error"] = str(exc)
                write_json(pending.with_suffix(f".{result}"), reply)
                running.unlink()
        for worker, (proc, request, log_path) in self.workers.items():
            code = proc.poll()
            error = self.task_dir / f".launch_{worker}.error"
            if code is not None and not error.exists():
                write_json(error, {"worker_id": worker, "host": self.host,
                                   "error": f"Hybrid process exited with status {code}; see {log_path}",
                                   **{key: request[key] for key in LAUNCH_IDENTITY if key in request}})

    def _shutdown_resident(self, proc, launch):
        from RL_Framework.infra.elastic.parked_runtime import loan_directory
        from RL_Framework.infra.elastic.rollout_process import stop_owned_session

        directory = loan_directory(self.task_dir, launch["launch_owner"])
        directory.mkdir(exist_ok=True)
        (directory / "shutdown").touch()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        stop_owned_session(proc)

    def close(self):
        from RL_Framework.infra.elastic.rollout_process import stop_owned_session

        if self.standby:
            self.standby.stop()
        for proc, launch, _ in self.parked_workers.values():
            self._shutdown_resident(proc, launch)
        self.parked_workers.clear()
        for proc, launch, _ in self.workers.values():
            if "--parkable" in launch.get("worker_argv", ()):
                self._shutdown_resident(proc, launch)
            else:
                stop_owned_session(proc)
        self.workers.clear()


def run_node(config_path, run_dir, host):
    from RL_Framework.config import load_config
    from RL_Framework.infra.elastic.runtime_executor import RuntimeElasticExecutor

    if not same_host(launch_host(), host):
        raise RuntimeError(f"Controller requested for {host} started on {launch_host()}")
    config = load_config(str(config_path))
    executor = RuntimeElasticExecutor(config=config, planner=None)
    services = [meta for meta in executor._desired_rollout_processes(None) if same_host(meta.host, host)]
    worker_dir = Path(config.global_resource_planner.hybrid_worker_remote_control_dir)
    planner = config.global_resource_planner
    gpus = {gpu for meta in services for gpu in meta.gpus}
    standby = None
    if planner.tp4_waterlevel_enabled and any(meta.instance_id == planner.tp4_loan_target for meta in services):
        standby = (config_path, planner.hybrid_worker_python or sys.executable)
    controller = NodeWorkers(worker_dir, host, gpus, standby_config=standby)
    try:
        started = []
        for meta in services:
            # The trainer adopts the PID from this node. Make it the supervisor PID.
            meta.command = "exec " + meta.command
            service = executor._start_one_rollout_process(meta)
            started.append(vars(service))
            executor._wait_rollout_process_start_ready(service)
        write_json(run_dir / f"node-{host}.ready.json", started)
        while not (run_dir / "controllers.stop").exists():
            controller.poll()
            time.sleep(0.2)
    finally:
        try:
            controller.close()
        finally:
            executor.close()


def supervise(args):
    run_dir = args.run_dir.resolve()
    source = args.source.resolve(strict=True)
    model = args.model.resolve(strict=True)
    tasks = args.tasks.resolve(strict=True)
    preset = (args.config or source / "configs/r2e_qwen3_14b_16gpu.yaml").resolve(strict=True)
    run_dir.mkdir(mode=0o700, parents=True)
    history_path = args.history_jsonl.resolve(strict=True) if args.history_jsonl else None
    os.chdir(run_dir)
    imports = run_dir / "imports"
    imports.mkdir()
    (imports / "RL_Framework").symlink_to(source, target_is_directory=True)
    source_paths = [str(imports), str(source)]
    sys.path[:0] = source_paths
    if os.environ.get("PYTHONPATH"):
        source_paths.append(os.environ["PYTHONPATH"])
    os.environ["PYTHONPATH"] = os.pathsep.join(source_paths)
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", WANDB_MODE="disabled",
                      HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      VLLM_WORKER_MULTIPROC_METHOD="spawn", VLLM_USE_V1="1", NCCL_CUMEM_ENABLE="0",
                      VLLM_SERVER_MODULE="RL_Framework.scripts.vllm_hot_reload_api_server",
                      TOKENIZERS_PARALLELISM="false", MCORE_MOE_GROUPED_GEMM="0", OMP_NUM_THREADS="1",
                      SLURM_EXPORT_ENV="ALL", LIBRA_HYBRID_RUN_ID=str(run_dir))
    allocated_gpus = os.environ.get("SLURM_GPUS_ON_NODE") or os.environ.get("SLURM_GPUS_PER_NODE")
    if not allocated_gpus:
        raise ValueError("Slurm must report the GPU count per allocated host")
    gpus_per_host = int(allocated_gpus.rsplit(":", 1)[-1])
    for name in ("SLURM_GPUS", "SLURM_GPUS_PER_TASK", "SLURM_GPUS_PER_NODE"):
        os.environ.pop(name, None)
    os.environ.setdefault("VLLM_RPC_BASE_PATH", os.environ.get("TMPDIR", "/tmp"))

    from RL_Framework.config import load_config
    from RL_Framework.infra.elastic.rollout_process import allocation_nodes, stop_owned_session

    nodes = allocation_nodes(os.environ)
    config, placement = bind_placement(load_config(str(preset)), nodes, model, run_dir,
        gpus_per_host=gpus_per_host, tasks=tasks, history_jsonl=history_path)
    config_path = run_dir / "planned.yaml"
    config.to_yaml(str(config_path))
    controller_hosts = placement["rollout_controller_hosts"]
    controller_commands = {host: slurm_step(host, sys.executable, "-B", Path(__file__).resolve(),
        "--node", host, "--config", config_path, "--run-dir", run_dir, gpus_per_host=gpus_per_host)
        for host in controller_hosts}
    core_commands = {host: train_command(placement, host, config_path, tasks, config.master_port)
                     for host in placement["train_hosts"]}
    write_json(run_dir / "placement.json", dict(placement, controller_commands=controller_commands,
                                                core_commands=core_commands))
    if args.plan_only:
        return 0
    controllers = []
    training = []
    try:
        for host, argv in controller_commands.items():
            with (run_dir / f"node-{host}.log").open("x", encoding="utf-8") as log:
                controllers.append(subprocess.Popen(argv, cwd=run_dir, stdout=log,
                                                    stderr=subprocess.STDOUT, start_new_session=True))
        ready = [run_dir / f"node-{host}.ready.json" for host in controller_hosts]
        deadline = time.monotonic() + config.global_resource_planner.vllm_ready_timeout_s * 4
        while not all(path.exists() for path in ready):
            if any(proc.poll() is not None for proc in controllers) or time.monotonic() >= deadline:
                raise RuntimeError(f"Rollout nodes did not become ready; see node logs in {run_dir}")
            time.sleep(1)
        pid_registry = Path(config.global_resource_planner.runtime_rollout_pid_registry_path)
        pid_registry.write_text("".join(json.dumps(service) + "\n" for path in ready
                                        for service in read_json(path)), encoding="utf-8")
        for host, argv in core_commands.items():
            log_name = "train.log" if host == config.master_addr else f"train-{host}.log"
            with (run_dir / log_name).open("x", encoding="utf-8") as log:
                training.append(subprocess.Popen(argv, cwd=run_dir, stdout=log,
                                                 stderr=subprocess.STDOUT, start_new_session=True))
        while True:
            statuses = [proc.poll() for proc in training]
            failure = next((code for code in statuses if code), None)
            if failure is not None:
                return failure if failure > 0 else 128 - failure
            if all(code == 0 for code in statuses):
                return 0
            if any(proc.poll() is not None for proc in controllers):
                raise RuntimeError(f"A rollout controller exited during training; see node logs in {run_dir}")
            time.sleep(1)
    finally:
        try:
            for proc in training:
                if proc.poll() is None:
                    stop_owned_session(proc)
        finally:
            (run_dir / "controllers.stop").touch()
            errors = []
            for host, proc in zip(controller_hosts, controllers):
                try:
                    status = proc.wait(timeout=60)
                    if status:
                        errors.append(f"{host} exited with status {status}")
                except subprocess.TimeoutExpired:
                    try:
                        stop_owned_session(proc)
                    except RuntimeError as exc:
                        errors.append(f"{host} cleanup failed ({exc})")
                    else:
                        errors.append(f"{host} did not exit before the cleanup timeout")
            if errors:
                raise RuntimeError(f"Rollout controller cleanup failed ({', '.join(errors)}); see node logs in {run_dir}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Shared Libra checkout")
    parser.add_argument("--model", type=Path, help="Local Qwen3-14B weights and tokenizer")
    parser.add_argument("--tasks", type=Path, help="Compact R2E-Gym task index JSONL")
    parser.add_argument("--run-dir", type=Path, required=True, help="New writable shared run directory")
    parser.add_argument("--config", type=Path, help="Override the shipped 16-GPU preset")
    parser.add_argument("--history-jsonl", type=Path, help="Measured request lengths for initial GRP")
    parser.add_argument("--plan-only", action="store_true", help="Write planned.yaml and launch commands, then exit")
    parser.add_argument("--node", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.node is None and not (args.source and args.model and args.tasks):
        parser.error("--source, --model and --tasks are required")

    def terminate(signum, _frame):
        raise KeyboardInterrupt(signum)

    signal.signal(signal.SIGTERM, terminate)
    try:
        if args.node:
            return run_node(args.config, args.run_dir, args.node)
        return supervise(args)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())

"""CPU preparation and physical handoff for the native four-GPU Hybrid launcher."""
from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import uuid


def _write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    tmp.replace(path)


def _node(host):
    return host.split(".", 1)[0].casefold()


class CpuStandby:
    """Own one torchrun session until its four prepared ranks take a loan."""

    def __init__(self, directory, host, gpus, config_path, python):
        self.gpus = sorted(gpus)
        self.host = host
        self.directory = directory / f"standby-{_node(host)}-{uuid.uuid4().hex}"
        self.directory.mkdir()
        self.ready = False
        self.log = self.directory / "standby.log"
        devices = ",".join(map(str, self.gpus))
        argv = [python, "-m", "torch.distributed.run", "--standalone",
                f"--nproc-per-node={len(gpus)}", "--module", "RL_Framework.infra.elastic.cpu_standby",
                str(self.directory), str(config_path), host]
        with self.log.open("w", encoding="utf-8") as log:
            self.proc = subprocess.Popen(argv, env={**os.environ, "CUDA_VISIBLE_DEVICES": devices,
                "PLANNED_CUDA_VISIBLE_DEVICES": devices}, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True)

    def update(self):
        if self.proc.poll() is not None:
            self.ready = False
            return
        if self.ready:
            return
        for rank, gpu in enumerate(self.gpus):
            try:
                receipt = json.loads((self.directory / f"rank-{rank}.ready").read_text(encoding="utf-8"))
            except FileNotFoundError:
                return
            if (_node(receipt["host"]), receipt["rank"], receipt["gpu"]) != (_node(self.host), rank, gpu):
                return
        self.ready = True
        print(f"HYBRID_CPU_STANDBY_READY host={self.host} gpus={self.gpus} ranks={self.directory}", flush=True)

    def activate(self, request, log_path):
        self.update()
        if not self.ready or request["gpus"] != self.gpus or not request.get("worker_argv"):
            return False
        _write(self.directory / "activate.json", {
            "worker_argv": request["worker_argv"],
            "identity": {key: request[key] for key in ("run_id", "generation", "launch_owner")},
            "log_path": str(log_path),
        })
        return True

    def stop(self):
        from .rollout_process import stop_owned_session

        stop_owned_session(self.proc)


def run_rank(directory, config_path, host):
    import torch
    from RL_Framework.scripts import elastic_hybrid_worker as worker
    # Preload the training factory and validate the replica topology on the CPU.
    # The effective loan config and snapshot are supplied by the owning Core.
    from RL_Framework.engine import train_factory  # noqa: F401

    config = worker._replica_config(config_path, int(os.environ["WORLD_SIZE"]))
    rank = int(os.environ["RANK"])
    gpus = [int(gpu) for gpu in os.environ["CUDA_VISIBLE_DEVICES"].split(",")]
    node = os.environ.get("SLURMD_NODENAME") or socket.gethostname()
    if (_node(node) != _node(host) or len(gpus) != config.train_gpus
            or int(os.environ["LOCAL_RANK"]) != rank or torch.cuda.is_initialized()
            or torch.distributed.is_initialized()):
        raise RuntimeError("CPU standby did not match its unbound local replica placement")
    _write(directory / f"rank-{rank}.ready",
           {"host": node, "rank": rank, "gpu": gpus[rank], "pid": os.getpid(), "ready_at": time.time()})
    activation = directory / "activate.json"
    while not activation.exists():
        time.sleep(.05)
    request = json.loads(activation.read_text(encoding="utf-8"))
    args = worker.parse_args(request["worker_argv"])

    os.environ.update({"LIBRA_HYBRID_" + key.upper(): str(value) for key, value in request["identity"].items()})
    with open(request["log_path"], "a", encoding="utf-8") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
    print(f"HYBRID_CPU_STANDBY_ACTIVATED worker={args.worker_id} rank={rank} pid={os.getpid()} "
          f"generation={request['identity']['generation']} time={time.time():.6f}", flush=True)
    worker.main(args)


if __name__ == "__main__":
    run_rank(Path(sys.argv[1]), sys.argv[2], sys.argv[3])

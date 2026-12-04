"""Exercise controller ownership and the worker loop in a real CPU subprocess."""

import json
import os
from pathlib import Path
import shlex
import sys
import time
from types import SimpleNamespace

from RL_Framework.infra.elastic.parked_runtime import loan_directory
from RL_Framework.scripts.run_r2e_qwen3_14b_16gpu import NodeWorkers


def run_cpu_worker():
    from functools import lru_cache

    import torch
    from RL_Framework.scripts import elastic_hybrid_worker as worker

    args = worker.parse_args()
    weight = torch.ones(8)
    gradient = torch.zeros(8)
    # Route CPU allocations through the production storage resizing logic.
    def view(tensor):
        return SimpleNamespace(is_cuda=True, untyped_storage=tensor.untyped_storage)

    param, alias = view(weight), view(weight[2:])
    param.main_grad, alias.main_grad = view(gradient), view(gradient[2:])
    scratch = SimpleNamespace(buffer={"temporary": torch.empty(3)})
    @lru_cache(maxsize=32)
    def rotary(length):
        return torch.ones(length)

    model = SimpleNamespace(rotary_pos_emb=SimpleNamespace(forward=rotary))
    engine = SimpleNamespace(
        model=[SimpleNamespace(config=SimpleNamespace(), parameters=lambda: (param, alias),
                               module=SimpleNamespace(module=model)),
               SimpleNamespace(config=SimpleNamespace(), parameters=lambda: ()),
               SimpleNamespace(config=SimpleNamespace(), parameters=lambda: (),
                               rotary_pos_emb=SimpleNamespace(forward=lambda n: n))],
        _parallel_state=lambda: SimpleNamespace(get_global_memory_buffer=lambda: scratch),
        close_elastic_communication_domain=lambda: (Path(args.task_dir) / "closed").touch(),
        prepare_elastic_gradient_communication=lambda: None)

    def install(path, **_):
        assert weight.untyped_storage().nbytes() == gradient.untyped_storage().nbytes() == 32
        engine.optimizer_revision = json.loads(Path(path).read_text())["revision"]
        weight.fill_(engine.optimizer_revision)
        assert rotary.cache_info().currsize == 0
        for length in (3, 7, 11):
            rotary(length)
        engine._elastic_state_receipt = dict(
            nccl_session="physical", optimizer_revision=int(weight[0]), acknowledged=True)
        return engine._elastic_state_receipt

    engine.load_elastic_state_snapshot = install
    def initialize(launch):
        install(launch.snapshot_path)
        return engine

    from RL_Framework.infra.elastic.parked_runtime import ParkedStorage
    park = ParkedStorage.park

    def check_parked(storage, engine):
        park(storage, engine)
        assert weight.untyped_storage().nbytes() == gradient.untyped_storage().nbytes() == 0
        assert not scratch.buffer and rotary.cache_info().currsize == 0

    ParkedStorage.park = check_parked
    worker._initialize_megatron_worker = initialize
    worker._endpoint_for_lane = lambda *_: {}
    worker._gradient_client = lambda *_: None
    torch.cuda.synchronize = torch.cuda.empty_cache = lambda: None
    worker.main(args)


def test_node_parks_worker_then_installs_new_revision_in_same_process(tmp_path, monkeypatch):
    source = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(source.parent), os.environ.get("PYTHONPATH", ""))))
    monkeypatch.setenv("RANK", "0")
    host, worker = "target", "hybrid"
    controller = NodeWorkers(tmp_path, host, {0})
    try:
        for generation, revision in [(1, 3), (2, 8)]:
            owner = f"loan-{generation}"
            snapshot = tmp_path / f"weights-{revision}.json"
            snapshot.write_text(json.dumps(dict(revision=revision)))
            argv = ["--worker-id", worker, "--target-core-id", "dp0", "--snapshot-path", str(snapshot),
                    "--gradient-host", host, "--gradient-port", "1", "--task-dir", str(tmp_path),
                    "--worker-mode", "megatron_core", "--gradient-transport", "nccl",
                    "--gradient-only", "--parkable", "--poll-interval", ".025"]
            identity = dict(run_id="test", generation=generation, launch_owner=owner)
            for key, value in identity.items():
                monkeypatch.setenv("LIBRA_HYBRID_" + key.upper(), str(value))
            request = dict(**identity, worker_id=worker, gpus=[0], host=host, target_core_id="dp0",
                           worker_argv=argv, command=shlex.join(["exec", sys.executable, __file__, *argv]))
            _, started = controller.launch(worker, request)
            ready = tmp_path / f"{worker}.rank_0.ready"
            deadline = time.monotonic() + 30
            while not ready.exists() or f"launch_owner={owner}\n" not in ready.read_text():
                proc, _, log = controller.workers[worker]
                assert proc.poll() is None and time.monotonic() < deadline, log.read_text()
                time.sleep(.025)
            assert f"optimizer_revision={revision}\n" in ready.read_text()
            pid = int(dict(line.split("=", 1) for line in ready.read_text().splitlines())["pid"])
            assert pid == started["pid"]
            if generation == 1:
                first_pid = pid
            else:
                assert started["preparation"] == "parked" and pid == first_pid
            _, ack = controller.stop(worker, dict(**identity, host=host, pid=pid, park=True))
            assert ack["parked"] and not ack["exited"]
            parked = json.loads((loan_directory(tmp_path, owner) / "parked-0.json").read_text())
            assert parked == {**identity, "rank": 0, "pid": pid}
            assert controller.parked_workers[(0,)][0].poll() is None
            controller.poll()
            assert controller.standby is None
    finally:
        controller.close()
    assert (tmp_path / "closed").is_file()
    assert proc.poll() == 0


def test_parked_process_matches_devices_and_core_independently(tmp_path, monkeypatch):
    controller = NodeWorkers(tmp_path, "node", {0, 1})
    for gpu in (0, 1):
        old = dict(gpus=[gpu], target_core_id=f"dp{gpu}", run_id="a", launch_owner=f"old-{gpu}")
        proc = SimpleNamespace(pid=gpu + 100, poll=lambda: None)
        controller.parked_workers[(gpu,)] = proc, old, None
        loan_directory(tmp_path, old["launch_owner"]).mkdir()
    stopped = []
    monkeypatch.setattr(controller, "_shutdown_resident", lambda proc, _: stopped.append(proc.pid))
    _, match = controller.launch("worker1", dict(gpus=[1], run_id="a", target_core_id="dp1",
                                                launch_owner="new-1"))
    assert match["preparation"] == "parked" and match["pid"] == 101
    assert list(controller.parked_workers) == [(0,)] and not stopped
    import subprocess
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: SimpleNamespace(pid=200))
    _, changed = controller.launch("worker0", dict(gpus=[0], run_id="a", target_core_id="dp1",
                                                  launch_owner="new-0", command="unused"))
    assert stopped == [100] and changed["preparation"] == "cold"
    assert not controller.parked_workers


if __name__ == "__main__":
    run_cpu_worker()

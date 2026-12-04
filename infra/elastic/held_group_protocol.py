"""Numbered group requests and grants for one already-dispatched Hybrid task."""

import json
import os
import time
from pathlib import Path

import torch


class HeldGroupChannel:
    def __init__(self, task_path: Path, task_data: dict):
        self.task_path = Path(task_path)
        self.identity = {key: task_data[key] for key in (
            "run_id", "generation", "launch_owner", "step", "state_version", "membership_epoch"
        )}

    def _path(self, sequence, kind):
        return self.task_path.with_name(f"{self.task_path.name}.claim.{sequence}.{kind}")

    def request(self, sequence):
        path = self._path(sequence, "request")
        tmp = path.with_suffix(f".request.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(self.identity), encoding="utf-8")
        tmp.replace(path)

    def requested(self, sequence):
        """Only a matching, still unanswered request can take a new group."""
        try:
            identity = json.loads(self._path(sequence, "request").read_text(encoding="utf-8"))
        except FileNotFoundError:
            return False
        return identity == self.identity and not self._path(sequence, "reply").exists()

    def reply(self, sequence, trajectories):
        """The Core dispatcher writes one immutable grant or close for each sequence."""
        path = self._path(sequence, "reply")
        if path.exists():
            return
        tmp = path.with_suffix(f".reply.tmp.{os.getpid()}")
        torch.save((self.identity, trajectories), tmp)
        tmp.replace(path)

    def wait_for_reply(self, sequence, poll_interval):
        path = self._path(sequence, "reply")
        while True:
            try:
                identity, trajectories = torch.load(path, map_location="cpu", weights_only=False)
            except FileNotFoundError:
                if not self.task_path.exists():
                    raise RuntimeError(f"Held group task retired before reply: {self.task_path}")
                time.sleep(poll_interval)
                continue
            if identity != self.identity:
                raise ValueError("Held group grant does not match the running task")
            return trajectories

    def cleanup(self):
        for path in self.task_path.parent.glob(f"{self.task_path.name}.claim.*"):
            path.unlink(missing_ok=True)

"""Check completed waterlevel training from the native Slurm launcher's run directory."""
import argparse
import json
from collections import defaultdict
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_phases(path):
    phases = defaultdict(list)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            phases[row["step"], row["phase"]].append(row["details"])
    return phases


def check(run):
    placement = read_json(run / "placement.json")
    if placement["train_gpus"] != 4 or placement["rollout_gpus"] != 12:
        raise ValueError("Expected four Core GPUs and twelve initial rollout GPUs")
    ranks = [read_phases(run / "phases" / f"phase_trace_rank{rank}.jsonl") for rank in range(4)]
    dual_steps = 0
    repeat_steps = 0
    for step in range(100):
        claims, = ranks[0][step, "held_group_claims"]
        hybrid = {name: groups for name, groups in claims["hybrid_group_ids"].items() if groups}
        groups = claims["core_group_ids"] + [group for claimed in hybrid.values() for group in claimed]
        if len(groups) != 24 or len(set(groups)) != len(groups):
            raise ValueError(f"Update {step + 1} does not account for 24 unique groups")
        if len(hybrid) == 2:
            dual_steps += 1
            if any(len(claimed) > 1 for claimed in hybrid.values()):
                repeat_steps += 1
        expected = {worker: 4 * len(claimed) for worker, claimed in hybrid.items()}
        for rank, trace in enumerate(ranks):
            revision, = trace[step, "adam_committed"]
            if revision["optimizer_revision"] != step + 1:
                raise ValueError(f"Core rank {rank} committed an unexpected revision at update {step + 1}")
            merged = trace[step, "hybrid_gradients_merged"]
            counts = {m["replica_id"]: m["sample_count"] for m in merged}
            if len(merged) != len(counts) or counts != expected or any(
                m["global_sample_count"] != 96 or m["state_version"] != step for m in merged
            ):
                raise ValueError(f"Hybrid gradient receipt mismatch at update {step + 1}, rank {rank}")
    if not repeat_steps:
        raise ValueError("No update showed both Hybrids contributing and at least one claiming another group")

    control = run / "control"
    published = read_json(control / "rollout_weight_version.json")
    request = read_json(control / "reload_request.json")
    services = placement["rollout_instances"]
    manifest = run / "rollout-layout.json"
    if manifest.exists():
        layout = read_json(manifest)
        if layout["phase"] == "applied":
            services = layout["instances"]
    if published["version"] != 100 or set(published["instances"]) != {s["instance_id"] for s in services}:
        raise ValueError("The final rollout version or service inventory differs from the applied layout")
    for service in services:
        name = service["instance_id"]
        ack = read_json(control / f"ack_{name}_100.json")
        workers = ack["server_response"]["workers"]
        if (ack["version"] != 100 or ack["optimizer_revision"] != 100 or not request["snapshot_id"]
                or ack["snapshot_id"] != request["snapshot_id"]
                or {w["rank"] for w in workers if w["receive_complete"]} != set(range(service["tp"]))):
            raise ValueError(f"Incomplete installation of revision 100 on {name}")

    rewards = {}
    baseline = None
    for revision in range(0, 101, 20):
        report = read_json(run / "logs" / "eval" / f"heldout-step-{revision:03d}.json")
        cohort = [row["task_id"] for row in report["rows"]]
        if baseline is None:
            baseline = cohort
        if report["version"] != revision or len(cohort) != 20 or len(set(cohort)) != 20 or cohort != baseline:
            raise ValueError(f"Held-out cohort or version mismatch at revision {revision}")
        rewards[revision] = report["reward_mean"]
    return {"updates": 100, "dual_hybrid_updates": dual_steps, "dual_hybrid_updates_with_repeat_claim": repeat_steps,
            "final_services": sorted(published["instances"]), "heldout_reward_means": rewards}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    print(json.dumps(check(parser.parse_args().run_dir), indent=2))

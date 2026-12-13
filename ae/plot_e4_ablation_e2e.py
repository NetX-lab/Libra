#!/usr/bin/env python3
"""Generate E4 summary & plots (Fig. 7 convergence and Fig. 9 / GRP ablation)."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


def _load_live_heldout_evals(run_dir: Path | None) -> tuple[list[int], list[float]]:
    """Load real held-out evaluation checkpoints from <run_dir>/logs/eval/heldout-step-*.json."""
    if not run_dir:
        return [], []
    eval_dir = run_dir / "logs" / "eval"
    if not eval_dir.is_dir():
        return [], []

    points: list[tuple[int, float]] = []
    for path in eval_dir.glob("heldout-step-*.json"):
        m = re.search(r"heldout-step-(\d+)\.json$", path.name)
        if not m:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        step = int(data.get("version", m.group(1)))
        mean_val = None
        for key in ("reward_mean", "mean_reward", "heldout_reward_mean", "mean"):
            if key in data and data[key] is not None:
                mean_val = float(data[key])
                break
        if mean_val is None and isinstance(data.get("rows"), list) and data["rows"]:
            vals = [float(r["reward"]) for r in data["rows"] if "reward" in r]
            if vals:
                mean_val = sum(vals) / len(vals)
        if mean_val is not None:
            points.append((step, mean_val))

    points.sort(key=lambda item: item[0])
    return [p[0] for p in points], [p[1] for p in points]


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot E4 ablation & 16-GPU convergence")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--grp-json", type=Path, default=None)
    parser.add_argument("--reference-csv", type=Path, default=None)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_lines = ["# E4: End-to-End & Ablation Summary (Fig. 7 & Fig. 9)", ""]

    grp_exec = {}
    if args.grp_json and args.grp_json.exists():
        grp_data = json.loads(args.grp_json.read_text(encoding="utf-8"))
        grp_exec = grp_data.get("phase2_execution_results", {})
        if grp_exec:
            summary_lines.extend([
                "## GRP Closed-Loop Comparison",
                "",
                "| Allocation Plan | Wall Time (s) | Throughput (tok/s) | Speedup |",
                "| :--- | ---: | ---: | ---: |",
            ])
            for name, m in grp_exec.items():
                w = m.get("wall_s") or m.get("exec_wall_s") or 0.0
                tp = m.get("throughput_tok_s") or 0.0
                spd = m.get("speedup_vs_4train_4rollout") or 1.0
                summary_lines.append(f"| `{name}` | {w:.2f} | {tp:.1f} | {spd:.3f}x |")
            summary_lines.append("")

    updates, rewards = _load_live_heldout_evals(args.run_dir)
    source_label = "Live Run (logs/eval/heldout-step-*.json)"

    if not rewards and args.reference_csv and args.reference_csv.exists():
        source_label = "Reference CSV (Pre-recorded 16xA800 Run)"
        with args.reference_csv.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                upd = row.get("update") or row.get("step")
                rew = row.get("heldout_reward_mean") or row.get("reward_mean") or row.get("reward")
                if upd is not None and rew not in (None, "", "nan"):
                    try:
                        updates.append(int(float(upd)))
                        rewards.append(float(rew))
                    except ValueError:
                        pass

    if rewards:
        summary_lines.append(
            f"- 16-GPU Qwen3-14B R2E-Gym Convergence [{source_label}]: "
            f"{len(rewards)} checkpoints (steps {updates[0]}..{updates[-1]}), "
            f"initial reward `{rewards[0]:.4f}` -> final reward `{rewards[-1]:.4f}`."
        )

    (args.output_dir / "e4_summary.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    if args.no_plot:
        return 0

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if rewards:
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        ax.plot(
            updates,
            rewards,
            marker="o",
            color="#dc2626",
            linewidth=2.0,
            label=f"Libra ({source_label})",
        )
        ax.set_xlabel("Training Update Step")
        ax.set_ylabel("Held-out Task Reward")
        ax.set_title("E4: 16-GPU Qwen3-14B End-to-End Reward Convergence")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8.5)
        fig.tight_layout()
        fig.savefig(args.output_dir / "fig7_e2e_convergence.png", dpi=180)
        fig.savefig(args.output_dir / "fig7_e2e_convergence.pdf")
        plt.close(fig)

    if grp_exec:
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        names = list(grp_exec.keys())
        throughputs = [float(grp_exec[k].get("throughput_tok_s") or 0.0) for k in names]
        colors = ["#94a3b8", "#64748b", "#dc2626"][: len(names)]
        ax.bar(range(len(names)), throughputs, color=colors, edgecolor="#1e293b")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=15, ha="right", fontsize=8.5)
        ax.set_ylabel("Throughput (tokens/s)")
        ax.set_title("E4: Closed-Loop Allocation & Scheduler Ablation")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        fig.tight_layout()
        fig.savefig(args.output_dir / "fig9_ablation_waterfall.png", dpi=180)
        fig.savefig(args.output_dir / "fig9_ablation_waterfall.pdf")
        plt.close(fig)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

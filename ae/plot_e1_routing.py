#!/usr/bin/env python3
"""Generate Table 2 (CSV/Markdown) and Fig. 8 comparison chart from E1 JSON results."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

PAPER_POLICY_LABELS = {
    "round_robin": "Load Balancing (RR)",
    "least_connections": "Load Balancing (LC)",
    "length_aware": "Length-Aware (Static)",
    "la_mlfq": "MLFQ",
    "cmlfq": "Causality-Guided (Tier)",
    "cmlfq_cost": "Bucket Scheduler (Ours)",
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot E1 routing results (Table 2 & Fig. 8)")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(args.input.read_text(encoding="utf-8"))
    rows = [r for r in data.get("scheduling_results", []) if r.get("policy") != "cmlfq"]
    if not rows:
        rows = data.get("scheduling_results", [])
    if not rows:
        raise ValueError(f"No scheduling_results found in {args.input}")

    # Write CSV
    csv_path = args.output_dir / "table2_routing.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "policy_code",
            "paper_method",
            "eval_mode",
            "makespan_s",
            "speedup_vs_rr",
            "throughput_tok_s",
            "long_tail_high_tp_rate",
            "migrations",
            "migration_overhead_s",
            "ctrl_avg_us",
            "ctrl_p99_us",
        ])
        for r in rows:
            makespan = r.get("wall_makespan_s") or r.get("analytic_makespan_s") or 0.0
            total_tok = r.get("total_generated_tokens") or 0
            tp_s = r.get("throughput_tok_per_s") or (total_tok / makespan if makespan > 0 and total_tok else 0.0)
            writer.writerow([
                r["policy"],
                PAPER_POLICY_LABELS.get(r["policy"], r["policy"]),
                r.get("evaluation_mode", "analytic"),
                f"{makespan:.3f}",
                f"{r.get('speedup_vs_round_robin', 1.0):.2f}",
                f"{tp_s:.1f}",
                f"{r.get('long_tail_high_tp_rate', 0.0) * 100:.1f}%",
                r.get("migrations", 0),
                f"{r.get('migration_overhead_s', 0.0):.3f}",
                f"{r.get('ctrl_avg_us', 0.0):.1f}",
                f"{r.get('ctrl_p99_us', 0.0):.1f}",
            ])

    # Write Markdown table
    md_lines = [
        "# E1: Rollout Scheduling Policy Comparison (Paper Table 2 / Fig. 8)",
        "",
        "| Paper Method | Code Policy | Makespan (s) | Speedup vs RR | Throughput (tok/s) | Long-Tail Max-TP Rate | Migrations |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        makespan = r.get("wall_makespan_s") or r.get("analytic_makespan_s") or 0.0
        total_tok = r.get("total_generated_tokens") or 0
        tp_s = r.get("throughput_tok_per_s") or (total_tok / makespan if makespan > 0 and total_tok else 0.0)
        label = PAPER_POLICY_LABELS.get(r["policy"], r["policy"])
        md_lines.append(
            f"| {label} | `{r['policy']}` | {makespan:.2f} | {r.get('speedup_vs_round_robin', 1.0):.2f}x | "
            f"{tp_s:.1f} | {r.get('long_tail_high_tp_rate', 0.0) * 100:.1f}% | {r.get('migrations', 0)} |"
        )
    (args.output_dir / "table2_routing.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    if args.no_plot:
        return 0

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_rows = rows
    labels = [PAPER_POLICY_LABELS.get(r["policy"], r["policy"]) for r in plot_rows]
    makespans = [float(r.get("wall_makespan_s") or r.get("analytic_makespan_s") or 0.0) for r in plot_rows]
    throughputs = [
        float(
            r.get("throughput_tok_per_s")
            or ((r.get("total_generated_tokens") or 0) / max(m, 1e-6))
        )
        for r, m in zip(plot_rows, makespans)
    ]
    speedups = [float(r.get("speedup_vs_round_robin", 1.0)) for r in plot_rows]
    color_map = {
        "round_robin": "#94a3b8",
        "least_connections": "#94a3b8",
        "length_aware": "#64748b",
        "la_mlfq": "#f59e0b",
        "cmlfq_cost": "#dc2626",
    }
    colors = [color_map.get(r["policy"], "#dc2626") for r in plot_rows]

    has_throughput = any(v > 0 for v in throughputs)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.3))
    if has_throughput:
        bars1 = ax1.bar(range(len(labels)), throughputs, color=colors, edgecolor="#1e293b", linewidth=0.7)
        ax1.set_xticks(range(len(labels)))
        ax1.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
        ax1.set_ylabel("System Rollout Throughput (tokens/s)")
        ax1.set_title("(a) Rollout Throughput (Higher is Better)")
        ax1.grid(axis="y", linestyle="--", alpha=0.35)
        ymax1 = max(throughputs)
        ax1.set_ylim(0, ymax1 * 1.18)
        for b, v in zip(bars1, throughputs):
            ax1.text(b.get_x() + b.get_width() / 2, v + ymax1 * 0.02, f"{v:.1f}", ha="center", va="bottom", fontsize=8.2)
    else:
        bars1 = ax1.bar(range(len(labels)), makespans, color=colors, edgecolor="#1e293b", linewidth=0.7)
        ax1.set_xticks(range(len(labels)))
        ax1.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
        ax1.set_ylabel("Batch Makespan (s)")
        ax1.set_title("(a) Makespan Comparison (Lower is Better)")
        ax1.grid(axis="y", linestyle="--", alpha=0.35)
        ymax1 = max(makespans) if makespans else 1.0
        ax1.set_ylim(0, ymax1 * 1.18)
        for b, v in zip(bars1, makespans):
            ax1.text(b.get_x() + b.get_width() / 2, v + ymax1 * 0.02, f"{v:.1f}s", ha="center", va="bottom", fontsize=8.2)

    bars2 = ax2.bar(range(len(labels)), speedups, color=colors, edgecolor="#1e293b", linewidth=0.7)
    ax2.set_xticks(range(len(labels)))
    ax2.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
    ax2.set_ylabel("Speedup vs. Load Balancing (RR)")
    ax2.set_title("(b) End-to-End Speedup & Makespan (Higher is Better)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ymax2 = max(speedups) if speedups else 1.0
    ax2.set_ylim(0, ymax2 * 1.22)
    for b, spd, ms in zip(bars2, speedups, makespans):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            spd + ymax2 * 0.02,
            f"{spd:.2f}x\n({ms:.1f}s)",
            ha="center",
            va="bottom",
            fontsize=8.0,
        )

    fig.tight_layout()
    fig.savefig(args.output_dir / "fig8_routing_comparison.png", dpi=180)
    fig.savefig(args.output_dir / "fig8_routing_comparison.pdf")
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

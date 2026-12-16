#!/usr/bin/env python3
"""Generate E4 summary & plots (Fig. 7 convergence and Fig. 9 progressive ablation)."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

DEFAULT_REFERENCE_CSV = Path(__file__).resolve().parents[1] / "examples" / "r2e_qwen3_14b_waterlevel" / "reference-updates.csv"

STAGE_LABELS = {
    "static_uniform_4t_4r_tp1": "Static-Uniform\n(4T+4R, TP=1)",
    "fixed_4train_4rollout_tp1": "Static-Uniform\n(4T+4R, TP=1)",
    "fixed_2train_6rollout_tp2": "Static-Balanced\n(2T+6R, TP=2)",
    "planner_homo_2t_6r_tp2": "+Planner (Homo)\n(2T+6R, TP=2)",
    "planner_homo_1t_7r_tp1": "+Planner (Homo)\n(1T+7R, TP=1)",
    "planner_hetero_1t_7r_kv_lc": "+Planner (Hetero)\n(1T+7R, TP=[1,2,4])",
    "planner_hetero_1t_7r_lc": "+Planner (Hetero)\n(1T+7R, TP=[1,2,4])",
    "libra_full_1t_7r_cmlfq_cost": "Monza\n(1T+7R, TP=[1,2,4])",
    "grp_optimal_1train_7rollout_hetero": "Monza\n(1T+7R, TP=[1,2,4])",
}

STAGE_SHORT_LABELS = {
    "static_uniform_4t_4r_tp1": "Static-Uniform (4T+4R, TP=1)",
    "fixed_4train_4rollout_tp1": "Static-Uniform (4T+4R, TP=1)",
    "fixed_2train_6rollout_tp2": "Static (2T+6R, TP=2)",
    "planner_homo_2t_6r_tp2": "+Planner Homo (2T+6R, TP=2)",
    "planner_homo_1t_7r_tp1": "+Planner Homo (1T+7R, TP=1)",
    "planner_hetero_1t_7r_kv_lc": "+Planner Hetero (1T+7R, TP=[1,2,4])",
    "planner_hetero_1t_7r_lc": "+Planner Hetero (1T+7R, TP=[1,2,4])",
    "libra_full_1t_7r_cmlfq_cost": "Monza (1T+7R, TP=[1,2,4])",
    "grp_optimal_1train_7rollout_hetero": "Monza (1T+7R, TP=[1,2,4])",
}

INTERMEDIATE_STAGE_KEYS = {
    "planner_homo_2t_6r_tp2",
    "planner_homo_1t_7r_tp1",
    "planner_hetero_1t_7r_kv_lc",
    "planner_hetero_1t_7r_lc",
    "fixed_2train_6rollout_tp2",
}

STAGE_COLORS = {
    "static_uniform_4t_4r_tp1": "#94a3b8",
    "fixed_4train_4rollout_tp1": "#94a3b8",
    "fixed_2train_6rollout_tp2": "#64748b",
    "planner_homo_2t_6r_tp2": "#38bdf8",
    "planner_homo_1t_7r_tp1": "#38bdf8",
    "planner_hetero_1t_7r_kv_lc": "#f59e0b",
    "planner_hetero_1t_7r_lc": "#f59e0b",
    "libra_full_1t_7r_cmlfq_cost": "#dc2626",
    "grp_optimal_1train_7rollout_hetero": "#dc2626",
}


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


def _load_per_step_series(name: str, metrics: dict[str, Any]) -> list[dict[str, float]]:
    if isinstance(metrics.get("per_step"), list) and metrics["per_step"]:
        return metrics["per_step"]
    run_dir_raw = metrics.get("run_dir")
    if not run_dir_raw:
        return []
    steps_file = Path(run_dir_raw) / "steps.jsonl"
    if not steps_file.is_file():
        return []
    series = []
    for i, line in enumerate(steps_file.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        s = row.get("stats", row)
        st = float(s.get("step_time", s.get("step_time_s", 0.0)))
        gt = int(row.get("generated_tokens", 0))
        series.append(
            {
                "step": int(row.get("step", i)),
                "step_time_s": round(st, 3),
                "generated_tokens": gt,
                "tokens_per_s": round(gt / max(st, 1e-6), 2),
                "reward_mean": round(float(s.get("reward_mean", 0.0)), 4),
            }
        )
    return series


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot E4 ablation & end-to-end convergence")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--grp-json", type=Path, default=None)
    parser.add_argument("--reference-csv", type=Path, default=DEFAULT_REFERENCE_CSV)
    parser.add_argument(
        "--include-intermediate",
        action="store_true",
        help="Include intermediate planner ablation stages in addition to Static-Uniform vs Monza.",
    )
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_lines = ["# E4: End-to-End Closed-Loop RL Summary (Fig. 7 & Fig. 9)", ""]

    grp_exec: dict[str, Any] = {}
    grp_phase1: dict[str, Any] = {}
    if args.grp_json and args.grp_json.exists():
        grp_data = json.loads(args.grp_json.read_text(encoding="utf-8"))
        grp_exec = grp_data.get("phase2_execution_results", {}) or {}
        grp_phase1 = (grp_data.get("phase1_preflight_planning", {}) or {}).get("plan_evaluations", {}) or {}

    if not args.include_intermediate:
        if grp_exec:
            grp_exec = {k: v for k, v in grp_exec.items() if k not in INTERMEDIATE_STAGE_KEYS}
        if grp_phase1:
            grp_phase1 = {k: v for k, v in grp_phase1.items() if k not in INTERMEDIATE_STAGE_KEYS}

    if grp_exec:
        summary_lines.extend([
            "## Live 8-GPU End-to-End Closed-Loop Comparison",
            "",
            "| Stage / Plan | Train / Rollout GPUs | TP Layout | Policy | Wall Time (s) | Avg Step (s) | Throughput (tok/s) | Speedup |",
            "| :--- | :---: | :---: | :--- | ---: | ---: | ---: | ---: |",
        ])
        for name, m in grp_exec.items():
            w = float(m.get("wall_s") or m.get("exec_wall_s") or 0.0)
            avg_s = float(m.get("avg_step_s") or 0.0)
            tp = float(m.get("tokens_per_s") or m.get("throughput_tok_s") or 0.0)
            spd = float(m.get("speedup_vs_4train_4rollout") or 1.0)
            tr_g = m.get("reserved_train_gpus", "?")
            ro_g = m.get("rollout_gpus", "?")
            tp_l = m.get("rollout_tp_list", [])
            pol = m.get("policy", "-")
            label = STAGE_SHORT_LABELS.get(name, name)
            summary_lines.append(
                f"| {label} | {tr_g}T + {ro_g}R | `{tp_l}` | `{pol}` | {w:.2f} | {avg_s:.2f} | {tp:.1f} | {spd:.2f}x |"
            )
        summary_lines.append("")
    elif grp_phase1:
        summary_lines.extend([
            "## Phase-1 Preflight Cost-Model Evaluation (Dry-Run)",
            "",
            "| Allocation Plan | Rollout TP Layout | Pred T_train (s) | Pred T_rollout (s) | Pred T_global (s) | Pred Speedup |",
            "| :--- | :---: | ---: | ---: | ---: | ---: |",
        ])
        for name, m in grp_phase1.items():
            summary_lines.append(
                f"| `{name}` | `{m.get('rollout_tp_list', [])}` | "
                f"{float(m.get('predicted_t_train_s', 0.0)):.2f} | "
                f"{float(m.get('predicted_t_rollout_s', 0.0)):.2f} | "
                f"{float(m.get('predicted_t_global_s', 0.0)):.2f} | "
                f"{float(m.get('predicted_speedup_vs_4train_4rollout', 1.0)):.2f}x |"
            )
        summary_lines.append("")

    updates, rewards = _load_live_heldout_evals(args.run_dir)
    is_live_16gpu = bool(rewards)
    source_label = "Live 16-GPU Run (logs/eval/heldout-step-*.json)"

    if not rewards and args.reference_csv and args.reference_csv.exists():
        source_label = "16xA800 Reference Trace (Pre-recorded)"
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

    # 1. Fig. 9: Progressive Ablation Waterfall + Per-Step Throughput
    ablation_source = grp_exec if grp_exec else grp_phase1
    if ablation_source:
        names = list(ablation_source.keys())
        labels = [STAGE_LABELS.get(k, k) for k in names]
        short_labels = [STAGE_SHORT_LABELS.get(k, k) for k in names]
        colors = [STAGE_COLORS.get(k, "#64748b") for k in names]

        if grp_exec:
            throughputs = [
                float(grp_exec[k].get("tokens_per_s") or grp_exec[k].get("throughput_tok_s") or 0.0)
                for k in names
            ]
            speedups = [float(grp_exec[k].get("speedup_vs_4train_4rollout") or 1.0) for k in names]
            per_step_map = {k: _load_per_step_series(k, grp_exec[k]) for k in names}
            has_per_step = any(per_step_map.values())

            if has_per_step:
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.5))
                for k, sl, col in zip(names, short_labels, colors):
                    pts = per_step_map.get(k, [])
                    if not pts:
                        continue
                    xs = [p["step"] + 1 for p in pts]
                    ys = [p["tokens_per_s"] for p in pts]
                    lw = 2.4 if "libra" in k or "grp_optimal" in k else 1.8
                    mk = "D" if "libra" in k or "grp_optimal" in k else "o"
                    ax1.plot(xs, ys, marker=mk, linewidth=lw, color=col, label=sl)
                ax1.set_xlabel("Closed-Loop RL Update Step")
                ax1.set_ylabel("Step Throughput (tokens/s)")
                ax1.set_title("(a) Per-Step Closed-Loop Throughput (8-GPU Live)")
                all_steps = sorted({int(p["step"]) + 1 for pts in per_step_map.values() for p in pts})
                if all_steps:
                    ax1.set_xticks(all_steps)
                all_tps = [float(p["tokens_per_s"]) for pts in per_step_map.values() for p in pts]
                if all_tps:
                    ax1.set_ylim(max(0.0, min(all_tps) * 0.78), max(all_tps) * 1.30)
                ax1.grid(True, linestyle="--", alpha=0.35)
                ax1.legend(fontsize=7.4, loc="upper right", ncol=2, framealpha=0.92)
                bar_ax = ax2
            else:
                fig, bar_ax = plt.subplots(figsize=(6.8, 4.3))

            bar_width = 0.48 if len(names) == 2 else 0.72
            bars = bar_ax.bar(range(len(names)), throughputs, width=bar_width, color=colors, edgecolor="#1e293b", linewidth=0.8)
            bar_ax.set_xticks(range(len(names)))
            if len(names) == 2:
                bar_ax.set_xticklabels(labels, rotation=0, ha="center", fontsize=8.8)
            else:
                bar_ax.set_xticklabels(labels, rotation=12, ha="right", fontsize=8.3)
            bar_ax.set_ylabel("Average Throughput (tokens/s)")
            panel_prefix = "(b) " if has_per_step else ""
            bar_title = (
                "End-to-End Throughput Comparison (8-GPU Live)"
                if len(names) == 2
                else "Progressive Ablation Waterfall (8-GPU Live)"
            )
            bar_ax.set_title(f"{panel_prefix}{bar_title}")
            bar_ax.grid(axis="y", linestyle="--", alpha=0.35)
            ymax = max(throughputs) if throughputs else 1.0
            bar_ax.set_ylim(0, ymax * 1.24)
            for idx, (bar, tp_val, spd) in enumerate(zip(bars, throughputs, speedups)):
                inc_str = ""
                if idx > 0 and throughputs[idx - 1] > 0:
                    delta_pct = (tp_val - throughputs[idx - 1]) / throughputs[idx - 1] * 100.0
                    inc_str = f"\n({delta_pct:+.1f}% vs prev)"
                bar_ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    tp_val + ymax * 0.02,
                    f"{tp_val:.1f} tok/s ({spd:.2f}x){inc_str}",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    fontweight="bold" if idx == len(names) - 1 else "normal",
                )
        else:
            # Dry-run Phase-1 analytical preview
            pred_t = [float(grp_phase1[k].get("predicted_t_global_s") or 1.0) for k in names]
            pred_spd = [float(grp_phase1[k].get("predicted_speedup_vs_4train_4rollout") or 1.0) for k in names]
            fig, bar_ax = plt.subplots(figsize=(6.8, 4.2))
            bar_width = 0.48 if len(names) == 2 else 0.72
            bars = bar_ax.bar(range(len(names)), pred_spd, width=bar_width, color=colors, edgecolor="#1e293b")
            bar_ax.set_xticks(range(len(names)))
            if len(names) == 2:
                bar_ax.set_xticklabels(labels, rotation=0, ha="center", fontsize=8.8)
            else:
                bar_ax.set_xticklabels(labels, rotation=12, ha="right", fontsize=8.3)
            bar_ax.set_ylabel("Predicted Step Speedup (x)")
            bar_ax.set_title(
                "E4: End-to-End Preflight Speedup Preview (Dry-Run Cost Model)"
                if len(names) == 2
                else "E4: GRP Preflight Ablation Preview (Dry-Run Cost Model)"
            )
            bar_ax.grid(axis="y", linestyle="--", alpha=0.35)
            ymax = max(pred_spd) if pred_spd else 1.0
            bar_ax.set_ylim(0, ymax * 1.22)
            for bar, spd, t_s in zip(bars, pred_spd, pred_t):
                bar_ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    spd + ymax * 0.02,
                    f"{spd:.2f}x ({t_s:.1f}s)",
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                )

        fig.tight_layout()
        fig.savefig(args.output_dir / "fig9_ablation_waterfall.png", dpi=180)
        fig.savefig(args.output_dir / "fig9_ablation_waterfall.pdf")
        plt.close(fig)

    # 2. Fig. 7: Live 8-GPU Cumulative Wall Time + 16-GPU Qwen3-14B Reward Convergence
    has_wall_curves = bool(grp_exec) and any(
        _load_per_step_series(k, grp_exec[k]) for k in grp_exec
    )
    if rewards or has_wall_curves:
        if has_wall_curves and rewards:
            fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.2, 4.3))
        elif has_wall_curves:
            fig, ax_l = plt.subplots(figsize=(6.4, 4.1))
            ax_r = None
        else:
            fig, ax_r = plt.subplots(figsize=(6.4, 4.1))
            ax_l = None

        if ax_l is not None:
            all_wall_steps: set[int] = set()
            for k in grp_exec:
                pts = _load_per_step_series(k, grp_exec[k])
                if not pts:
                    continue
                cum_t = []
                acc = 0.0
                xs = []
                for p in pts:
                    acc += float(p["step_time_s"])
                    step_num = int(p["step"]) + 1
                    xs.append(step_num)
                    all_wall_steps.add(step_num)
                    cum_t.append(acc)
                col = STAGE_COLORS.get(k, "#64748b")
                sl = STAGE_SHORT_LABELS.get(k, k)
                lw = 2.4 if "libra" in k or "grp_optimal" in k else 1.8
                ax_l.plot(xs, cum_t, marker="o", linewidth=lw, color=col, label=sl)
            if all_wall_steps:
                ax_l.set_xticks(sorted(all_wall_steps))
            ax_l.set_xlabel("Training Update Step")
            ax_l.set_ylabel("Cumulative Wall-Clock Time (s)")
            ax_l.set_title("(a) 8-GPU Live Closed-Loop Time-to-Step")
            ax_l.grid(True, linestyle="--", alpha=0.35)
            ax_l.legend(fontsize=7.8, loc="best")

        if ax_r is not None:
            ax_r.plot(
                updates,
                rewards,
                marker="o",
                color="#dc2626" if is_live_16gpu else "#1d4ed8",
                linewidth=2.0,
                label=f"Monza ({source_label})",
            )
            ax_r.set_xlabel("Training Update Step")
            ax_r.set_ylabel("Held-out Task Reward")
            prefix = "(b) " if ax_l is not None else ""
            ax_r.set_title(f"{prefix}16-GPU Qwen3-14B Reward Convergence")
            ax_r.grid(True, linestyle="--", alpha=0.35)
            ax_r.legend(fontsize=8.0)

        fig.tight_layout()
        fig.savefig(args.output_dir / "fig7_e2e_convergence.png", dpi=180)
        fig.savefig(args.output_dir / "fig7_e2e_convergence.pdf")
        plt.close(fig)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

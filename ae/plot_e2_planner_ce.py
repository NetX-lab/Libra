#!/usr/bin/env python3
"""Generate Fig. 10(b), Fig. 11 plots, and e2_summary.md from E2 metrics JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot E2 Planner & CE results")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    data = json.loads(args.input.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    scaling = data["planner_scaling"]
    ce = data["ce_fidelity"]

    r_src = "Measured GPU" if ce.get("rollout_data_source") == "real_gpu_calibration" else "Analytical Check"
    t_src = "Measured GPU" if ce.get("train_data_source") == "real_gpu_calibration" else "Analytical Check"

    md_lines = [
        "# E2: Planner Scaling & Cost Evaluator Fidelity Summary (Fig. 10b & Fig. 11)",
        "",
        "## Global Resource Planner Memoization Scaling (Fig. 10b)",
        "",
        "| Cluster GPUs | Without Memo (s) | With Memo (s) | Speedup | DP Calls (w/ vs w/o Memo) |",
        "| ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in scaling:
        c_with = r.get("rollout_dp_calls_with_memo", "-")
        c_wo = r.get("rollout_dp_calls_without_memo", "-")
        md_lines.append(
            f"| {r['gpus']} | {r['without_memo_s']:.3f} | {r['with_memo_s']:.3f} | "
            f"{r['speedup']:.2f}x | {c_with} vs {c_wo} |"
        )
    md_lines.extend([
        "",
        "## Cost Evaluator Fidelity (Fig. 11)",
        "",
        f"- **Rollout CE Source**: `{r_src}` — Mean MAPE = **{ce['rollout_mape_mean_pct']:.2f}%** ({len(ce['rollout_validation'])} points)",
        f"- **Training CE Source**: `{t_src}` — Mean MAPE = **{ce['train_mape_mean_pct']:.2f}%** ({len(ce['train_validation'])} points)",
        "",
    ])
    (args.output_dir / "e2_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    if args.no_plot:
        return 0

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Fig 10b: Planner search time vs GPU count
    gpus = [r["gpus"] for r in scaling]
    with_memo = [r["with_memo_s"] for r in scaling]
    without_memo = [r["without_memo_s"] for r in scaling]
    speedups = [r["speedup"] for r in scaling]

    fig1, ax = plt.subplots(figsize=(6.2, 4.0))
    x = range(len(gpus))
    w = 0.36
    b1 = ax.bar([i - w / 2 for i in x], without_memo, width=w, label="Without Memo", color="#94a3b8", edgecolor="#1e293b")
    b2 = ax.bar([i + w / 2 for i in x], with_memo, width=w, label="With Memo (Libra)", color="#16a34a", edgecolor="#1e293b")
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{g} GPUs" for g in gpus])
    ax.set_xlabel("Cluster Scale (Total GPUs)")
    ax.set_ylabel("Planner Search Time (s)")
    ax.set_title("Planner Search Time vs. Cluster Scale (Fig. 10b)")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ymax = max(without_memo + with_memo) if (without_memo + with_memo) else 1.0
    ax.set_ylim(0, ymax * 1.22)
    for bar_wo, bar_wi, spd in zip(b1, b2, speedups):
        top_y = max(bar_wo.get_height(), bar_wi.get_height())
        mid_x = 0.5 * (bar_wo.get_x() + bar_wo.get_width() / 2 + bar_wi.get_x() + bar_wi.get_width() / 2)
        ax.text(mid_x, top_y + ymax * 0.025, f"{spd:.1f}x faster", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#15803d")
    fig1.tight_layout()
    fig1.savefig(args.output_dir / "fig10b_planner_search_time.png", dpi=180)
    fig1.savefig(args.output_dir / "fig10b_planner_search_time.pdf")
    plt.close(fig1)

    # Fig 11: CE fidelity (Rollout MAPE by TP/len + Train scatter)
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.0))

    def _seq_bin(seq_len: int) -> int:
        if seq_len <= 1200:
            return 1152
        if seq_len <= 1400:
            return 1280
        if seq_len <= 1800:
            return 1536
        if seq_len <= 2200:
            return 2048
        if seq_len <= 3200:
            return 2560
        return seq_len

    by_tp: dict[int, dict[int, list[float]]] = {}
    for item in ce["rollout_validation"]:
        b = _seq_bin(int(item["seq_len"]))
        by_tp.setdefault(int(item["tp"]), {}).setdefault(b, []).append(float(item["mape_pct"]))
    max_y = 0.0
    for tp, bins in sorted(by_tp.items()):
        xs = sorted(bins.keys())
        ys = [sum(bins[x]) / len(bins[x]) for x in xs]
        if ys:
            max_y = max(max_y, max(ys))
        ax1.plot(xs, ys, marker="o", linewidth=1.8, label=f"TP={tp}")
    if max_y > 0:
        ax1.set_ylim(0, max_y * 1.22)
    ax1.set_xscale("log", base=2)
    ax1.set_xlabel("Sequence Length (tokens)")
    ax1.set_ylabel("MAPE (%)")
    ax1.set_title(f"(a) Rollout CE MAPE ({r_src}, Mean={ce['rollout_mape_mean_pct']:.2f}%)")
    ax1.legend(fontsize=8)
    ax1.grid(True, linestyle="--", alpha=0.35)

    preds = [p["predicted_s"] for p in ce["train_validation"]]
    meas = [p["measured_s"] for p in ce["train_validation"]]
    if preds and meas:
        lo = min(preds + meas) * 0.90
        hi = max(preds + meas) * 1.10
        ax2.plot([lo, hi], [lo, hi], "k--", linewidth=1.1, label="y = x (Perfect)")
        ax2.scatter(preds, meas, color="#dc2626", edgecolor="#1e293b", s=45, alpha=0.85, label="CE Prediction")
    ax2.set_xlabel("CE Predicted Iter Time (s)")
    ax2.set_ylabel("Measured Iter Time (s)")
    ax2.set_title(f"(b) Training CE Fidelity ({t_src}, Mean MAPE={ce['train_mape_mean_pct']:.2f}%)")
    ax2.legend(fontsize=8)
    ax2.grid(True, linestyle="--", alpha=0.35)

    fig2.tight_layout()
    fig2.savefig(args.output_dir / "fig11_ce_fidelity.png", dpi=180)
    fig2.savefig(args.output_dir / "fig11_ce_fidelity.pdf")
    plt.close(fig2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Generate Fig. 10(b) and Fig. 11 plots from E2 metrics JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot E2 Planner & CE results")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = json.loads(args.input.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Fig 10b: Planner search time vs GPU count
    scaling = data["planner_scaling"]
    gpus = [r["gpus"] for r in scaling]
    with_memo = [r["with_memo_s"] for r in scaling]
    without_memo = [r["without_memo_s"] for r in scaling]

    fig1, ax = plt.subplots(figsize=(5.5, 3.8))
    x = range(len(gpus))
    w = 0.35
    ax.bar([i - w / 2 for i in x], without_memo, width=w, label="Without Memo", color="#94a3b8", edgecolor="#1e293b")
    ax.bar([i + w / 2 for i in x], with_memo, width=w, label="With Memo (Libra)", color="#16a34a", edgecolor="#1e293b")
    ax.set_xticks(list(x))
    ax.set_xticklabels([str(g) for g in gpus])
    ax.set_xlabel("Number of GPUs")
    ax.set_ylabel("Planner Search Time (s)")
    ax.set_title("Planner Search Time vs. Cluster Scale (Fig. 10b)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig1.tight_layout()
    fig1.savefig(args.output_dir / "fig10b_planner_search_time.png", dpi=180)
    fig1.savefig(args.output_dir / "fig10b_planner_search_time.pdf")
    plt.close(fig1)

    # Fig 11: CE fidelity (Rollout MAPE by TP/len + Train scatter)
    ce = data["ce_fidelity"]
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8))

    by_tp: dict[int, list[tuple[int, float]]] = {}
    for item in ce["rollout_validation"]:
        by_tp.setdefault(item["tp"], []).append((item["seq_len"], item["mape_pct"]))
    for tp, pts in sorted(by_tp.items()):
        pts.sort()
        ax1.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=f"TP={tp}")
    ax1.set_xscale("log", base=2)
    ax1.set_xlabel("Sequence Length (tokens)")
    ax1.set_ylabel("MAPE (%)")
    r_src = "Measured GPU" if ce.get("rollout_data_source") == "real_gpu_calibration" else "Analytical Check"
    t_src = "Measured GPU" if ce.get("train_data_source") == "real_gpu_calibration" else "Analytical Check"
    ax1.set_title(f"(a) Rollout CE MAPE ({r_src}, Mean={ce['rollout_mape_mean_pct']:.2f}%)")
    ax1.legend(fontsize=8)
    ax1.grid(True, linestyle="--", alpha=0.35)

    preds = [p["predicted_s"] for p in ce["train_validation"]]
    meas = [p["measured_s"] for p in ce["train_validation"]]
    lo = min(preds + meas) * 0.95
    hi = max(preds + meas) * 1.05
    ax2.plot([lo, hi], [lo, hi], "k--", linewidth=1.0, label="y = x (Perfect)")
    ax2.scatter(preds, meas, color="#dc2626", alpha=0.8, label="CE Prediction")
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

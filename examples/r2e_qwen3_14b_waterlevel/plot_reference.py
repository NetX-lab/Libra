"""Render the waterlevel reference figure from the adjacent per-update CSV."""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(csv_path, output):
    with csv_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    updates = [int(row["update"]) for row in rows]
    if updates != list(range(1, 101)):
        raise ValueError("Expected updates 1 through 100 in order")

    phases = [
        ("first_group_wait_s", "Wait for first group", "#99c6df"),
        ("first_group_to_full_batch_s", "First group to full batch", "#267aab"),
        ("full_batch_to_adam_s", "Full batch to Adam", "#268474"),
        ("post_update_s", "Post-update planning and handoff", "#d79933"),
        ("publication_s", "Publication in this update", "#8662a4"),
    ]
    groups = [
        ("core_groups", "Core", "#394f70"),
        ("hybrid_tp4_service_groups", "Hybrid from one TP4 service", "#2e8d92"),
        ("hybrid_pair_of_tp2_services_groups", "Hybrid from two TP2 services", "#dfac5b"),
    ]
    totals = [float(row["step_excluding_eval_s"]) for row in rows]
    phase_series = [(label, color, [float(row[key]) for row in rows]) for key, label, color in phases]
    residual = [total - sum(values[i] for _, _, values in phase_series) for i, total in enumerate(totals)]
    # The wall-time column is rounded to milliseconds. The phase columns retain microseconds.
    if min(residual) < -0.00051:
        raise ValueError("Non-overlapping phases exceed update wall time")
    phase_series.append(("Other intervals", "#adb4b9", [max(0, value) for value in residual]))
    group_series = [(label, color, [int(row[key]) for row in rows]) for key, label, color in groups]
    if any(sum(values[i] for _, _, values in group_series) != 24 for i in range(len(rows))):
        raise ValueError("Expected 24 complete groups in every update")

    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(14, 7.8),
                                      gridspec_kw={"height_ratios": [2.35, 1]})
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.095, top=0.79, hspace=0.71)
    fig.text(0.075, 0.961, "Qwen3-14B waterlevel training", fontsize=21, weight="bold")
    fig.text(0.075, 0.922,
             f"100 updates on 16 GPUs   |   {sum(totals):,.1f} s excluding evaluation   |   24 groups per update",
             fontsize=11, color="#394958")

    for ax, series in [(top, phase_series), (bottom, group_series)]:
        base = [0] * len(rows)
        for label, color, values in series:
            ax.bar(updates, values, bottom=base, width=0.88, color=color, linewidth=0, label=label)
            base = [height + value for height, value in zip(base, values)]
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dde3e7", linewidth=0.65)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#a6b1b9")
        ax.tick_params(length=3, color="#a6b1b9", labelsize=9)
        ax.set_xlim(0.2, 100.8)
    top.set_ylabel("Seconds per update")
    top.legend(ncol=3, loc="lower left", bbox_to_anchor=(-0.008, 1.045), frameon=False,
               columnspacing=2, handlelength=1.5, fontsize=10)
    bottom.set_ylabel("Complete groups")
    bottom.set_xlabel("Successful update")
    bottom.set_ylim(0, 24.5)
    bottom.set_yticks([0, 8, 16, 24])
    bottom.set_xticks([1, *range(10, 101, 10)])
    bottom.legend(ncol=3, loc="lower left", bbox_to_anchor=(-0.008, 1.03), frameon=False,
                  columnspacing=2, handlelength=1.5, fontsize=10)
    fig.savefig(output, dpi=155, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    folder = Path(__file__).resolve().parent
    parser.add_argument("--csv", type=Path, default=folder / "reference-updates.csv")
    parser.add_argument("--output", type=Path, default=folder / "reference-training.png")
    args = parser.parse_args()
    plot(args.csv, args.output)

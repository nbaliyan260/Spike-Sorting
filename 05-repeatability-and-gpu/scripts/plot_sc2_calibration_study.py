"""Show every full C14 accuracy score and the between-run sample SD."""
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def export(study):
    result = json.loads((study / "summary.json").read_text())
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    fig.subplots_adjust(bottom=.20, left=.13)
    groups = [("baseline", "Usual calibration", "#336D74"),
              ("calibration_seed_42", "Calibration seed fixed", "#904968")]
    with (study / "accuracy_by_run.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["condition", "run", "accuracy_percent", "matched", "extra", "missed"])
        for position, (condition, label, color) in enumerate(groups):
            rows = result["conditions"][condition]["runs"]
            values = np.array([100 * r["accuracy"]["accuracy"] for r in rows])
            for r, value in zip(rows, values):
                score = r["accuracy"]
                writer.writerow([condition, r["run"], value, score["tp"], score["fp"], score["fn"]])
            ax.scatter(position + np.linspace(-.16, .12, len(rows)), values, s=24, alpha=.55,
                       color=color, linewidths=0)
            ax.errorbar(position + .23, values.mean(), yerr=values.std(ddof=1), fmt="D",
                        color="#1D2B32", markersize=7, capsize=6, linewidth=1.7)
    ax.set(xticks=[0, 1], xticklabels=[g[1] for g in groups], xlim=(-.45, 1.55),
           ylim=(0, 100), ylabel="Accuracy on the known C14 neuron (%)")
    ax.set_title("SpyKING CIRCUS 2 on full C14", loc="left", weight="bold")
    ax.grid(axis="y", alpha=.19)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(.5, .005, "Each dot is one run. Diamonds show the mean. Bars show one sample standard deviation.",
             ha="center", fontsize=8)
    fig.savefig(study / "accuracy_with_error_bars.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    export(Path(sys.argv[1]))

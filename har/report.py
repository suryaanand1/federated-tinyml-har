"""Summarize source models within seed first, then summarize independent seeds."""

import csv
import json
import sys
from pathlib import Path
from collections import defaultdict

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


def report(out):
    lock = json.loads((out / "lock.json").read_text())
    seeds = lock["seeds"]
    ids = lock["groups"]["test"]
    methods = ["central", "local", "fed", "fp32", "int8"]
    data = defaultdict(list)
    for row in csv.DictReader((out / "scores.csv").read_text().splitlines()):
        data[row["method"], row["target"], int(row["seed"])].append(
            [float(row[k]) for k in ("accuracy", "macro_f1")]
        )

    def values(method, target="all"):
        rows = [data[method, str(target), s] for s in seeds]
        if any(
            len(r) != (len(lock["counts"]) if method == "local" else 1) for r in rows
        ):
            raise ValueError("Incomplete source scores")
        return np.mean(rows, axis=1)

    with (out / "summary.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["method", "target", "accuracy", "macro_f1", "sd_accuracy", "sd_macro_f1"]
        )
        for method in methods:
            for target in ["all", *ids]:
                a = values(method, target)
                writer.writerow([method, target, *a.mean(0), *a.std(0, ddof=1)])
    curves = defaultdict(list)
    for row in csv.DictReader((out / "development.csv").read_text().splitlines()):
        if float(row["lr"]) == lock["lr"]:
            curves[row["method"], int(row["round"])].append(float(row["macro_f1"]))
    rounds = sorted({r for m, r in curves})
    navy, teal, amber = "#19375C", "#007D72", "#B45713"
    plt.rcParams.update(
        {
            "text.color": navy,
            "axes.labelcolor": navy,
            "axes.titleweight": "bold",
            "xtick.color": navy,
            "ytick.color": navy,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#CBD6DF",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for ax in axes:
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.set_ylim(0.44, 1.01)
        ax.set_ylabel("Macro-F1")
        ax.grid(axis="y", color="#E1E8EF")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=7)
    ax, bx = axes
    ax.set_title("Development across training rounds", loc="left", pad=16)
    bx.set_title("Generalization to unseen participants", loc="left", pad=16)
    ax.axvline(lock["rounds"], ls="--", color="#8597AC")
    ax.set_xlabel("Round  ·  dashed line marks selected checkpoint", labelpad=12)
    bx.set_xlabel("Official test participant ID", labelpad=12)
    bx.set_xticks(range(len(ids)), ids)
    for method, label, color, marker in zip(
        ["central", "fed", "local"],
        ["Centralized", "FedAvg", "Local only"],
        [navy, teal, amber],
        ["s", "o", "^"],
    ):
        curve = np.array([curves[method, r] for r in rounds])
        ax.plot(rounds, curve.mean(1), color=color, lw=2, label=label)
        ax.fill_between(rounds, curve.min(1), curve.max(1), color=color, alpha=0.10)
        points = np.array([values(method, p)[:, 1] for p in ids])
        bx.scatter(
            range(len(ids)),
            points.mean(1),
            color=color,
            marker=marker,
            s=50,
            edgecolor="white",
            linewidth=0.6,
        )
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(out / "performance.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    report(Path(sys.argv[1]))

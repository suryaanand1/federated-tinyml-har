"""Descriptive error analysis of frozen FedAvg checkpoints only."""

from pathlib import Path
import sys
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from .data import load
from .evaluate import verify, models
from .model import forward


def errors(out):
    lock = verify(out)
    x, y, people, _ = load("test")
    with np.load(out / "scaler.npz") as s:
        x = ((x - s["mean"]) / s["sd"]).astype("f")
    matrices = []
    for seed in lock["seeds"]:
        (weights,) = models(out, seed, "fed")
        pred = forward(weights, x)[1].argmax(1)
        matrices.append(np.bincount(6 * y + pred, minlength=36).reshape(6, 6))
    cm = np.mean(matrices, axis=0)
    rate = cm / cm.sum(1, keepdims=True)
    labels = ["Walking", "Upstairs", "Downstairs", "Sitting", "Standing", "Lying"]
    np.savetxt(
        out / "confusion.csv", rate, delimiter=",", header=",".join(labels), comments=""
    )
    navy = "#183758"
    fig, ax = plt.subplots(figsize=(7.5, 5.7), layout="constrained")
    palette = LinearSegmentedColormap.from_list("ocean", ["#F1F6FA", "#4CB6AE", navy])
    ax.imshow(rate, vmin=0, vmax=1, cmap=palette, aspect="auto")
    for (i, j), v in np.ndenumerate(rate):
        ax.text(
            j,
            i,
            f"{100*v:.1f}%",
            ha="center",
            va="center",
            color="white" if v > 0.58 else navy,
            weight="bold" if i == j else "normal",
        )
    ax.set_xticks(range(6), labels)
    ax.set_yticks(range(6), labels)
    ax.tick_params(length=0, pad=8, colors=navy)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Predicted activity", labelpad=12, color=navy)
    ax.set_ylabel("Recorded activity", labelpad=12, color=navy)
    ax.set_title(
        "FedAvg   /   Held-out predictions by activity",
        loc="left",
        color=navy,
        pad=14,
        weight="bold",
    )
    fig.savefig(out / "confusion.png", dpi=170)


if __name__ == "__main__":
    errors(Path(sys.argv[1]))

"""Post-hoc paired participant bootstrap from the published score table."""

import csv
import json
import sys
from pathlib import Path

import numpy as np


def bootstrap(out, draws=20000):
    lock = json.loads((out / "lock.json").read_text())
    ids = lock["groups"]["test"]
    rows = list(csv.DictReader((out / "scores.csv").read_text().splitlines()))
    groups = {}
    counts = {}
    for row in rows:
        if row["target"] == "all":
            continue
        person = int(row["target"])
        n = int(row["windows"])
        if counts.setdefault(person, n) != n:
            raise ValueError("Inconsistent window count")
        key = row["method"], person, int(row["seed"]), row["source"]
        if key in groups:
            raise ValueError("Duplicate score")
        groups[key] = float(row["accuracy"])

    # Each person carries every model and repetition into the same draw.
    def accuracy(method):
        sources = lock["groups"]["train"] if method == "local" else ["all"]
        return np.array(
            [
                np.mean(
                    [
                        groups[method, p, s, str(source)]
                        for s in lock["seeds"]
                        for source in sources
                    ]
                )
                for p in ids
            ]
        )

    ix = np.random.default_rng(240).integers(len(ids), size=(draws, len(ids)))
    weights = np.array([counts[p] for p in ids])
    fed = accuracy("fed")
    comparisons = {
        "FedAvg": fed,
        "FedAvg minus local": fed - accuracy("local"),
        "FedAvg minus centralized": fed - accuracy("central"),
        "INT8 minus float": accuracy("int8") - accuracy("fp32"),
    }
    for label, values in comparisons.items():
        samples = np.average(values[ix], axis=1, weights=weights[ix])
        yield label, np.average(values, weights=weights), *np.quantile(
            samples, [0.025, 0.975]
        )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    with (root / "accuracy_intervals.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["contrast", "estimate", "lower_95", "upper_95"])
        writer.writerows(bootstrap(root))

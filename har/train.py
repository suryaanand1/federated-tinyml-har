"""Development sweep and checkpoint lock. No test signal or test label reads."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

from .data import digest, prepare
from .model import average, epoch, initial, score

SEEDS = (17, 43, 89)
RATES = (0.03, 0.1)
ROUNDS = (20, 40, 60)


def sweep(clients, seed, lr):
    pooled = tuple(map(np.concatenate, zip(*clients)))
    counts = [len(y) for x, y in clients]
    central = fed = initial(seed)
    local = [fed] * len(clients)
    rng = np.random.default_rng(seed)
    for r in range(1, max(ROUNDS) + 1):
        central = epoch(central, pooled, lr, rng)
        # Match within-client shuffles between FedAvg and independent training.
        keys = rng.integers(2**32, size=len(clients))

        def update(models):
            return [
                epoch(w, data, lr, np.random.default_rng(key))
                for w, data, key in zip(models, clients, keys, strict=True)
            ]

        fed = average(update([fed] * len(clients)), counts)
        local = update(local)
        yield r, {"central": [central], "fed": [fed], "local": local}


def train(out):
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Use a fresh output directory")
    clients, dev, scaling, groups = prepare()
    candidates = {(r, lr): [] for r in ROUNDS for lr in RATES}
    snapshots = {}
    with (out / "development.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "lr", "round", "method", "accuracy", "macro_f1"])
        for seed in SEEDS:
            for lr in RATES:
                for r, methods in sweep(clients, seed, lr):
                    for name, models in methods.items():
                        acc, f1 = score(models, *dev)
                        writer.writerow([seed, lr, r, name, acc, f1])
                        if r in ROUNDS:
                            candidates[r, lr].append(f1)
                            snapshots[seed, r, lr, name] = models
    best = max(candidates, key=lambda k: np.mean(candidates[k]))
    r, lr = best
    np.savez(out / "scaler.npz", mean=scaling[0], sd=scaling[1])
    for seed in SEEDS:
        np.savez(
            out / f"{seed}.npz",
            **{
                f"{name}_{j}": np.stack(layer)
                for name in methods
                for j, layer in enumerate(zip(*snapshots[seed, r, lr, name]))
            },
        )
    lock = dict(
        rounds=r,
        lr=lr,
        seeds=SEEDS,
        groups={k: v.tolist() for k, v in groups.items()},
        counts=[len(y) for x, y in clients],
        dev_windows=len(dev[1]),
        grid=[
            dict(rounds=k[0], lr=k[1], mean_f1=np.mean(v))
            for k, v in candidates.items()
        ],
        sha256={p.name: digest(p) for p in sorted(out.iterdir())},
    )
    (out / "lock.json").write_text(json.dumps(lock, indent=2) + "\n")
    print(best, lock["grid"])


if __name__ == "__main__":
    train(Path(sys.argv[1]))

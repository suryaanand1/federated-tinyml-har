"""Export locked FedAvg models before opening the test signals."""

import csv
import json
import platform
import sys
from pathlib import Path

import numpy as np

from .data import digest, load, prepare
from .model import forward, metrics


def verify(out):
    lock = json.loads((out / "lock.json").read_text())
    for filename, expected in lock["sha256"].items():
        if digest(out / filename) != expected:
            raise ValueError(f"Lock mismatch: {filename}")
    return lock


def models(out, seed, name):
    with np.load(out / f"{seed}.npz") as z:
        return list(zip(*(z[f"{name}_{j}"] for j in range(4)), strict=True))


def evaluate(out):
    from .lite import convert, run

    lock = verify(out)
    clients, _, scaling, groups = prepare()
    if lock["groups"] != {k: v.tolist() for k, v in groups.items()} or lock[
        "counts"
    ] != [len(y) for _, y in clients]:
        raise ValueError("Participant assignment differs from the training lock")
    with np.load(out / "scaler.npz") as z:
        mean, sd = z["mean"], z["sd"]
    np.testing.assert_allclose(scaling, (mean, sd))
    calibration = np.vstack(
        [a[np.linspace(0, len(a) - 1, 32, dtype=int)] for a, b in clients]
    )
    report = dict(
        host=platform.platform(), python=platform.python_version(), exports={}
    )
    for seed in lock["seeds"]:
        (weights,) = models(out, seed, "fed")
        for kind in ("fp32", "int8"):
            path = out / f"{seed}-{kind}.tflite"
            path.write_bytes(convert(weights, calibration if kind == "int8" else None))
    report["parameter_bytes"] = sum(w.nbytes for w in weights)
    report["payload_bytes"] = (
        2 * len(clients) * lock["rounds"] * report["parameter_bytes"]
    )
    x, y, ids, _ = load("test")
    x = ((x - mean) / sd).astype("f")
    with (out / "scores.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["seed", "method", "source", "target", "windows", "accuracy", "macro_f1"]
        )

        def record(name, source, probs):
            pred = probs.argmax(1)
            for p in [0, *groups["test"]]:
                ix = ids == p if p else np.ones(len(y), bool)
                writer.writerow(
                    [
                        seed,
                        name,
                        source,
                        p or "all",
                        int(ix.sum()),
                        *metrics(y[ix], pred[ix]),
                    ]
                )

        for seed in lock["seeds"]:
            for name in ("central", "local"):
                for i, w in enumerate(models(out, seed, name)):
                    probs = forward(w, x)[1]
                    record(
                        name, groups["train"][i] if name == "local" else "all", probs
                    )
            ref = forward(models(out, seed, "fed")[0], x)[1]
            record("fed", "all", ref)
            for kind in ("fp32", "int8"):
                path = out / f"{seed}-{kind}.tflite"
                probs, info = run(path.read_bytes(), x, kind == "int8")
                if kind == "fp32":
                    np.testing.assert_allclose(probs, ref, atol=1e-5)
                info["max_abs_difference"] = float(np.max(np.abs(probs - ref)))
                info["sha256"] = digest(path)
                report["exports"][path.name] = info
                record(kind, "all", probs)
    (out / "deployment.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))

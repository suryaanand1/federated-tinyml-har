"""Read only the requested signal partition from the pinned nested archive."""

import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ARCHIVE = Path("data/uci.zip")
SHA = "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split(train, test):
    ids = np.unique(train)
    if (
        set(ids) & set(test)
        or set(ids) | set(test) != set(range(1, 31))
        or len(ids) != 21
    ):
        raise ValueError("Invalid participant split")
    dev = ids[4::5]
    return {"train": np.setdiff1d(ids, dev), "dev": dev, "test": np.unique(test)}


def features(signal):
    # [window, time, axis] for one sensor
    x = np.concatenate([signal, np.linalg.norm(signal, axis=2, keepdims=True)], axis=2)
    return np.hstack(
        [x.mean(1), x.std(1), x.min(1), x.max(1), np.abs(np.diff(x, axis=1)).mean(1)]
    )


def load(part="train"):
    if digest(ARCHIVE) != SHA:
        raise ValueError("Unexpected UCI archive")
    with ZipFile(ARCHIVE) as outer, ZipFile(
        BytesIO(outer.read("UCI HAR Dataset.zip"))
    ) as z:

        def read(p, name, dtype=int):
            return np.loadtxt(
                BytesIO(z.read(f"UCI HAR Dataset/{p}/{name}_{p}.txt")), dtype
            )

        ids = {p: read(p, "subject") for p in ("train", "test")}
        groups = split(ids["train"], ids["test"])
        subject = ids[part]
        y = read(part, "y") - 1
        blocks = []
        for sensor in ("total_acc", "body_gyro"):
            channels = [
                read(part, f"Inertial Signals/{sensor}_{a}", float) for a in "xyz"
            ]
            blocks.append(features(np.stack(channels, axis=2)))
        x = np.hstack(blocks)
        if (
            x.shape != (len(subject), 40)
            or not np.isfinite(x).all()
            or set(y) != set(range(6))
        ):
            raise ValueError("Invalid signals or labels")
        return x, y, subject, groups


def scaler(clients):
    moments = [(len(x), x.sum(0), (x * x).sum(0)) for x in clients]
    n, total, squares = map(sum, zip(*moments))
    mean = total / n
    return mean, np.sqrt(np.maximum(squares / n - mean**2, 1e-12))


def prepare():
    x, y, people, groups = load()
    clients = [people == p for p in groups["train"]]
    mean, sd = scaler([x[m] for m in clients])
    x = ((x - mean) / sd).astype("f")
    dev = np.isin(people, groups["dev"])
    return [(x[m], y[m]) for m in clients], (x[dev], y[dev]), (mean, sd), groups

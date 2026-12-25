import csv
import json
from pathlib import Path
import numpy as np
import pytest

from har.data import features, split, scaler, digest
from har.model import metrics, initial, forward, epoch, average
from har.train import sweep
from har.evaluate import verify
from har.uncertainty import bootstrap


OUT = Path("results")


def test_split_and_overlap_guard():
    groups = split(np.arange(1, 22), np.arange(22, 31))
    assert groups["dev"].tolist() == [5, 10, 15, 20]
    with pytest.raises(ValueError):
        split(np.arange(1, 22), np.arange(21, 31))


def test_features_are_window_local():
    x = np.ones((2, 128, 3))
    x[1] *= 99
    first = features(x)[0]
    np.testing.assert_allclose(first[:4], [1, 1, 1, np.sqrt(3)])
    assert np.all(first[-4:] == 0)
    np.testing.assert_array_equal(first, features(x[:1])[0])


def test_moments_weight_by_samples():
    x = np.column_stack((np.arange(11), np.ones(11)))
    mu, sd = scaler([x[:1], x[1:]])
    np.testing.assert_allclose(mu, x.mean(0))
    np.testing.assert_allclose(sd[0], x[:, 0].std())
    assert sd[1] > 0


def test_metric_includes_all_classes():
    acc, f1 = metrics(np.arange(6), np.array([0, 1, 2, 3, 4, 4]))
    assert acc == pytest.approx(5 / 6)
    assert f1 == pytest.approx((4 + 2 / 3) / 6)


def test_weighted_layers_and_invalid_counts():
    w = average(
        [(np.array([2]), np.array([1])), (np.array([6]), np.array([9]))], [1, 3]
    )
    np.testing.assert_allclose(w, [[5], [7]])
    with pytest.raises(ValueError):
        average([w], [0])


def test_round_two_uses_global_restart():
    clients = [
        (np.ones((n, 40), "f") * s, np.full(n, i))
        for i, (n, s) in enumerate([(3, 1), (7, -1)])
    ]
    it = sweep(clients, 17, 0.03)
    _, one = next(it)
    _, two = next(it)
    for i, step in enumerate([one, two]):
        start = one["fed"][0] if i else initial(17)
        after = [epoch(start, c, 0.03, np.random.default_rng(0)) for c in clients]
        for got, a, b in zip(step["fed"][0], *after):
            np.testing.assert_allclose(got, 0.3 * a + 0.7 * b, atol=1e-6)
    assert not np.allclose(two["fed"][0][3], two["local"][0][3])


def test_sgd_improves_loss_without_mutating_start():
    w = initial(43)
    x = np.ones((8, 40), "f")
    new = epoch(w, (x, np.zeros(8, int)), 0.03, np.random.default_rng(0))
    assert forward(new, x)[1][0, 0] > forward(w, x)[1][0, 0]
    np.testing.assert_array_equal(w[3], np.zeros(6))


def test_frozen_choice_and_integrity():
    lock = json.loads((OUT / "lock.json").read_text())
    assert digest(OUT / "development.csv") == lock["sha256"]["development.csv"]
    rows = list(csv.DictReader((OUT / "development.csv").read_text().splitlines()))

    def score(candidate):
        scores = [
            float(r["macro_f1"])
            for r in rows
            if int(r["round"]) == candidate["rounds"]
            and float(r["lr"]) == candidate["lr"]
        ]
        assert len(scores) == 9
        assert np.mean(scores) == pytest.approx(candidate["mean_f1"])
        return np.mean(scores)

    chosen = max(lock["grid"], key=score)
    assert (chosen["rounds"], chosen["lr"]) == (lock["rounds"], lock["lr"])
    assert set(lock["groups"]["train"]).isdisjoint(
        lock["groups"]["dev"] + lock["groups"]["test"]
    )
    assert set(lock["groups"]["dev"]).isdisjoint(lock["groups"]["test"])


def test_tampered_checkpoint_is_rejected(tmp_path):
    (tmp_path / "lock.json").write_text(json.dumps({"sha256": {"model.npz": "bad"}}))
    (tmp_path / "model.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Lock mismatch"):
        verify(tmp_path)


def test_preprocessing_excludes_development(monkeypatch):
    from har import data

    ids = np.arange(1, 22)
    groups = split(ids, np.arange(22, 31))
    x = np.repeat(ids[:, None], 40, axis=1).astype(float)
    x[np.isin(ids, groups["dev"])] = 1e6
    monkeypatch.setattr(data, "load", lambda: (x, ids % 6, ids, groups))
    clients, dev, (mean, sd), _ = data.prepare()
    assert len(clients) == 17 and len(dev[0]) == 4
    np.testing.assert_allclose(mean, groups["train"].mean())
    np.testing.assert_allclose(sd, groups["train"].std())


def test_published_intervals_and_contrasts():
    rows = list(
        csv.DictReader((OUT / "accuracy_intervals.csv").read_text().splitlines())
    )
    summary = {
        r["method"]: float(r["accuracy"])
        for r in csv.DictReader((OUT / "summary.csv").read_text().splitlines())
        if r["target"] == "all"
    }
    fed = summary["fed"]
    expected = [
        fed,
        fed - summary["local"],
        fed - summary["central"],
        summary["int8"] - summary["fp32"],
    ]
    for (label, value, lo, hi), row, point in zip(
        bootstrap(OUT), rows, expected, strict=True
    ):
        assert label == row["contrast"] and value == pytest.approx(point)
        np.testing.assert_allclose(
            [value, lo, hi],
            [float(row[k]) for k in ("estimate", "lower_95", "upper_95")],
        )


def test_payload_and_tensor_manifest():
    lock = json.loads((OUT / "lock.json").read_text())
    info = json.loads((OUT / "deployment.json").read_text())
    size = sum(w.nbytes for w in initial(17))
    assert info["parameter_bytes"] == size
    assert info["payload_bytes"] == size * 2 * len(lock["counts"]) * lock["rounds"]
    for seed in lock["seeds"]:
        fp, quant = [
            info["exports"][f"{seed}-{kind}.tflite"] for kind in ("fp32", "int8")
        ]
        assert set(quant["tensors"]) == {"int8", "int32"}
        assert quant["bytes"] < fp["bytes"]
        assert fp["max_abs_difference"] < 1e-5


def test_synthetic_export_roundtrip():
    from har.lite import convert, run

    w = initial(17)
    x = np.random.default_rng(43).normal(size=(96, 40)).astype("f")
    ref = forward(w, x)[1]
    for integer in (False, True):
        blob = convert(w, x if integer else None)
        probs, meta = run(blob, x, integer)
        np.testing.assert_allclose(probs.sum(1), 1, atol=0.015)
        if integer:
            assert np.abs(probs - ref).mean() < 0.02
            assert meta["input"][0] > 0 and meta["output"][0] > 0
        else:
            np.testing.assert_allclose(probs, ref, atol=1e-5)

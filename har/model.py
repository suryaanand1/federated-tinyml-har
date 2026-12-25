"""Small dense network. Functional SGD keeps all clients' state explicit."""

import numpy as np


def initial(seed):
    rng = np.random.default_rng(seed)

    def layer(a, b):
        limit = np.sqrt(6 / (a + b))
        return rng.uniform(-limit, limit, (a, b)).astype("f"), np.zeros(b, "f")

    return (*layer(40, 32), *layer(32, 6))


def forward(weights, x):
    a, b, c, d = weights
    h = np.maximum(x @ a + b, 0)
    logits = h @ c + d
    e = np.exp(logits - logits.max(1, keepdims=True))
    return h, e / e.sum(1, keepdims=True)


def epoch(weights, data, lr, rng):
    x, y = data
    order = rng.permutation(len(y))
    for start in range(0, len(y), 32):
        ix = order[start : start + 32]
        batch = x[ix]
        h, delta = forward(weights, batch)
        delta[np.arange(len(ix)), y[ix]] -= 1
        delta /= len(ix)
        dh = (delta @ weights[2].T) * (h > 0)
        gradients = batch.T @ dh, dh.sum(0), h.T @ delta, delta.sum(0)
        weights = tuple(w - lr * g for w, g in zip(weights, gradients))
    return weights


def average(models, counts):
    if len(models) != len(counts) or min(counts) <= 0:
        raise ValueError("Expected a positive weight for each client")
    return tuple(
        np.average(layer, axis=0, weights=counts).astype("f")
        for layer in zip(*models, strict=True)
    )


def metrics(y, pred):
    cm = np.bincount(6 * y + pred, minlength=36).reshape(6, 6)
    f1 = 2 * cm.diagonal() / np.maximum(1, cm.sum(0) + cm.sum(1))
    return np.array([(pred == y).mean(), f1.mean()])


def score(models, x, y):
    return np.mean([metrics(y, forward(w, x)[1].argmax(1)) for w in models], axis=0)

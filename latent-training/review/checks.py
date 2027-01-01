"""Deterministic structural checks on embeddings, never model accuracy."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from feedback import Degenerate, Write, pair_gradient, span


def as_bf16(a):
    """Round finite ordinary floats to bfloat16, round-to-nearest ties-to-even."""
    u = a.astype("<f4").view("<u4")
    return ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).view("<f4").astype(float)


def rows(path):
    data = Path(path).read_bytes()
    expected = "b2460d782d56a1d306299432a21930c62a61009799ac2a8be7e76ad29596c4e8"
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("The 4 MiB slice does not match the pinned file")
    words = np.frombuffer(data, dtype="<u2").astype("<u4") << 16
    return words.view("<f4").reshape(1024, 2048).astype(float)


def softmax(a):
    z = np.exp(a - max(a))
    return z / z.sum()


def check_edge_cases():
    rng = np.random.default_rng(7)
    e = np.eye(30)[:10].copy()
    p = np.full(10, 0.1)
    h = rng.normal(size=30)
    g = np.linalg.qr(rng.normal(size=(30, 8)))[0]
    e[0] = e[1]
    # A repeated row should reduce rank, while keeping the equalities.
    w = Write.prepare(e, p, h, g)
    y = w.apply(np.ones(8))
    assert np.ptp(e @ (y - w.x)) < 1e-11
    assert np.linalg.norm(y - w.x) > 0.01
    assert np.isclose(y @ y, w.x @ w.x)
    missing = Write.prepare(e, p, h * 0.0, g)
    assert not missing.residual.any() and not missing.visible.any()
    assert np.array_equal(missing.apply(np.ones(8)), y)
    for matrix, feat, anchors in [
        (e - e.mean(0), h, g),
        (e, h, e[:8].T),
    ]:
        try:
            Write.prepare(matrix, p, feat, anchors)
        except Degenerate:
            continue
        raise AssertionError("expected abstention")
    # A change invisible to fixed rows can displace a row outside the set.
    h = np.arange(3.0, 0.0, -1)
    h2 = h + np.array([0.0, 0.0, 3.0])
    a = np.eye(3)
    assert np.allclose(softmax(a[:2] @ h), softmax(a[:2] @ h2))
    assert set(np.argsort(a @ h)[-2:]) != set(np.argsort(a @ h2)[-2:])
    # The score update is exact in expectation for a quadratic reward.
    # +/- sqrt(m) on each axis with mass 1/(2m) integrates second moments.
    # This only verifies the estimator's sign and factors for the polynomial.
    m = 8
    feat = rng.normal(size=20)
    target = rng.normal(size=m)
    mu = rng.normal(size=m)
    sigma = 0.07

    def reward(z):
        return -np.sum((target - z) ** 2)

    grad = np.mean(
        [
            pair_gradient(
                feat, eps, reward(mu + sigma * eps), reward(mu - sigma * eps), sigma
            )
            for eps in np.eye(m) * np.sqrt(m)
        ],
        axis=0,
    )
    assert np.max(np.abs(grad - 2 * np.outer(target - mu, feat))) < 1e-10


def examine(table, *, fixed=False):
    rng = np.random.default_rng(20270101)
    d = table.shape[1]
    g = np.linalg.qr(rng.normal(size=(d, 8)))[0]
    results = []
    for i in range(128):
        # Artificial states and a restricted vocabulary. No transformer run.
        h = rng.normal(size=d)
        scores = table @ h
        idx = np.argsort(-scores, kind="stable")[:10]
        e = table[idx]
        temp = [1.0, 0.2, 0.02, 0.002][i % 4]
        p = softmax(scores[idx] / temp)
        delta = e[:-1] - e[-1]
        w = Write.prepare(e, p, h, g)
        assert np.array_equal(w.apply(np.zeros(8)), w.x)
        assert np.linalg.norm(e @ w.residual) < 1e-8
        z = rng.normal(size=8)
        if fixed:
            z = np.eye(8)[0]
        y = w.apply(z)
        alt = w.apply(z, plain=True)
        neg = w.apply(-z)
        dx = y - w.x
        sx = alt - w.x
        length = np.linalg.norm
        assert length(dx) > 1e-7
        assert abs(length(dx) - length(sx)) < 1e-10
        assert abs(length(dx) - length(neg - w.x)) < 1e-10
        assert abs(length(alt) - length(w.x)) < 1e-10
        assert np.ptp(e @ dx) < 1e-10
        # If the control differs little, the extra projection has little leverage.
        y16, x16 = as_bf16(y), as_bf16(w.x)
        results.append(
            {
                "rank": span(delta).shape[1],
                "radius_frac": length(w.b) / length(w.x),
                "norm_error": abs(length(y) / length(w.x) - 1),
                "score_spread": np.ptp(e @ dx),
                "step_frac": length(dx) / length(w.x),
                "vs_plain": length(y - alt) / length(dx),
                "spread_plain": np.ptp(e @ sx),
                "bf16_spread": np.ptp(e @ (y16 - x16)),
                "bf16_norm_error": abs(length(y16) / length(x16) - 1),
                "survives_rounding": int(np.any(y16 != x16)),
            }
        )
    assert max(row["norm_error"] for row in results) < 1e-10
    return {
        key: [
            float(f"{x:.7g}")
            for x in np.quantile([r[key] for r in results], [0, 0.5, 1])
        ]
        for key in results[0]
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", help="optional verified headerless embedding slice")
    args = parser.parse_args()
    check_edge_cases()
    data = (
        rows(args.rows)
        if args.rows
        else np.random.default_rng(3).normal(size=(500, 128)) / np.sqrt(128)
    )
    print(
        json.dumps(
            {
                "slice": bool(args.rows),
                "trials": 128,
                "min_median_max": examine(data),
                "fixed_first_axis": examine(data, fixed=True),
            },
            indent=2,
        )
    )

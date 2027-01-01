"""Reference design of one offline direction using training-only derivatives.

Inputs to fit_axis are gradients at the unchanged write, expressed in common
embedding coordinates. No network, downloaded data or optimizer is used here.
"""

import numpy as np

from feedback import EPS, Degenerate, Write, project, span


def tangent(rows, gradient):
    """Drop the component in the span of the selected embedding rows."""
    e, g = (np.asarray(v, dtype=float) for v in (rows, gradient))
    if e.ndim != 2 or g.shape != (e.shape[1],) or not len(e):
        raise ValueError("invalid table or derivative")
    if not np.isfinite(e).all() or not np.isfinite(g).all():
        raise ValueError("nonfinite inputs")
    return g - project(span(e), g)


def fit_axis(tangents):
    """Leading uncentered direction. Equal unit weight per nonzero training row.

    Use the dual (n by n) problem because the model width d is much larger than
    the number n of training examples. The returned sign is only a convention.
    """
    t = np.asarray(tangents, dtype=float)
    if t.ndim != 2 or not len(t) or not t.shape[1] or not np.isfinite(t).all():
        raise ValueError("expected a nonempty, finite matrix")
    norms = np.linalg.norm(t, axis=1)
    valid = norms > EPS
    if not np.any(valid):
        raise Degenerate("no gradient in the available directions")
    u = t[valid] / norms[valid, None]
    eigvecs = np.linalg.eigh(u @ u.T)
    values, basis = eigvecs
    if len(values) > 1 and values[-1] - values[-2] <= EPS * values[-1]:
        raise Degenerate("top direction is not unique")
    v = u.T @ basis[:, -1]
    v = v / np.linalg.norm(v)
    if v[np.argmax(np.abs(v))] < 0:
        v *= -1
    return v[:, None], {
        "usable": int(valid.sum()),
        "top_fraction": float(values[-1] / len(u)),
        "relative_gap": float(1 - values[-2] / values[-1]) if len(values) > 1 else 1.0,
    }


def checks():
    rng = np.random.default_rng(20270103)
    d = 64
    g = rng.normal(size=d)
    e = rng.normal(size=(10, d))
    z = tangent(e, g)
    assert np.linalg.norm(e @ z) < 1e-10
    assert np.linalg.norm(tangent(e, z) - z) < 1e-10
    rows = np.stack([z, -z, 5 * z, np.zeros(d)])
    a, stats = fit_axis(rows)
    assert stats["usable"] == 3
    assert abs(stats["top_fraction"] - 1) < 1e-10
    assert abs(abs(a[:, 0] @ z) / np.linalg.norm(z) - 1) < 1e-10
    # Differentiate the norm-preserving family along its scalar coordinate.
    h = rng.normal(size=d)
    p = np.full(len(e), 1 / len(e))
    w = Write.prepare(e, p, h, a)
    eps = 1e-6
    observed = g @ (w.apply([eps]) - w.apply([-eps])) / (2 * eps)
    expected = 0.5 * np.linalg.norm(w.b) * (g @ w.silent_axes[:, 0])
    assert np.isclose(observed, expected, atol=1e-8, rtol=1e-8)
    assert np.allclose(w.silent_axes, a)
    # Verify the dual fit against SVD with unrelated training rows.
    t = rng.normal(size=(32, d))
    a, stats = fit_axis(t)
    u = t / np.linalg.norm(t, axis=1, keepdims=True)
    _, s, r = np.linalg.svd(u, full_matrices=False)
    assert np.isclose(abs(a[:, 0] @ r[0]), 1)
    assert np.isclose(stats["top_fraction"], s[0] ** 2 / 32)
    for bad in (np.zeros_like(t), np.eye(3, d)):
        try:
            fit_axis(bad)
        except Degenerate:
            continue
        raise AssertionError("expected an explicit stop")
    print("Tangent, sign, derivative, SVD, zero and tie checks passed.")
    print(
        "Isotropic RMS fraction at 2048 dimensions and row rank 10:",
        1 / np.sqrt(2048 - 10),
    )


if __name__ == "__main__":
    checks()

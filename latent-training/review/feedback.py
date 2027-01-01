"""Small NumPy reference for one feedback write. No network or checkpoint loading.

All vectors are columns in the technical review. A [k,d] array holds the k rows
selected *upstream*. Use the given baseline weights, never a second softmax.
"""

from dataclasses import dataclass

import numpy as np

EPS = 1e-10


class Degenerate(ValueError):
    """The caller should keep the original write and count this example."""


def span(rows):
    """Orthonormal basis for the row space, retaining nonzero singular values."""
    _, s, right = np.linalg.svd(rows, full_matrices=False)
    return right[s > EPS * s.max()].T


def project(q, vec):
    return q @ (q.T @ vec)


def frame(q, anchors):
    """Polar factor of the part of the fixed anchors perpendicular to q."""
    tmp = anchors - project(q, anchors)
    left, s, right = np.linalg.svd(tmp, full_matrices=False)
    if len(s) < anchors.shape[1] or s.min() < EPS:
        raise Degenerate("missing a direction")
    return left @ right


def feature(h):
    """Keep zero blocks missing. Their contents cannot affect action eligibility."""
    n = np.linalg.norm(h)
    if n < EPS:
        return np.zeros_like(h)
    return h * (np.sqrt(h.size) / n)


@dataclass
class Write:
    x: np.ndarray
    b: np.ndarray
    visible: np.ndarray
    residual: np.ndarray
    silent_axes: np.ndarray
    plain_axes: np.ndarray

    @classmethod
    def prepare(cls, rows, weights, h, anchors):
        e, p, h, g = [np.asarray(a, dtype=float) for a in (rows, weights, h, anchors)]
        if e.ndim != 2 or len(e) < 2 or g.ndim != 2:
            raise ValueError("invalid matrix")
        k, d = e.shape
        if p.shape != (k,) or h.shape != (d,) or g.shape[0] != d or not g.shape[1]:
            raise ValueError("shape mismatch")
        if not all(np.all(np.isfinite(a)) for a in (e, p, h, g)):
            raise ValueError("non-finite inputs")
        if np.any(p < 0) or abs(p.sum() - 1) > 1e-6:
            raise ValueError("need normalized probabilities")
        p = p / p.sum()
        x = p @ e
        q = span(e[:-1] - e[-1])
        r = span(e)
        b = x - project(q, x)
        if np.linalg.norm(b) <= EPS * max(1.0, np.linalg.norm(x)):
            raise Degenerate("no room at this norm")
        return cls(
            x,
            b,
            feature(project(q, h)),
            feature(h - project(r, h)),
            frame(r, g),
            frame((x / np.linalg.norm(x))[:, None], g),
        )

    def apply(self, z, *, radius=0.25, plain=False):
        """Norm-matched intervention. Set plain=True for the simpler rival."""
        z = np.asarray(z, dtype=float)
        if z.shape != (self.silent_axes.shape[1],) or not np.isfinite(z).all():
            raise ValueError("invalid action")
        if not 0 < radius <= 1:
            raise ValueError("radius must be in (0,1]")
        if not np.any(z):
            return self.x.copy()
        t = radius * z / np.hypot(1.0, np.linalg.norm(z))
        t2 = t @ t
        r = np.linalg.norm(self.b)
        if plain:
            # Same norm and distance from x for the same z. No division by ||t||.
            ratio = r**2 / (self.x @ self.x)
            scale = 2 * r * np.sqrt(1 + (1 - ratio) * t2) / (1 + t2)
            return (1 - 2 * ratio * t2 / (1 + t2)) * self.x + scale * (
                self.plain_axes @ t
            )
        return self.x + 2 * (r * (self.silent_axes @ t) - t2 * self.b) / (1 + t2)


def pair_gradient(features, epsilon, reward_plus, reward_minus, sigma):
    """Ascent estimate for a linear Gaussian mean. One question, one pair.

    The reward may include downstream randomness with the correct marginal law
    for each arm. The feature and the environment are frozen during the pair.
    """
    if sigma <= 0 or not np.isfinite(sigma):
        raise ValueError("need positive finite noise")
    return np.outer(epsilon, features) * ((reward_plus - reward_minus) / (2 * sigma))

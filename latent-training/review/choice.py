"""Analysis reference for a frozen three-action menu. No data collection.

Use row order [unchanged, positive edit, negative edit]. Columns in the supplied
feature matrices may only depend on the shared prefix before the edit.
"""

import numpy as np


def valid_scores(a):
    a = np.asarray(a, dtype=float)
    if a.ndim != 2 or a.shape[1] != 3 or not len(a):
        raise ValueError("one triple per question")
    if not np.isfinite(a).all() or (a < 0).any() or (a > 1).any():
        raise ValueError("scores must be probabilities or binary rewards")
    return a


def summary(a, action):
    """Outcomes can be an exact probability or a deterministic 0/1 score."""
    a = valid_scores(a)
    action = np.asarray(action)
    if (
        action.shape != (len(a),)
        or action.dtype.kind not in "iu"
        or (action < 0).any()
        or (action > 2).any()
    ):
        raise ValueError("invalid decisions")
    selected = a[np.arange(len(a)), action]
    best = a.max(axis=1)
    before = a[:, 0]
    return {
        "unchanged": float(before.mean()),
        "chosen": float(selected.mean()),
        "best_with_labels": float(best.mean()),
        "upper_bound_on_gain": float((best - before).mean()),
        "gain": float((selected - before).mean()),
        "helped": int((selected > before).sum()),
        "hurt": int((selected < before).sum()),
    }


def linear_kernel(block):
    """Cosine Gram matrix. Missing or zero blocks give zero rows and columns."""
    x = np.asarray(block, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("expected finite 2D block")
    length = np.linalg.norm(x, axis=1, keepdims=True)
    x = np.divide(x, length, out=np.zeros_like(x), where=length > 1e-10)
    return x @ x.T


def choose(kernel, scores, fold, ridge=1.0, *, eligible=None):
    """Predict unobserved branch gains using only other folds' observed outcomes.

    The question set, folds, regularization and kernel recipe must be fixed in
    advance. This estimates a deployable policy on held-out rows. It does not
    estimate a new policy's value at actions missing from the menu.
    """
    y = valid_scores(scores)
    k = np.asarray(kernel, dtype=float)
    fold = np.asarray(fold)
    if (
        fold.shape != (len(y),)
        or fold.dtype.kind not in "iu"
        or len(np.unique(fold)) < 2
    ):
        raise ValueError("need at least two folds")
    if (
        k.shape != (len(y), len(y))
        or not np.isfinite(k).all()
        or not np.allclose(k, k.T)
    ):
        raise ValueError("invalid matrix")
    if ridge <= 0 or not np.isfinite(ridge):
        raise ValueError("invalid ridge penalty")
    if eligible is None:
        eligible = np.ones(len(y), dtype=bool)
    eligible = np.asarray(eligible)
    if eligible.dtype.kind != "b" or eligible.shape != (len(y),):
        raise ValueError("expected one boolean per question")
    action = np.zeros(len(y), dtype=int)
    for f in np.unique(fold):
        train = np.flatnonzero(fold != f)
        test = np.flatnonzero(fold == f)
        dy = y[train, 1:] - y[train, :1]
        # Constant kernel supplies a regularized intercept shared by all comparisons.
        alpha = np.linalg.solve(
            1 + k[np.ix_(train, train)] + ridge * np.eye(len(train)), dy
        )
        values = (1 + k[np.ix_(test, train)]) @ alpha
        action[test] = np.column_stack((np.zeros(len(test)), values)).argmax(axis=1)
    action[~eligible] = 0
    return action


def checks():
    # Artificial bookkeeping fixture only. No model data.
    y = np.array([[1, 0, 1], [0, 1, 0], [0, 0, 1], [1, 0, 0]])
    out = summary(y, [1, 1, 2, 0])
    assert out["upper_bound_on_gain"] == 0.5
    assert out["helped"] == 2 and out["hurt"] == 1 and out["gain"] == 0.25
    f = np.array([0, 0, 1, 1])
    k = linear_kernel([[1, 2], [1, -1], [2, 1], [0.5, -1]])
    base = choose(k, y, f)
    assert np.array_equal(linear_kernel([[0, 0], [1, 0]]), np.diag([0, 1]))
    assert np.array_equal(
        choose(k, y, f, eligible=np.zeros(4, dtype=bool)), np.zeros(4)
    )
    assert np.array_equal(choose(k, np.ones_like(y), f), np.zeros(4))
    for j in [0, 1]:
        changed = y.copy()
        changed[f == j] = 1 - changed[f == j]
        assert np.array_equal(choose(k, changed, f)[f == j], base[f == j])
    print("Four synthetic rows. Ceiling, accounting, ties and fold isolation passed.")


if __name__ == "__main__":
    checks()

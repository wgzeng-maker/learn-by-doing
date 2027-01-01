"""Compute the D08 development decision from locked arrays, without inference.

Rows follow pilot.json in fold order, then the listed order within each fold.
Columns of q and y are [original, positive edit, negative edit]. Predictors
see only pre-edit features. Caller verifies the provenance of the inputs.
"""

import numpy as np

from choice import choose, linear_kernel, summary, valid_scores


def evaluate(q, y, short, residual, eligible, fold):
    """Prespecified opportunity and selection screens only, never significance."""
    q, y = valid_scores(q), valid_scores(y)
    if q.shape != (92, 3) or y.shape != q.shape or not np.isin(y, [0, 1]).all():
        raise ValueError(
            "need the 92 aligned development rows and binary greedy outcomes"
        )
    eligible, fold = np.asarray(eligible), np.asarray(fold)
    if eligible.shape != (92,) or eligible.dtype.kind != "b":
        raise ValueError("need a pre-edit eligibility flag for each row")
    if not np.array_equal(fold, np.repeat(np.arange(4), 23)):
        raise ValueError("expected four blocks in pilot order")
    if any(np.any(np.ptp(table[~eligible], axis=1)) for table in (y, q)):
        raise ValueError("all three actions must coincide for a skipped question")
    # The two action columns are counterfactuals. The ceiling uses the labels,
    # and is never a feature or an estimate of the advance chooser's accuracy.
    fixes = int(np.sum(y.max(axis=1) - y[:, 0]))
    report = {
        "recoverable": fixes,
        "probability_ceiling_gain": float(np.mean(q.max(axis=1) - q[:, 0])),
    }
    if fixes < 5:
        return {**report, "decision": "stop at opportunity"}
    if len(short) != 4:
        raise ValueError("four pre-edit blocks required for the shortlist")
    k0 = np.mean([linear_kernel(b) for b in short], axis=0)
    kr = linear_kernel(residual)
    if k0.shape != (92, 92) or kr.shape != k0.shape:
        raise ValueError("wrong number of feature rows")
    selected = {
        "unchanged": np.zeros(len(y), dtype=int),
        "shortlist": choose(k0, q, fold, eligible=eligible),
        "with_residual": choose((k0 + kr) / 2, q, fold, eligible=eligible),
    }
    # All comparisons use the same out-of-fold actions for q and for y.
    scores = {}
    idx = np.arange(len(y))
    for name, act in selected.items():
        scores[name] = {
            "accuracy": summary(y, act),
            "probability": summary(q, act),
            "choices": np.bincount(act, minlength=3).tolist(),
        }
    our = selected["with_residual"]
    wins = {}
    for name in ("unchanged", "shortlist"):
        rival = selected[name]
        dy = y[idx, our] - y[idx, rival]
        dq = q[idx, our] - q[idx, rival]
        wins[name] = {
            "net": int(dy.sum()),
            "q_gain": float(dq.mean()),
            "fixed": int((dy > 0).sum()),
            "broke": int((dy < 0).sum()),
            "per_fold_net": [int(dy[fold == f].sum()) for f in range(4)],
        }
    ok = all(w["net"] >= 5 and w["q_gain"] > 0 for w in wins.values())
    ok &= sum(m > 0 for m in wins["shortlist"]["per_fold_net"]) >= 3
    return {
        **report,
        "decision": "review simpler controls" if ok else "stop at selection",
        "outcomes": scores,
        "vs": wins,
    }


def checks():
    # Constructed cases exercise all three outcomes. They say nothing about
    # signal in a checkpoint. Alternating signs are deliberately informative.
    f = np.repeat(np.arange(4), 23)
    fixed = [np.ones((92, 1)) for _ in range(4)]
    z = np.where(np.arange(92) % 2 == 0, 1, -1)[:, None]
    keep = np.ones(92, dtype=bool)
    y = np.zeros((92, 3))
    y[np.arange(92), np.where(z[:, 0] > 0, 1, 2)] = 1
    q = 0.1 + 0.8 * y
    assert evaluate(q, y, fixed, z, keep, f)["decision"] == "review simpler controls"
    assert (
        evaluate(q, y, fixed, np.ones_like(z), keep, f)["decision"]
        == "stop at selection"
    )
    # Exactly four theoretical saves must stop. Five opens only the next gate.
    for n in (4, 5):
        cases = y.copy()
        cases[n:] = 0
        out = evaluate(0.1 + 0.8 * cases, cases, fixed, z, keep, f)
        assert out["recoverable"] == n
        assert (out["decision"] == "stop at opportunity") == (n == 4)
    keep[0] = False
    try:
        evaluate(q, y, fixed, z, keep, f)
    except ValueError:
        pass
    else:
        raise AssertionError("inconsistent abstention must fail")
    print("Constructed cases passed. No checkpoint scores.")


if __name__ == "__main__":
    checks()

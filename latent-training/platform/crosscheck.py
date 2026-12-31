"""Independent checks against the source file. No model, no inference, no scorer imports."""

import argparse
import csv
import json
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from math import comb, isclose
from pathlib import Path
from random import Random
from statistics import fmean

DATA_SHA = "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465"


def verify_screen(path, data=None):
    """Verify the primary screen without importing any model or scoring code."""
    prior = json.loads((path / "summary.json").read_text())
    with (path / "answers.csv").open() as f:
        rows = list(csv.DictReader(f))
    indices = Random(1729).sample(range(7473), 100)
    pos = {i: j for j, i in enumerate(indices)}
    assert len(rows) == 200
    scores = {}
    gold = {}
    counts = Counter()
    for row in rows:
        i = int(row["index"])
        mode = row["mode"]
        assert mode in ("on", "off") and (i, mode) not in scores
        assert i in pos and row["batch"] == f"{(pos[i] // 16) * 16:03d}-{mode}"
        ref = int(row["gold"])
        assert gold.setdefault(i, ref) == ref
        if data:
            expected = int(
                data[i]["answer"].rsplit("#### ", 1)[1].strip().replace(",", "")
            )
            assert ref == expected
        n = int(row["generated"])
        finished = row["stop"] == "eos"
        assert 1 <= n <= 2048 and (finished or (row["stop"] == "cap" and n == 2048))
        valid = bool(row["prediction"])
        assert valid == (row["format"] in {"box", "bare"})
        assert not valid or finished
        if valid:
            pred = Decimal(row["prediction"])
            assert pred.is_finite()
        correct = bool(valid and pred == ref)
        scores[i, mode] = correct
        assert correct == int(row["correct"])
        for field, flag in dict(
            correct=correct,
            valid=valid,
            capped=not finished,
            within_512=n <= 512 and correct,
            boxed_correct=row["format"] == "box" and correct,
            completed_512=n <= 512 and finished,
            total_generated=n,
        ).items():
            counts[mode, field] += int(flag)
    for (mode, k), v in counts.items():
        assert prior[mode][k] == v
    pairs = Counter((scores[i, "on"], scores[i, "off"]) for i in indices)
    expected = {
        "both": pairs[True, True],
        "on_only": pairs[True, False],
        "off_only": pairs[False, True],
        "neither": pairs[False, False],
    }
    assert all(prior["paired"][k] == v for k, v in expected.items())
    k, n = expected["on_only"], expected["on_only"] + expected["off_only"]
    # Independent exact calculation by probability ordering of the conditional table.
    numerator = sum(comb(n, j) for j in range(n + 1) if comb(n, j) <= comb(n, k))
    prob = float(Fraction(numerator, 2**n))
    assert prob == prior["paired"]["exact_p"]
    assert prior["paired"]["delta_pp"] == 2 * k - n
    return dict(**expected, p=prob, delta_pp=2 * k - n)


def verify_teacher(path):
    d = json.loads((path / "teacher.json").read_text())
    rows = d["rows"]
    ids = set(Random(1729).sample(range(7473), 100))
    assert len(rows) == len(set(r["index"] for r in rows)) == 100
    assert ids.isdisjoint(r["index"] for r in rows)
    delta = fmean(r["none"]["nll"] for r in rows) - fmean(
        r["earlier"]["nll"] for r in rows
    )
    stats = d["summary"]
    assert isclose(stats["primary"]["reduction_nats"], delta, abs_tol=1e-12)
    for name in ("all_rows", "without_literal"):
        subset = (
            rows
            if name == "all_rows"
            else [
                r for r in rows if not (r["visible_question"] or r["visible_earlier"])
            ]
        )
        assert len(subset) == stats[name]["n"]
        for arm in ("none", "earlier", "full"):
            assert sum(r[arm]["exact"] for r in subset) == stats[name][arm]["exact"]
            assert (
                sum(r[arm]["first_top"] for r in subset)
                == stats[name][arm]["first_top"]
            )
            assert isclose(
                fmean(r[arm]["first_nll"] for r in subset),
                stats[name][arm]["first_nll"],
                abs_tol=1e-12,
            )
            assert isclose(
                fmean(r[arm]["nll"] for r in subset),
                stats[name][arm]["mean_nll"],
                abs_tol=1e-12,
            )
    differences = [r["none"]["nll"] - r["earlier"]["nll"] for r in rows]
    corrected = sum(
        r["earlier"]["first_top"] and not r["none"]["first_top"] for r in rows
    )
    broken = sum(r["none"]["first_top"] and not r["earlier"]["first_top"] for r in rows)
    n = corrected + broken
    p = min(1, 2 * sum(comb(n, k) for k in range(min(corrected, broken) + 1)) / 2**n)
    return dict(
        reduction_nats=delta,
        worse=sum(d < 0 for d in differences),
        first_improved=corrected,
        first_harmed=broken,
        first_exact_p=p,
    )


def verify_gradients(path):
    out = {}
    for name, slots in [("unscaled", 6), ("double", 6), ("matched", 6), ("short", 2)]:
        d = json.loads((path / (name + ".json")).read_text())
        assert d.get("slots", 6) == slots
        assert len(d["rows"]) == (1 if name == "double" else 3)
        passed = 0
        for j, r in enumerate(d["rows"]):
            assert r["index"] == j
            assert len(r["slot_grad_error"]) == slots == len(r["student"]["slot_grads"])
            assert all(0 < g < float("inf") for g in r["student"]["slot_grads"])
            assert len(r["parameter_grad_error"]) == 4
            good = (
                max(
                    r["slot_grad_error"]
                    + r["parameter_grad_error"]
                    + [r["student_logit_error"]]
                )
                <= 0.005
            )
            assert good == r["match_pass"]
            assert r["teacher"]["future_prefix_error"] <= 0.005
            assert (
                r["student"]["layer_count"] == 29
                and r["student"]["embedding_term"] == 0
            )
            passed += int(good)
            if name == "unscaled":
                assert r["curriculum"]["loss"] == r["detached"]["loss"]
                assert (
                    r["detached"]["source_absent"]
                    and not r["curriculum"]["source_absent"]
                )
                assert (
                    r["curriculum"]["targets"]
                    == r["detached"]["targets"]
                    == r["pause"]["targets"]
                )
                assert max(r["feedback_grad_error"], r["feedback_logit_error"]) <= 0.005
        out[name] = passed
    return out


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable checks")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, help="Pinned, local train.jsonl")
    p.add_argument("--path", type=Path, default=Path(__file__).parent)
    p.add_argument("--only", choices=("teacher", "gradients", "screen"))
    args = p.parse_args()
    rows = None
    if args.data:
        raw = args.data.read_bytes()
        assert sha256(raw).hexdigest() == DATA_SHA
        rows = [json.loads(line) for line in raw.splitlines()]
        assert len(rows) == 7473
    if args.only in (None, "gradients"):
        print("Gradient checks", verify_gradients(args.path))
    if args.only in (None, "teacher"):
        print("Teacher comparison", verify_teacher(args.path))
    if args.only in (None, "screen"):
        print("Text modes", verify_screen(args.path, rows))

"""Recompute sensitivity ratios from scalar derivatives alone. No model."""

import json
from math import isclose, sqrt
from pathlib import Path
from statistics import median


def summary(rows):
    base = json.loads(Path(__file__).with_name("transition_check.json").read_text())[
        "rows"
    ]
    assert len(rows) == len(base) == 5
    for prior, r in zip(base, rows, strict=True):
        assert prior["index"] == r["index"] and r["passed"]
        assert r["max_score_delta"] < 0.01 and r["summed_relative_error"] < 0.00001
        assert r["baseline_norm_error"] < 0.005
        assert (
            -1 <= r["slot_cosine"] <= 1
            and r["marker_rms"] > 0
            and min(r["slot_rms"]) > 0
        )
        # Norm of two vector contributions by the law of cosines.
        for scales, key in [
            ([1.0, 1.0], "shared_norm"),
            (r["slot_rms"], "scaled_shared_norm"),
        ]:
            a, b = [s * v for s, v in zip(scales, r["slot_norms"], strict=True)]
            assert isclose(
                sqrt(a**2 + b**2 + 2 * a * b * r["slot_cosine"]),
                r[key],
                rel_tol=0.00001,
            )
        assert isclose(
            r["marker_rms"] * r["opening_norm"],
            r["scaled_opening_norm"],
            rel_tol=0.00001,
        )
    for key, seq in [
        ("marker RMS", [r["marker_rms"] for r in rows]),
        ("feedback RMS", [v for r in rows for v in r["slot_rms"]]),
        (
            "opening divided by shared",
            [r["opening_norm"] / r["shared_norm"] for r in rows],
        ),
        (
            "relative scale ratio",
            [r["scaled_opening_norm"] / r["scaled_shared_norm"] for r in rows],
        ),
    ]:
        print(key, "min/median/max", *(round(f(seq), 5) for f in [min, median, max]))


if __name__ == "__main__":
    summary(
        json.loads(Path(__file__).with_name("signature_check.json").read_text())["rows"]
    )

"""Recalculate training and timing projections from saved per-example values."""

import json
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean, median

HERE = Path(__file__).parent


def read(file):
    return json.loads((HERE / file).read_text())


def general():
    data = read("costs.json")
    rows = data["examples"]
    screen = set(read("transition.json")["split"]["wiring"])
    for key in ["equations", "teacher", "balance"]:
        screen.update(q["index"] for q in read(key + ".json")["rows"])
    assert len(rows) == 10 and len({row["index"] for row in rows}) == 10
    assert [row["warmup"] for row in rows] == [True] + [False] * 9
    assert not set(row["index"] for row in rows) & screen
    for row in rows:
        x = row["seconds"]
        assert isclose(x["student"] + x["teacher"], x["distill"])
    for k in [
        "direct",
        "written",
        "pause",
        "omit",
        "feedback",
        "teacher",
        "student",
        "distill",
    ]:
        xs = [r["seconds"][k] for r in rows[1:]]
        assert all(isfinite(x) and x > 0 for x in xs)
        for stat, f in [
            ("mean", fmean),
            ("median", median),
            ("min", min),
            ("max", max),
        ]:
            assert isclose(f(xs), data["stats"][k][stat])
        print(k, "median", round(median(xs), 2), "mean", round(fmean(xs), 2))
    print(
        "Long-form check",
        data["seconds"],
        "seconds",
        round(data["peak_rss_kib"] / 2**20, 2),
        "GiB",
    )


def plans():
    data = read("recipe-costs.json")
    rows = data["records"]
    assert len(rows) == 5
    assert [r["index"] for r in rows] == read("transition.json")["split"]["wiring"]
    assert [r["warmup"] for r in rows] == [True, False, False, False, False]
    for name, epochs, mix in [("shortest", 2, 1), ("repeat", 3, 2)]:
        # Start with one shared written model, then four matching branches.
        totals = []
        for r in rows[1:]:
            t = r["training"]
            e = r["evaluation"]
            common = epochs * (128 * t["written"] + 32 * e["written"])
            four = 0.0
            for arm in ["written", "feedback", "pause", "omit"]:
                four += mix * (64 * t["written"] + 64 * t[arm] + 32 * e[arm])
                four += 128 * t[arm] + 128 * e[arm]
            totals.append((common + four) / 3600)
        hrs = fmean(totals)
        assert isclose(hrs, data["projections"][name]["total_h"])
        print(
            name,
            "CPU hours",
            round(hrs, 2),
            "single-example extrapolations",
            round(min(totals), 2),
            round(max(totals), 2),
        )
        print(
            "Hypothetical fivefold speedup, hours and dollars at 0.89/h or 2.19/h",
            *[round(hrs / 5 * x, 2) for x in (1, 0.89, 2.19)],
        )
    print(
        "Compact check",
        data["seconds"],
        "seconds",
        round(data["peak_rss_kib"] / 2**20, 2),
        "GiB",
    )


if __name__ == "__main__":
    general()
    plans()

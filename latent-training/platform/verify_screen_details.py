"""Audit secondary p-values and rescoring of the initial numeric comparison."""

import csv
import json
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from math import comb
from pathlib import Path
from statistics import median


def verify(root):
    with (root / "answers.csv").open() as f:
        raw = list(csv.DictReader(f))
    assert len(raw) == 200
    paired = {(int(r["index"]), r["mode"]): r for r in raw}
    ids = sorted({i for i, m in paired})
    assert len(ids) == 100 and len(paired) == 200

    def read(name):
        return json.loads((root / (name + ".json")).read_text())

    data = read("sensitivity")
    summary = read("summary")
    flags = Counter()
    for m in ("on", "off"):
        rows = [paired[i, m] for i in ids]
        assert summary[m]["median_generated"] == median(
            int(r["generated"]) for r in rows
        )
        d = data["diagnostics"][m]
        assert d["capped"] == sum(r["stop"] == "cap" for r in rows)
        assert d["closed_marker_by_cap"] == sum(
            r["stop"] == "cap" and int(r["close"]) > 0 for r in rows
        )
        assert d["invalid_after_stop"] == sum(
            r["stop"] == "eos" and not r["prediction"] for r in rows
        )
        for r in rows:
            if not r["prediction"]:
                continue
            x = Decimal(r["prediction"])
            if x == int(r["gold"]):
                old = str(x.normalize().to_integral())
                if old != r["gold"]:
                    assert "E+" in old
                    flags[m] += 1
    print("Reconstructed preliminary formatting mismatches", dict(flags))
    for name, cap, require_box in [
        ("primary", 2048, False),
        ("boxed_only", 2048, True),
        ("complete_by_512", 512, False),
    ]:
        published = data["analyses"][name]
        scores = {}
        for m in ("on", "off"):
            vals = []
            n_ok = n_valid = consumed = 0
            for i in ids:
                r = paired[i, m]
                completed = r["stop"] == "eos" and int(r["generated"]) <= cap
                n_ok += completed
                consumed += min(int(r["generated"]), cap)
                valid = bool(
                    completed
                    and r["prediction"]
                    and (not require_box or r["format"] == "box")
                )
                n_valid += valid
                vals.append(int(valid and Decimal(r["prediction"]) == int(r["gold"])))
            assert published[m] == dict(
                finished=n_ok, valid=n_valid, tokens=consumed, correct=sum(vals)
            )
            scores[m] = vals
        diffs = [x - y for x, y in zip(scores["on"], scores["off"], strict=True)]
        w, l = diffs.count(1), diffs.count(-1)
        n = w + l
        p = Fraction(
            sum(comb(n, k) for k in range(n + 1) if comb(n, k) <= comb(n, w)), 2**n
        )
        s = published["paired"]
        assert s["exact_p"] == float(p) and s["delta_pp"] == sum(diffs)
        assert s["on_only"] == w and s["off_only"] == l
        # Exact empirical bootstrap distribution of the mean for 100 question
        # pairs. Compare analytic quantiles with the seeded Monte Carlo report.
        dist = Counter({0: 1})
        bins = Counter(diffs)
        for _ in range(len(diffs)):
            nxt = Counter()
            for x, ct in dist.items():
                for y, num in bins.items():
                    nxt[x + y] += ct * num
            dist = nxt
        mass = sum(dist.values())

        def quantile(k):
            total = 0
            for x in sorted(dist):
                total += dist[x]
                if total * 1000 >= mass * k:
                    return x

        exact = [quantile(k) for k in [25, 975]]
        assert all(
            abs(x - y) <= 1 for x, y in zip(exact, s["interval_pp"], strict=True)
        )
        print(
            name,
            "signed gain",
            w - l,
            "paired p",
            float(p),
            "exact empirical 95% quantiles",
            exact,
        )


if __name__ == "__main__":
    verify(Path(__file__).parent)

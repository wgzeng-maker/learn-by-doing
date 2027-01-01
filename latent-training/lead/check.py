"""Recompute the leadership cases from the saved response records and paper rows."""

import csv
import json
from collections import Counter
from decimal import Decimal
from math import comb, isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify_deadlines():
    platform = ROOT / "platform"
    with (platform / "answers.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by_pair = {(int(r["index"]), r["mode"]): r for r in rows}
    keys = sorted({index for index, mode in by_pair})
    assert len(rows) == len(by_pair) == 200 and len(keys) == 100
    cases = {
        (5355, "off"): ("40", "40", 141),
        (5355, "on"): ("40", "40", 684),
        (4710, "off"): ("1400", "1400", 138),
        (4710, "on"): ("1400", "1000", 1545),
    }
    for pair, (gold, prediction, length) in cases.items():
        row = by_pair[pair]
        assert (row["gold"], row["prediction"], int(row["generated"])) == (
            gold,
            prediction,
            length,
        )
        assert row["stop"] == "eos"
    totals = Counter()
    for r in rows:
        totals[r["mode"]] += int(r["generated"])
    assert totals == {"on": 118634, "off": 20502}
    assert round(totals["on"] / totals["off"], 2) == 5.79
    analyses = json.loads((platform / "sensitivity.json").read_text())["analyses"]
    for deadline, name, completed, cells, interval in (
        (512, "complete_by_512", (6, 98), (5, 1, 49, 45), [-58, -38]),
        (2048, "primary", (84, 99), (46, 28, 8, 18), [9, 31]),
    ):
        results = Counter()
        done = Counter()
        for index in keys:
            pair = []
            for mode in ("on", "off"):
                r = by_pair[index, mode]
                success = r["stop"] == "eos" and int(r["generated"]) <= deadline
                done[mode] += int(success)
                correct = r["prediction"] != "" and Decimal(r["prediction"]) == int(
                    r["gold"]
                )
                pair.append(int(success and correct))
            results[tuple(pair)] += 1
        assert (done["on"], done["off"]) == completed
        assert tuple(results[k] for k in ((1, 1), (1, 0), (0, 1), (0, 0))) == cells
        both, wins, losses, _ = cells
        n = wins + losses
        p = min(1, 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)
        saved = analyses[name]["paired"]
        assert saved["interval_pp"] == interval
        assert isclose(saved["exact_p"], p, rel_tol=1e-12, abs_tol=0)
        print(deadline, "correct on/off", both + wins, both + losses, "paired p", p)


def verify_paper_arithmetic():
    # Displayed means, transcribed from the linked paper tables. No raw predictions.
    def check(row, expected):
        a, b, c = (Decimal(str(x)) for x in row)
        gaps = (b - a, b - c)
        assert gaps == tuple(map(Decimal, expected)), (gaps, expected)

    check((6.67, 26.56, 16.61), ("19.89", "9.95"))
    check((1651, 2548, 7500), ("897", "-4952"))
    check((75.9, 97.0, 96.6), ("21.1", "0.4"))
    check((16.4, 34.1, 24.1), ("17.7", "10.0"))
    co_start, co_final = 41.7, 45.5
    atp_start, atp_final = 45.8, 47.7
    assert co_final - co_start > atp_final - atp_start and co_final < atp_final
    print("Paper differences checked against transcribed means.")


if __name__ == "__main__":
    verify_deadlines()
    verify_paper_arithmetic()

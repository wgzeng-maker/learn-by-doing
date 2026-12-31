"""Check the proposed split against original rows without importing its constructor."""

import argparse
import json
import re
import unicodedata
from decimal import Decimal
from hashlib import sha256
from itertools import combinations
from math import isfinite
from pathlib import Path
from random import Random

DATA_SHA = "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465"


def operation(s):
    m = re.fullmatch(
        r"\s*([1-9]\d*)\s*([-+*/])\s*([1-9]\d*)\s*=\s*([1-9]\d*)(?:\.0+)?\s*", s
    )
    assert m, s
    a, b, c = map(int, m.group(1, 3, 4))
    op = m[2]
    if op in {"/", "-"}:
        a, c = c, a
    assert c == (a * b if op in {"*", "/"} else a + b)
    return op in {"*", "/"}, tuple(sorted((a, b))), c


def ngrams(s):
    s = unicodedata.normalize("NFKC", s).casefold()
    a = re.findall(r"[^\W_]+", re.sub(r"\d+(?:[,.]\d+)*", " num ", s))
    return set(zip(a, a[1:], a[2:]))


def verify(root, file):
    def read(name):
        return json.loads((root / (name + ".json")).read_text())

    assert sha256(file.read_bytes()).hexdigest() == DATA_SHA
    rows = [json.loads(line) for line in file.read_text().splitlines()]
    split = read("transition")["split"]
    p = split["proposed"]
    assert {k: len(v) for k, v in p.items()} == {
        "practice": 128,
        "readiness": 32,
        "comparison": 128,
    }
    ids = p["practice"] + p["readiness"] + p["comparison"]
    assert len(ids) == len(set(ids))
    dev = set(Random(1729).sample(range(7473), 100))
    blocked = dev.copy()
    for group in ("teacher", "equations", "balance"):
        blocked.update(row["index"] for row in read(group)["rows"])
    if (root / "costs.json").is_file():
        blocked.update(row["index"] for row in read("costs")["examples"])
    assert not set(ids).intersection(blocked.union(split["wiring"]))
    assert len(split["wiring"]) == len(set(split["wiring"])) == 5
    assert not set(split["wiring"]).intersection(blocked)
    grams = {i: ngrams(rows[i]["question"]) for i in set(ids) | dev}
    facts = set()
    for i in ids:
        lines = [line for line in rows[i]["answer"].splitlines() if line]
        assert len(lines) == 3 and lines[2].startswith("#### ")
        tags = [re.findall(r"<<(.*?)>>", line) for line in lines[:2]]
        assert [len(tag) for tag in tags] == [1, 1]
        x, y = tags[0][0], tags[1][0]
        v = int(Decimal(x.split("=")[1]))
        result = int(lines[2].split("#### ")[1].replace(",", ""))
        assert v > 1 and result == int(Decimal(y.split("=")[1])) and v != result
        assert int(re.match(r"\s*(\d+)", y)[1]) == v
        for equation in [x, y]:
            key = operation(equation)
            assert key not in facts
            facts.add(key)
    for i, j in combinations(grams, 2):
        if i in dev and j in dev:
            continue
        assert 5 * len(grams[i] & grams[j]) < len(grams[i] | grams[j])
    print(
        f"Verified {len(ids)} rows, {len(facts)} distinct arithmetic facts and wording checks."
    )
    if (root / "transition_check.json").exists():
        reports = read("transition_check")["rows"]
        assert [r["index"] for r in reports] == split["wiring"]
        for row in reports:
            a = row["arms"]
            assert set(a) == {"written", "feedback", "pause", "omit"}
            assert (
                a["written"]["targets"]
                > a["pause"]["targets"]
                == a["omit"]["targets"]
                == a["feedback"]["targets"]
                > 0
            )
            assert all(
                q["top_choice_agrees"]
                and 0 <= q["first_max_logit_delta"] < 0.01
                and isfinite(q["adapter_norm"])
                and q["adapter_norm"] > 0
                for q in a.values()
            )
            assert 0 <= a["feedback"]["adapter_relative_error"] < 0.005
            for v in ["first_operand_slot_norms", "first_digit_slot_norms"]:
                values = a["feedback"][v]
                assert len(values) == 2 and all(isfinite(x) and x > 0 for x in values)
        print("Verified gradient checks on the five separate development examples.")


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("train_file", type=Path)
    args = arg.parse_args()
    verify(Path(__file__).parent, args.train_file)

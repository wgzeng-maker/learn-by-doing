"""Independent recheck of the proposed Stage 2 split using the raw training file."""

import argparse
import json
import re
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path

from verify_transition import DATA_SHA, ngrams, operation


def verify(file):
    here = Path(__file__).parent

    def read(name):
        return json.loads((here / (name + ".json")).read_text())

    assert sha256(file.read_bytes()).hexdigest() == DATA_SHA
    rows = [json.loads(line) for line in file.read_bytes().splitlines()]
    p = read("rl-plan")["split"]
    s = read("transition")["split"]
    old = set(s["wiring"]).union(*s["proposed"].values())
    new = set(p["practice"] + p["precheck"] + p["transfer"])
    assert len(old) == 293 and len(new) == 132 and old.isdisjoint(new)
    assert [len(p[k]) for k in ("precheck", "practice", "transfer")] == [4, 64, 64]

    def equations(i):
        raw = rows[i]["answer"]
        first, last = re.findall("<<(.*?)>>", raw)
        result = int(raw.split("#### ")[-1].strip().replace(",", ""))
        assert float(last.split("=")[1]) == result
        return first, last

    def fact_set(ids):
        return set(operation(s) for i in ids for s in equations(i))

    transfer = fact_set(p["transfer"])
    practice = fact_set(p["practice"] + p["precheck"])
    assert len(transfer) == 128
    assert not transfer.intersection(practice | fact_set(old))
    assert not practice.intersection(fact_set(old - set(s["proposed"]["practice"])))
    overlap = Counter(
        str(len(fact_set([i]) & fact_set(s["proposed"]["practice"])))
        for i in p["practice"]
    )
    assert dict(overlap) == p["practice_facts_in_common_with_stage1"]
    op = Counter()
    for i in new:
        first, last = equations(i)
        val = int(float(first.split("=")[-1]))
        expression = last.split("=")[0].replace(" ", "")
        operands = re.split(r"([-+*/])", expression)
        is_transfer = i in p["transfer"]
        assert (int(operands[2]) == val) == is_transfer
        assert (int(operands[0]) == val) != is_transfer
        if is_transfer:
            op[operands[1]] += 1
    assert dict(op) == p["transfer_second_ops"]
    terms = {i: ngrams(rows[i]["question"]) for i in old | new}
    for i, j in combinations(terms, 2):
        if i in old and j in old:
            continue
        assert 5 * len(terms[i] & terms[j]) < len(terms[i] | terms[j])
    print(
        "132 distinct proposed Stage 2 rows. No arithmetic fact from either practice set in transfer."
    )
    print(
        "Stage 2 practice rows sharing at least one Stage 1 practice fact:",
        sum(v for k, v in overlap.items() if k != "0"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    verify(p.parse_args().file)

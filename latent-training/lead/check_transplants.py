"""Recount the published swaps without importing research code or running a model.

Pass the directory results/cross_problem_transplant in MatanAshuach/steering-or-storing
at b1b623ac726db117f89faa668485413616cd43c4. Python 3.9+ stdlib only.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

# Number of source files, questions, substitutes, copies, unchanged, other,
# random-direction substitutes (five draws), and perfect eight-way checks.
EXPECTED = {
    "gpt2": (6, 214, 564, 5, 69, 218, 0, 54),
    "codi": (6, 229, 138, 3, 439, 336, 2, 1),
    "llama": (20, 200, 127, 4, 518, 151, 0, 3),
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def measure(root, model, receivers, count):
    reference = {r["idx"]: r for r in receivers}
    check(len(reference) == len(receivers), "Duplicate question in reference")
    seen = set()
    totals = Counter()
    for index in range(count):
        path = root / model / f"run_s{index}of{count}.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            key = row["idx"]
            check(key not in seen, f"Duplicate receiver {key}")
            seen.add(key)
            q = reference[key]
            old, new = q["ans_old"], q["ans_new"]
            check(old != new and row["clean"] == old, f"Invalid baseline {key}")
            hits = 0
            holds = 0
            for kind, value in [("alt", q["v_new"]), ("same", q["v_old"])]:
                donors = row["donors"][kind]
                lookup = {(d["idx"], d["side"]): d for d in q[kind]}
                check(len({d["idx"] for d in donors}) == len(donors) == len(lookup) == 4,
                      f"Invalid donors {key}")
                for donor in donors:
                    info = lookup[donor["idx"], donor["side"]]
                    target = donor["ans"]
                    check(info["v"] == value and info["ans"] == target and
                          target not in (old, new) and donor["idx"] != key,
                          f"Ambiguous outcome {key}")
                    pred = donor["pred"]
                    if kind == "same":
                        holds += pred["das"] == old
                        continue
                    labels = {old: "unchanged", new: "reuse", target: "copy"}
                    totals[labels.get(pred["das"], "other")] += 1
                    hits += pred["das"] == new
                    totals["random"] += sum(pred[f"rand{i}"] == new for i in range(5))
            totals["same_kept"] += holds
            totals["all_four"] += hits == 4
            totals["all_eight"] += hits == 4 and holds == 4
    check(seen == reference.keys(), f"Missing receivers in {model}")
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    data = json.loads((root / "donors.json").read_text(encoding="utf-8"))
    for model, (count, n, *expected) in EXPECTED.items():
        receivers = data[model]["receivers"]
        check(len(receivers) == n, f"Unexpected number of questions for {model}")
        totals = measure(root, model, receivers, count)
        names = ["reuse", "copy", "unchanged", "other", "random", "all_eight"]
        check([totals[k] for k in names] == expected, f"Count mismatch for {model}")
        print(f"{model}: {n} receivers, {4*n} changed-value trials, "
              f"{20*n} random trials, {4*n} same-value trials")
        print(dict(totals))


if __name__ == "__main__":
    main()

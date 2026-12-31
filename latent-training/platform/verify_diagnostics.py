"""Read the saved measurements independent of training/inference implementation."""

import argparse
import json
from math import comb, isclose
from pathlib import Path
from random import Random
from statistics import fmean, median


def exact(w, l):
    n = w + l
    return min(1, 2 * sum(comb(n, i) for i in range(min(w, l) + 1)) / 2**n)


def read(path, name):
    return json.loads((path / (name + ".json")).read_text())


def formats(path):
    data = read(path, "formats")
    raw = read(path, "teacher")
    a = {r["index"]: r for r in raw["rows"]}
    assert len(data["rows"]) == len(a) == 100
    assert {r["index"] for r in data["rows"]} == set(a)
    ret = {}
    for kind in ("plain", "box"):
        rows = [r[kind] for r in data["rows"]]
        alt = [r for r in rows if "alt" in r["earlier"]]
        assert len(alt) == 76
        for name in ("none", "earlier", "full"):
            obs = data["summary"][kind][name]
            gold = [r[name]["gold"] for r in rows]
            assert all(x["complete"] <= x["prefix"] <= x["first"] for x in gold)
            assert obs["prefix"] == sum(t["prefix"] for t in gold)
            assert obs["complete"] == sum(t["complete"] for t in gold)
            assert isclose(
                fmean(x["nll"] for x in gold), obs["mean_nll"], abs_tol=1e-10
            )
            if kind == "plain":
                assert all(
                    abs(r["plain"][name]["gold"]["nll"] - a[r["index"]][name]["nll"])
                    < 0.001
                    and r["plain"][name]["gold"]["complete"]
                    == a[r["index"]][name]["exact"]
                    for r in data["rows"]
                )
            if name != "full":
                assert all(
                    not (r[name]["alt"]["first"] and r[name]["gold"]["first"])
                    for r in alt
                )
                for target in ["alt", "gold"]:
                    assert (
                        sum(t[name][target]["complete"] for t in alt)
                        == obs["different_first"][target + "_complete"]
                    )
        for target, rs in [("gold", rows), ("alt", alt)]:
            diff = [
                int(t["earlier"][target]["complete"])
                - int(t["none"][target]["complete"])
                for t in rs
            ]
            w, l = diff.count(1), diff.count(-1)
            ret[kind + "_" + target] = [w, l, exact(w, l)]
    return ret


def balance(path):
    d = read(path, "balance")
    rows = d["rows"]
    assert len(rows) == 8 and len(d["batches"]) == 2
    assert [i for r in d["batches"] for i in r["indices"]] == [r["index"] for r in rows]
    assert all(r["passed"] for r in rows + d["batches"])
    out = {}
    for name in ("projector", "adapters"):
        g = [r["metrics"][name] for r in rows]
        totals = [r["metrics"][name] for r in rows + d["batches"]]
        worst = max(
            max(x["match_cache_error"], x["masked_cache_error"]) for x in totals
        )
        split = max(x["sum_error"] for x in totals)
        assert max(split, worst) <= 0.005
        assert all(
            isclose(
                t["match20_vs_masked"],
                20 * t["l2"]["match"] / t["l2"]["masked"],
                rel_tol=1e-7,
            )
            for t in g
        )
        out[name] = dict(
            prefix_median=median(t["prefix_vs_tail"] for t in g),
            eos_median=median(t["l2"]["eos"] / t["l2"]["number"] for t in g),
            match20_median=median(t["match20_vs_masked"] for t in g),
            num_prefix_larger=sum(t["prefix_vs_tail"] > 1 for t in g),
            num_stop_larger=sum(t["l2"]["eos"] > t["l2"]["number"] for t in g),
            max_cache_error=worst,
            max_split_error=split,
        )
    baseline = read(path, "unscaled")["rows"][1]
    repeat = read(path, "precision")
    assert repeat["index"] == baseline["index"] == 1
    for k, v in zip(
        ("match_adapter", "match_projector", "answer_adapter", "answer_projector"),
        baseline["parameter_grad_error"],
        strict=True,
    ):
        assert abs(v - repeat["between_float32"][k]["relative"]) < 0.00001
    return out


def equations(path):
    data = read(path, "equations")
    rows = data["rows"]
    assert len(rows) == len(set(r["index"] for r in rows)) == 100
    earlier = set(Random(1729).sample(range(7473), 100))
    for file in ("teacher", "balance"):
        earlier.update(r["index"] for r in read(path, file)["rows"])
    assert earlier.isdisjoint(r["index"] for r in rows)
    for name, op in (("all", ""), ("plus", "+"), ("minus", "-")):
        g = [r for r in rows if not op or r["op"] == op]
        s = data["summary"][name]
        assert len(g) == s["n"] == (50 if op else 100)
        assert s["both_correct"] == len(
            [r for r in g if r["true"]["correct"] and r["swapped"]["correct"]]
        )
        for arm in ("earlier", "operands", "true", "swapped"):
            assert s[arm]["correct"] == len([r for r in g if r[arm]["correct"]])
    true = {r["index"] for r in rows if r["true"]["correct"]}
    old = {r["index"] for r in rows if r["earlier"]["correct"]}
    w, l = len(true - old), len(old - true)
    obs = data["summary"]["primary"]
    assert (w, l) == (obs["corrected"], obs["harmed"])
    assert len(true) - len(old) == obs["gain_pp"]
    assert isclose(exact(w, l), obs["two_sided_p"], rel_tol=1e-9, abs_tol=0)
    nums = {r["index"] for r in rows if r["operands"]["correct"]}
    alternate = exact(len(true - nums), len(nums - true))
    print(
        "True expression vs operands only",
        len(true - nums),
        len(nums - true),
        alternate,
    )
    return {
        "corrected": w,
        "harmed": l,
        "p": exact(w, l),
        "both": data["summary"]["all"]["both_correct"],
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--path", type=Path, default=Path(__file__).parent)
    p.add_argument("--only", choices=("formats", "balance", "equations"))
    a = p.parse_args()
    for check in (formats, balance, equations):
        if a.only in (None, check.__name__):
            print(check.__name__, check(a.path))

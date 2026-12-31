"""Test a supplied equation without revealing its result. See equation-plan.md."""

import argparse
import json
import re
import resource
from math import comb
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from data_audit import parse_solution
from exposure import visible
from screen import prompt
from sources import load, prepare

ARMS = ("earlier", "operands", "true", "swapped")
EXPR = re.compile(r"([1-9]\d*)\s*([+-])\s*([1-9]\d*)")


def candidates(rows, pool):
    from balance import select
    from cost_probe import picks
    from teacher_check import choose

    blocked = set(choose(pool)) | set(select(pool)) | set(picks(pool))
    assert len(blocked) == 118
    groups = {"+": [], "-": []}
    for i in pool[50:]:
        if i in blocked:
            continue
        row = rows[i]
        sol = parse_solution(row["answer"])
        line = sol.steps[-1]
        if len(line.calculations) != 1:
            continue
        calc = line.calculations[0]
        if calc.reported_value != sol.final_answer or not calc.exact:
            continue
        m = EXPR.fullmatch(calc.expression)
        if not m:
            continue
        a, op, b = int(m[1]), m[2], int(m[3])
        if not a > b > 1:
            continue
        add, sub = a + b, a - b
        if len(str(add)) != len(str(sub)) or str(add)[0] == str(sub)[0]:
            continue
        earlier = [s.source + "\n" for s in sol.steps[:-1]]
        context = "\n".join([row["question"], *earlier, calc.expression])
        if visible(add, context) or visible(sub, context):
            continue
        assert sol.final_answer == (add if op == "+" else sub)
        groups[op].append((i, a, b, op, earlier))
    return groups


def choose(groups):
    n = {k: len(v) for k, v in groups.items()}
    if n != {"+": 359, "-": 579}:
        raise AssertionError(f"Eligibility differs from input audit {n}")
    rng = Random(4498)
    return rng.sample(groups["+"], 50) + rng.sample(groups["-"], 50)


def paired(values):
    d = np.array(values, dtype=np.int8)
    assert d.shape == (2, 50)
    pos, neg = int((d > 0).sum()), int((d < 0).sum())
    m = pos + neg
    p = min(1.0, 2 * sum(comb(m, x) for x in range(min(pos, neg) + 1)) / 2**m)
    rng = np.random.default_rng(4499)
    boot = sum(rng.choice(s, size=(20000, 50)).sum(1) for s in d)
    return dict(
        corrected=pos,
        harmed=neg,
        gain_pp=pos - neg,
        interval_pp=np.percentile(boot, [2.5, 97.5]).tolist(),
        two_sided_p=p,
    )


def summarize(records):
    assert len(set(r["index"] for r in records)) == len(records) == 100
    groups = [[r for r in records if r["op"] == op] for op in "+-"]
    assert all(len(g) == 50 for g in groups)
    for r in records:
        for arm in ARMS:
            s = r[arm]
            assert type(s["correct"]) is bool and type(s["first_top"]) is bool
            assert (
                type(s["prefix"]) is bool
                and s["correct"] <= s["prefix"] <= s["first_top"]
            )
            assert np.isfinite(s["nll"]) and s["nll"] >= 0

    def describe(g):
        return dict(
            n=len(g),
            both_correct=sum(
                r["true"]["correct"] and r["swapped"]["correct"] for r in g
            ),
            **{
                k: dict(
                    correct=sum(r[k]["correct"] for r in g),
                    first_top=sum(r[k]["first_top"] for r in g),
                    prefix=sum(r[k]["prefix"] for r in g),
                    mean_nll=float(np.mean([r[k]["nll"] for r in g])),
                )
                for k in ARMS
            },
        )

    primary = paired(
        [
            [int(r["true"]["correct"]) - int(r["earlier"]["correct"]) for r in g]
            for g in groups
        ]
    )
    allrows = describe(records)
    passes = (
        allrows["true"]["correct"] >= 80
        and allrows["both_correct"] >= 70
        and primary["two_sided_p"] < 0.05
        and primary["interval_pp"][0] > 0
    )
    return dict(
        all=allrows,
        plus=describe(groups[0]),
        minus=describe(groups[1]),
        primary=primary,
        meets_floor=passes,
    )


def inputs(tok, rows, pick):
    i, a, b, op, earlier = pick
    other = "-" if op == "+" else "+"
    prefix = prompt(tok, rows[i]["question"], "on")

    def enc(t):
        return tok.encode(t, add_special_tokens=False)

    start = tok.convert_tokens_to_ids("<think>")
    end = tok.convert_tokens_to_ids("</think>")
    prefix = prefix + [start] + enc("\n") + sum([enc(line) for line in earlier], [])
    tail = [end] + enc("\n\n\\boxed{")
    assert len(enc("+")) == len(enc("-")) == 1
    texts = {
        "earlier": "",
        "operands": f"{a} ? {b} =\n",
        "true": f"{a} {op} {b} =\n",
        "swapped": f"{a} {other} {b} =\n",
    }
    actual = a + b if op == "+" else a - b
    swapped = a - b if op == "+" else a + b
    assert enc(str(actual))[0] != enc(str(swapped))[0]
    check = {}
    for arm in ARMS:
        pre = prefix + enc(texts[arm]) + tail
        check[arm] = pre
        number = swapped if arm == "swapped" else actual
        digits = enc(str(number))
        assert tok.decode(digits) == str(number)
        stop = enc("}")
        assert enc("\n\n\\boxed{" + str(number) + "}")[len(tail) - 1 :] == digits + stop
        yield i, arm, pre, digits, stop
    assert len(check["true"]) == len(check["operands"]) == len(check["swapped"])
    assert (
        sum(x != y for x, y in zip(check["true"], check["swapped"], strict=True)) == 1
    )


def collect(root, threads, bs):
    import torch
    from torch.nn import functional as F

    from verify_decode import examples

    rows, dev = prepare(root)
    groups = candidates(rows, examples(rows, dev))
    picks = choose(groups)
    assert set(p[0] for p in picks).isdisjoint(dev)
    model, tok = load(root, threads)
    records = {i: dict(index=i, op=op) for i, a, b, op, early in picks}
    starts = [s for p in picks for s in inputs(tok, rows, p)]
    starts.sort(key=lambda x: len(x[2]) + len(x[3]) + len(x[4]))
    start = perf_counter()
    with torch.inference_mode():
        for j in range(0, len(starts), bs):
            batch = starts[j : j + bs]
            x = torch.nn.utils.rnn.pad_sequence(
                [torch.tensor(pre + y + stop) for i, arm, pre, y, stop in batch],
                batch_first=True,
                padding_value=tok.pad_token_id,
            )
            h = model.model(input_ids=x, use_cache=False).last_hidden_state
            for k, (idx, arm, pre, y, stop) in enumerate(batch):
                pos = len(pre) - 1
                z = model.lm_head(h[k, pos : pos + len(y) + len(stop)])
                top = z.argmax(-1).tolist()
                assert len(top) == len(y) + len(stop)
                records[idx][arm] = dict(
                    first_top=top[0] == y[0],
                    prefix=top[: len(y)] == y,
                    correct=top == y + stop,
                    nll=F.cross_entropy(z[: len(y)].double(), torch.tensor(y)).item(),
                )
            if j % (bs * 10) == 0:
                print(
                    j + len(batch),
                    "of",
                    len(starts),
                    "in",
                    round(perf_counter() - start, 1),
                    "s",
                    flush=True,
                )
    return dict(
        rows=list(records.values()),
        seconds=round(perf_counter() - start, 3),
        batch=bs,
        threads=threads,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        candidates={k: len(v) for k, v in groups.items()},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path)
    p.add_argument(
        "--file", type=Path, default=Path(__file__).with_name("equations.json")
    )
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--batch", type=int, default=8)
    a = p.parse_args()
    if a.root:
        d = collect(a.root, a.threads, a.batch)
        d["summary"] = summarize(d["rows"])
        a.file.write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    else:
        d = json.loads(a.file.read_text())
        assert summarize(d["rows"]) == d["summary"]
    print(json.dumps(d["summary"], indent=2))

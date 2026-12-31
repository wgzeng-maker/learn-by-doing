"""A paired test of teacher prefixes. All answer tokens are teacher forced."""

import argparse
import json
import math
import resource
import time
from pathlib import Path
from random import Random

import numpy as np

from data_audit import parse_solution
from exposure import visible
from sources import load, prepare
from verify_decode import examples

ARMS = ("none", "earlier", "full")


def choose(pool):
    return Random(2761).sample(pool[50:], 100)


def item(tok, row, index):
    sol = parse_solution(row["answer"])
    target = str(sol.final_answer)
    lines = [line.source + "\n" for line in sol.steps]
    prefix = tok.apply_chat_template(
        [{"role": "user", "content": row["question"]}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    start, end = (tok.convert_tokens_to_ids(t) for t in ("<think>", "</think>"))
    eos = tok.eos_token_id

    def enc(t):
        return tok.encode(t, add_special_tokens=False)

    enc_lines = [enc(line) for line in lines]
    marker = "\nThe answer is: "
    lead, complete = enc(marker), enc(marker + target)
    assert complete[: len(lead)] == lead and tok.decode(complete[len(lead) :]) == target
    final_ids = complete[len(lead) :] + [eos]
    info = dict(
        index=index,
        n_lines=len(lines),
        answer_tokens=len(final_ids) - 1,
        visible_question=visible(sol.final_answer, row["question"]),
        visible_earlier=visible(sol.final_answer, "".join(lines[:-1])),
        visible_full=visible(sol.final_answer, "".join(lines)),
    )
    slots = []
    for name, context in zip(ARMS, ([], enc_lines[:-1], enc_lines), strict=True):
        pre = prefix + [start] + sum(context, []) + [end] + lead
        ids = pre + final_ids
        # In a causal LM, the state at the final space predicts the first digit.
        slots.append((index, name, ids, len(pre) - 1))
    return info, slots


def paired(d):
    d = np.array(d, dtype=np.float64)
    if d.shape != (100,) or not np.isfinite(d).all():
        raise ValueError("Expected 100 finite differences")
    boot = np.random.default_rng(6731).choice(d, size=(20000, len(d))).mean(1)
    gen = np.random.default_rng(6732)
    extreme = 0
    for _ in range(100):
        signs = gen.choice([-1, 1], size=(1000, len(d)))
        extreme += int((abs((signs * d).mean(1)) >= abs(d.mean()) - 1e-14).sum())
    return dict(
        reduction_nats=float(d.mean()),
        interval95=np.percentile(boot, [2.5, 97.5]).tolist(),
        p=(1 + extreme) / 100001,
    )


def report(data):
    rows = data["rows"]
    if len(rows) != 100 or len(set(r["index"] for r in rows)) != 100:
        raise ValueError("Missing or duplicate rows")
    for r in rows:
        for a in ARMS:
            if not (
                r[a]["nll"] >= 0
                and math.isfinite(r[a]["nll"])
                and type(r[a]["exact"]) is bool
                and 0 <= r[a]["first_nll"] < math.inf
                and type(r[a]["first_top"]) is bool
                and (not r[a]["exact"] or r[a]["first_top"])
                and r[a]["length"] > 0
            ):
                raise ValueError("Invalid row")
        if not r["none"]["length"] < r["earlier"]["length"] < r["full"]["length"]:
            raise ValueError("Incorrect teacher prefix order")

    def group(g):
        return dict(
            n=len(g),
            **{
                a: dict(
                    exact=sum(r[a]["exact"] for r in g),
                    mean_nll=float(np.mean([r[a]["nll"] for r in g])),
                    first_top=sum(r[a]["first_top"] for r in g),
                    first_nll=float(np.mean([r[a]["first_nll"] for r in g])),
                    visible=sum(
                        r["visible_question"] or (a != "none" and r["visible_" + a])
                        for r in g
                    ),
                )
                for a in ARMS
            },
        )

    return dict(
        all_rows=group(rows),
        without_literal=group(
            [r for r in rows if not r["visible_question"] and not r["visible_earlier"]]
        ),
        primary=paired([r["none"]["nll"] - r["earlier"]["nll"] for r in rows]),
    )


def collect(root, threads, bs):
    import torch
    import torch.nn.functional as F

    rows, dev = prepare(root)
    used = choose(examples(rows, dev))
    assert set(used).isdisjoint(dev)
    model, tok = load(root, threads)
    records = {}
    slots = []
    for i in used:
        info, gr = item(tok, rows[i], i)
        records[i] = info
        slots.extend(gr)
    # Right padding cannot be attended to at earlier positions. Use stock SDPA.
    slots.sort(key=lambda v: len(v[2]))
    start = time.perf_counter()
    with torch.inference_mode():
        for s in range(0, len(slots), bs):
            group = slots[s : s + bs]
            n = max(len(g[2]) for g in group)
            x = torch.full((len(group), n), tok.pad_token_id)
            for j, (_, _, ids, _) in enumerate(group):
                x[j, : len(ids)] = torch.tensor(ids)
            h = model.model(input_ids=x, use_cache=False).last_hidden_state
            for j, (i, name, ids, boundary) in enumerate(group):
                y = x[j, boundary + 1 : len(ids)]
                z = model.lm_head(h[j, boundary : len(ids) - 1])
                assert (
                    y.numel() == 1 + records[i]["answer_tokens"]
                    and int(y[-1]) == tok.eos_token_id
                )
                loss = F.cross_entropy(z[:-1].double(), y[:-1])
                records[i][name] = dict(
                    nll=loss.item(),
                    first_nll=F.cross_entropy(z[:1].double(), y[:1]).item(),
                    first_top=bool(z[0].argmax().eq(y[0])),
                    exact=bool(z.argmax(-1).eq(y).all()),
                    length=len(ids),
                )
            if s % (bs * 10) == 0:
                print(
                    "teacher prefixes",
                    s + len(group),
                    "of",
                    len(slots),
                    round(time.perf_counter() - start, 1),
                    "s",
                    flush=True,
                )
    return dict(
        seconds=round(time.perf_counter() - start, 3),
        threads=threads,
        batch=bs,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        rows=list(records.values()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path)
    p.add_argument(
        "--file", type=Path, default=Path(__file__).with_name("teacher.json")
    )
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--batch", type=int, default=4)
    args = p.parse_args()
    if args.root:
        data = collect(args.root, args.threads, args.batch)
        data["summary"] = report(data)
        args.file.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    else:
        data = json.loads(args.file.read_text())
        if report(data) != data["summary"]:
            raise ValueError("Teacher summary inconsistent")
    print(json.dumps(data["summary"], indent=2))

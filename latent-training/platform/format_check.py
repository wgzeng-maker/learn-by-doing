"""Explore whether the answer wrapper or the final supplied calculation matters."""

import argparse
import json
import resource
from pathlib import Path
from statistics import fmean
from time import perf_counter

import torch
from torch.nn import functional as F

from data_audit import parse_solution
from screen import prompt
from sources import load, prepare
from teacher_check import choose, item
from verify_decode import examples


def inputs(tok, row, index):
    sol = parse_solution(row["answer"])
    gold = str(sol.final_answer)
    earlier = sol.steps[:-1]
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    digits = enc(gold)
    assert tok.decode(digits) == gold
    value = (
        earlier[-1].calculations[-1].reported_value
        if earlier[-1].calculations
        else None
    )
    alt = None
    if value is not None and value.denominator == 1:
        trial = enc(str(int(value)))
        if trial[0] != digits[0]:
            alt = trial
    _, base_slots = item(tok, row, index)
    opening = tok.convert_tokens_to_ids("<think>")
    closing = tok.convert_tokens_to_ids("</think>")
    question = prompt(tok, row["question"], "on")
    boxed = enc("\n\n\\boxed{")
    assert enc("\n\n\\boxed{" + gold + "}") == boxed + digits + enc("}")
    for _, name, seq, boundary in base_slots:
        plain = seq[: boundary + 1]
        assert seq[boundary + 1 : -1] == digits
        assert len(seq[boundary + 1 :]) == len(digits) + 1
        a = seq.index(opening)
        b = seq.index(closing)
        new = question + [opening] + enc("\n") + seq[a + 1 : b] + [closing] + boxed
        for kind, pre, end in [
            ("plain", plain, [tok.eos_token_id]),
            ("box", new, enc("}")),
        ]:
            yield (index, kind, name, "gold", pre, digits, end)
            if alt is not None and name in ("none", "earlier"):
                yield (index, kind, name, "alt", pre, alt, end)


def evaluate(logits, y, end, digit_ids):
    # The gold label is never part of its own prediction's input.
    stop = len(y)
    predicted = logits.argmax(-1).tolist()
    assert len(predicted) == len(y) + len(end)
    return dict(
        nll=F.cross_entropy(logits[:stop].double(), torch.tensor(y)).item(),
        first=predicted[0] == y[0],
        prefix=predicted[:stop] == y,
        complete=predicted == y + end,
        more_digits=predicted[stop] in digit_ids,
    )


def summarize(records):
    summary = {}
    for mode in ["plain", "box"]:
        group = [r[mode] for r in records]
        valid = [r for r in group if "alt" in r["earlier"]]
        stats = {}
        for name in ("none", "earlier", "full"):
            sample = [r[name]["gold"] for r in group]
            obs = dict(
                n=len(sample),
                mean_nll=fmean(x["nll"] for x in sample),
                first=sum(x["first"] for x in sample),
                prefix=sum(x["prefix"] for x in sample),
                complete=sum(x["complete"] for x in sample),
                more_digits_when_prefix=sum(
                    x["prefix"] and x["more_digits"] for x in sample
                ),
            )
            if name != "full":
                obs["different_first"] = {
                    "n": len(valid),
                    **{
                        f"{target}_{key}": sum(r[name][target][key] for r in valid)
                        for target in ("gold", "alt")
                        for key in ("first", "prefix", "complete")
                    },
                }
                assert obs["different_first"]["gold_first"] + obs["different_first"][
                    "alt_first"
                ] <= len(valid)
            stats[name] = obs
        summary[mode] = stats
    return summary


@torch.inference_mode()
def collect(root, threads, bs, previous):
    rows, dev = prepare(root)
    sample = choose(examples(rows, dev))
    prior = {r["index"]: r for r in previous["rows"]}
    assert set(sample) == set(prior)
    model, tok = load(root, threads)
    records = {i: dict(index=i, plain={}, box={}) for i in sample}
    slots = [slot for i in sample for slot in inputs(tok, rows[i], i)]
    slots.sort(key=lambda v: len(v[4]) + len(v[5]) + len(v[6]))
    # Qwen tokenizes digits individually. This diagnostic tests a following digit only.
    digit_ids = {tok.encode(str(j), add_special_tokens=False)[0] for j in range(10)}
    assert len(digit_ids) == 10
    start = perf_counter()
    for j in range(0, len(slots), bs):
        batch = slots[j : j + bs]
        xs = [a + b + c for *_, a, b, c in batch]
        tokens = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(v) for v in xs],
            batch_first=True,
            padding_value=tok.pad_token_id,
        )
        state = model.model(input_ids=tokens, use_cache=False).last_hidden_state
        for k, (i, mode, name, target, pre, y, end) in enumerate(batch):
            logits = model.lm_head(state[k, len(pre) - 1 : len(xs[k]) - 1])
            record = evaluate(logits, y, end, digit_ids)
            if mode == "plain" and target == "gold":
                old = prior[i][name]
                assert (
                    record["first"] == old["first_top"]
                    and record["complete"] == old["exact"]
                )
                assert abs(record["nll"] - old["nll"]) < 0.001
            records[i][mode].setdefault(name, {})[target] = record
        if j % (bs * 20) == 0:
            print(
                j + len(batch),
                "of",
                len(slots),
                round(perf_counter() - start, 2),
                flush=True,
            )
    return dict(
        rows=list(records.values()),
        seconds=round(perf_counter() - start, 2),
        batch=bs,
        threads=threads,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).with_name("formats.json")
    )
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    if args.root:
        prior = json.loads(Path(__file__).with_name("teacher.json").read_text())
        data = collect(args.root, args.threads, args.batch, prior)
        data["summary"] = summarize(data["rows"])
        args.out.write_text(
            json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n"
        )
    else:
        data = json.loads(args.out.read_text())
        assert data["summary"] == summarize(data["rows"])
    print(json.dumps(data["summary"], indent=2))


if __name__ == "__main__":
    main()

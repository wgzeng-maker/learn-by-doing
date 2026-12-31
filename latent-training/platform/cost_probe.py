"""CPU timing without optimizer steps. Numbers are projections, not training results."""

import argparse
import json
import resource
from pathlib import Path
from random import Random
from statistics import mean, median
from time import perf_counter

import torch

from balance import earlier_target, groups, losses, select
from gradient_probe import Probe
from sources import load, prepare
from teacher_check import choose
from verify_decode import examples


def picks(pool):
    blocked = set(choose(pool)) | set(select(pool))
    return Random(811).sample([i for i in pool[50:] if i not in blocked], 10)


def run_arm(probe, arm):
    """Each call times one fresh graph, including a backward to all active adapters."""
    probe.model.zero_grad(set_to_none=True)
    probe.projector.zero_grad(set_to_none=True)
    mark = len(probe.marker)
    if arm in ("written", "teacher"):
        lines = probe.lines if arm == "written" else probe.lines[:-1]
        targets = sum(lines, []) + [probe.end] + probe.answer
        ids = torch.tensor([probe.prefix + targets])
        hidden = probe.model.model(input_ids=ids, use_cache=False).last_hidden_state
        # The full demonstration is supplied in training, including the explicit answer.
        term, _ = probe.ce([hidden], targets)
        term.backward()
    elif arm == "student":
        target = earlier_target(probe)
        terms = losses(probe, target, True)
        (terms["masked"] + terms["match"]).backward()
    elif arm == "direct":
        ids = torch.tensor([probe.prefix + [probe.end] + probe.answer])
        hidden = probe.model.model(input_ids=ids, use_cache=False).last_hidden_state
        term, _ = probe.ce([hidden], probe.answer[mark:])
        term.backward()
    else:
        suffix = sum(probe.lines[1:], []) + probe.answer
        if arm == "omit":
            ids = torch.tensor([probe.prefix + [probe.end] + suffix])
            hidden = probe.model.model(input_ids=ids, use_cache=False).last_hidden_state
            term, _ = probe.ce([hidden], suffix)
        elif arm in ("feedback", "pause"):
            if arm == "pause":
                # Fixed placeholder positions can be processed in a single pass.
                ids = torch.tensor(
                    [probe.prefix + probe.pause * 2 + [probe.end] + suffix]
                )
                hidden = probe.model.model(
                    input_ids=ids, use_cache=False
                ).last_hidden_state
                term, _ = probe.ce([hidden], suffix)
            else:
                states, _, _ = probe.rollout(2, [probe.end] + suffix, True, "raw")
                term, _ = probe.ce(states, suffix)
        else:
            raise ValueError(arm)
        term.backward()
    for name, params in groups(probe).items():
        if name == "projector" and arm != "student":
            assert all(p.grad is None for p in params)
        else:
            assert all(
                p.grad is not None and torch.isfinite(p.grad).all() for p in params
            )
            assert sum(float(p.grad.norm()) for p in params) > 0


def main(root, out, threads):
    rows, dev = prepare(root)
    ids = picks(examples(rows, dev))
    assert set(ids).isdisjoint(dev)
    torch.manual_seed(702)
    model, tok = load(root, threads)
    probe = Probe(model, tok, count=2)
    versions = [
        (p, p._version) for p in [*model.parameters(), *probe.projector.parameters()]
    ]
    trials = []
    arms = ["direct", "written", "feedback", "pause", "omit", "student", "teacher"]
    start = perf_counter()
    for j, i in enumerate(ids):
        probe.setup(rows[i])
        order = arms[j % len(arms) :] + arms[: j % len(arms)]
        times = {}
        for arm in order:
            t = perf_counter()
            run_arm(probe, arm)
            times[arm] = round(perf_counter() - t, 5)
            assert all(p._version == n for p, n in versions)
        times["distill"] = round(times["student"] + times["teacher"], 5)
        trials.append(
            dict(
                index=i,
                warmup=j == 0,
                seconds=times,
                lines=len(probe.lines),
                prefix=len(probe.prefix),
                teacher_length=len(probe.teacher_ids),
                target_length=len(probe.answer),
            )
        )
        print(i, round(perf_counter() - start, 2), times, flush=True)
    summary = {}
    for arm in arms + ["distill"]:
        v = [t["seconds"][arm] for t in trials[1:]]
        summary[arm] = dict(mean=mean(v), median=median(v), min=min(v), max=max(v))
    report = dict(
        threads=threads,
        examples=trials,
        stats=summary,
        seconds=round(perf_counter() - start, 3),
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    a = parser.parse_args()
    main(a.root, a.out, a.threads)

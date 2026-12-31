"""Aggregate gradient contributions at initialization. No optimizer or updates."""

import argparse
import json
import resource
from pathlib import Path
from random import Random
from time import perf_counter

import torch
from torch.nn import functional as F

from gradient_probe import Probe, norm, relative
from sources import load, prepare
from teacher_check import choose as teacher_ids
from verify_decode import examples

GROUPS = ("adapters", "projector")
THRESHOLD = 0.005


def select(pool):
    teacher = set(teacher_ids(pool))
    return Random(5012).sample([i for i in pool[50:] if i not in teacher], 8)


def groups(probe):
    return {
        "adapters": [p for p in probe.model.parameters() if p.requires_grad],
        "projector": list(probe.projector.parameters()),
    }


def earlier_target(probe):
    with torch.no_grad():
        teacher_ids = (
            probe.prefix + sum(probe.lines[:-1], []) + [probe.end] + probe.marker
        )
        assert len(teacher_ids) > len(probe.prefix) + 1 + len(probe.marker)
        hidden = probe.model.model(
            input_ids=torch.tensor([teacher_ids]),
            use_cache=False,
            output_hidden_states=True,
        ).hidden_states
        return [h[:, -1].detach().clone() for h in hidden]


def losses(probe, target, cached):
    suffix = [probe.end] + probe.answer
    states, _, _ = probe.rollout(probe.count, suffix, cached, "projected")
    marker = len(probe.marker)
    assert suffix[marker] == probe.marker[-1]
    assert probe.answer[-1] == probe.eos
    match = torch.stack(
        [
            F.smooth_l1_loss(h[:, marker], t) / t.std()
            for h, t in zip(states, target, strict=True)
        ]
    ).mean()
    logits = probe.model.lm_head(states[-1][0, :-1])
    tokens = F.cross_entropy(logits, torch.tensor(probe.answer), reduction="none")
    assert len(tokens) == len(probe.answer) and len(tokens) > marker + 1
    # Segment contributions use the same denominator, so they sum to full CE.
    return dict(
        prefix=tokens[:marker].sum() / len(tokens),
        number=tokens[marker:-1].sum() / len(tokens),
        eos=tokens[-1] / len(tokens),
        full=tokens.mean(),
        masked=tokens[marker:].mean(),
        match=match,
    )


def gradients(terms, params, what):
    values = {}
    for i, key in enumerate(what):
        tensors = torch.autograd.grad(
            terms[key],
            params["adapters"] + params["projector"],
            retain_graph=i < len(what) - 1,
        )
        n = len(params["adapters"])
        values[key] = {
            "adapters": torch.cat([g.detach().flatten() for g in tensors[:n]]),
            "projector": torch.cat([g.detach().flatten() for g in tensors[n:]]),
        }
    return values


def cosine(a, b):
    # Double-precision accumulation for summary statistics only.
    return F.cosine_similarity(a.flatten().double(), b.flatten().double(), dim=0).item()


def metrics(terms, ref):
    d = {}
    for group in GROUPS:
        v = {k: x[group] for k, x in terms.items()}
        n = {k: norm(x) for k, x in v.items()}
        tail = v["number"] + v["eos"]
        d[group] = dict(
            l2=n,
            sum_error=relative(v["prefix"] + tail, v["full"]),
            prefix_vs_tail=n["prefix"] / norm(tail),
            prefix_tail_cosine=cosine(v["prefix"], tail),
            all_vs_masked_cosine=cosine(v["full"], v["masked"]),
            match_vs_masked=n["match"] / n["masked"],
            match20_vs_masked=20 * n["match"] / n["masked"],
            match_masked_cosine=cosine(v["match"], v["masked"]),
            combined20_vs_masked_cosine=cosine(
                v["masked"] + 20 * v["match"], v["masked"]
            ),
            masked_cache_error=relative(v["masked"], ref["masked"][group]),
            match_cache_error=relative(v["match"], ref["match"][group]),
        )
    return d


def passed(d):
    return all(
        max(x["sum_error"], x["masked_cache_error"], x["match_cache_error"])
        <= THRESHOLD
        for x in d.values()
    )


def add(acc, grads):
    for k, blocks in grads.items():
        for g, t in blocks.items():
            if k not in acc:
                acc[k] = {}
            if g not in acc[k]:
                acc[k][g] = torch.zeros_like(t)
            acc[k][g].add_(t, alpha=0.25)


def main(root, out, threads):
    rows, dev = prepare(root)
    ids = select(examples(rows, dev))
    assert set(ids).isdisjoint(dev)
    torch.manual_seed(702)
    model, tok = load(root, threads)
    probe = Probe(model, tok, count=2)
    params = groups(probe)
    versions = [
        (p, p._version) for p in [*model.parameters(), *probe.projector.parameters()]
    ]
    result = dict(
        seed=702,
        slots=2,
        threads=threads,
        rows=[],
        batches=[],
        parameter_counts={k: sum(p.numel() for p in v) for k, v in params.items()},
    )
    start = perf_counter()
    for block in [ids[:4], ids[4:]]:
        acc = {}
        acc_ref = {}
        for i in block:
            t = perf_counter()
            probe.setup(rows[i])
            target = earlier_target(probe)
            terms = losses(probe, target, True)
            values = {k: v.item() for k, v in terms.items()}
            cached = gradients(terms, params, list(terms))
            del terms
            ref = gradients(losses(probe, target, False), params, ["masked", "match"])
            m = metrics(cached, ref)
            add(acc, cached)
            add(acc_ref, ref)
            del cached, ref
            assert all(p._version == v for p, v in versions)
            result["rows"].append(
                dict(
                    index=i,
                    prefix_tokens=len(probe.marker),
                    answer_tokens=len(probe.answer) - len(probe.marker) - 1,
                    losses=values,
                    metrics=m,
                    passed=passed(m),
                    seconds=round(perf_counter() - t, 3),
                )
            )
            print(
                "row",
                i,
                "pass",
                passed(m),
                "elapsed",
                round(perf_counter() - start, 1),
                flush=True,
            )
        bm = metrics(acc, acc_ref)
        result["batches"].append(dict(indices=block, metrics=bm, passed=passed(bm)))
        result["seconds"] = round(perf_counter() - start, 3)
        result["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if not all(x["passed"] for x in result["rows"] + result["batches"]):
        raise SystemExit("Numerical mismatch. See recorded group errors.")
    print("All checks passed. No optimizer steps.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    main(a.root, a.out, a.threads)

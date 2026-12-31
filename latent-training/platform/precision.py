"""Recheck the largest six-step discrepancy against a shared higher-precision reference."""

import argparse
import json
import resource
import time
from pathlib import Path

import torch

from balance import cosine
from gradient_probe import Probe, high_precision, relative
from sources import load, prepare
from verify_decode import examples


def collect(probe, row, single=False):
    probe.setup(row)
    teacher, _ = probe.teacher()
    runs = {}
    for cache in (False, True) if not single else (False,):
        metrics, _, _, _, params = probe.distill(cache, teacher)
        groups = [
            "match_adapter",
            "match_projector",
            "answer_adapter",
            "answer_projector",
        ]
        runs["cached" if cache else "recomputed"] = dict(
            zip(groups, [p.double() for p in params], strict=True)
        )
    return runs


def compare(a, b):
    return {
        k: dict(
            relative=relative(a[k], b[k]),
            cosine=cosine(a[k], b[k]),
            norm_ratio=a[k].norm().item() / b[k].norm().item(),
        )
        for k in a
    }


def main(root, out, threads):
    rows, dev = prepare(root)
    index = examples(rows, dev)[1]
    assert index == 1
    torch.manual_seed(701)
    model, tok = load(root, threads)
    probe = Probe(model, tok, count=6)
    start = time.perf_counter()
    single = collect(probe, rows[index])
    report = dict(
        index=index,
        seed=701,
        slots=6,
        threads=threads,
        between_float32=compare(single["cached"], single["recomputed"]),
    )
    print("original 32-bit comparison", report["between_float32"], flush=True)
    high_precision(probe)
    ref = collect(probe, rows[index], single=True)["recomputed"]
    report.update(
        cached_vs_reference=compare(single["cached"], ref),
        recomputed_vs_reference=compare(single["recomputed"], ref),
        seconds=round(time.perf_counter() - start, 3),
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for name in ["between_float32", "cached_vs_reference", "recomputed_vs_reference"]:
        print(name, report[name]["answer_projector"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    a = parser.parse_args()
    main(a.root, a.out, a.threads)

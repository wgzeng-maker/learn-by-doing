"""Produce a paired aggregate report and an auditable table of numerical predictions."""

import argparse
import csv
import json
from math import comb
from pathlib import Path
from random import Random
from statistics import median

import numpy as np

from data_audit import SCREEN_SEED, SCREEN_SIZE
from screen import FIELDS, LIMIT, canonical


def load_csv(file):
    with file.open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["prediction"] = canonical(r["prediction"])
        for k in (
            "index",
            "gold",
            "prompt_tokens",
            "generated",
            "thought_tokens",
            "open",
            "close",
        ):
            r[k] = int(r[k])
        r["correct"] = int(str(r["gold"]) == r["prediction"])
        if (
            r["stop"] not in ("eos", "cap")
            or r["mode"] not in ("off", "on")
            or r["format"] not in ("box", "bare", "cut", "open", "missing")
            or not (0 <= r["thought_tokens"] <= r["generated"] <= LIMIT)
            or not (r["generated"] >= 1 and r["prompt_tokens"] > 0)
            or bool(r["prediction"]) != (r["format"] in ("bare", "box"))
            or (r["stop"] == "cap") != (r["format"] == "cut")
            or (r["stop"] == "cap" and r["generated"] != LIMIT)
        ):
            raise ValueError("Malformed row")
    return rows


def paired(on, off):
    diff = np.array(on, dtype=int) - np.array(off, dtype=int)
    wins, losses = int((diff > 0).sum()), int((diff < 0).sum())
    d = wins + losses
    p = min(1.0, 2 * sum(comb(d, x) for x in range(min(wins, losses) + 1)) / (2**d))
    boots = (
        np.random.default_rng(3781).choice(diff, size=(20000, len(diff))).mean(axis=1)
    )
    return dict(
        both=sum(int(a and b) for a, b in zip(on, off)),
        on_only=wins,
        off_only=losses,
        neither=sum(int(not a and not b) for a, b in zip(on, off)),
        delta_pp=round(float(diff.mean()) * 100, 4),
        interval_pp=np.round(100 * np.percentile(boots, [2.5, 97.5]), 4).tolist(),
        exact_p=p,
    )


def analyze(records, times):
    indices = Random(SCREEN_SEED).sample(range(7473), SCREEN_SIZE)
    groups = {
        m: {r["index"]: r for r in records if r["mode"] == m} for m in ["off", "on"]
    }
    if len(records) != 2 * len(indices) or any(
        set(g) != set(indices) for g in groups.values()
    ):
        raise ValueError("Missing, duplicated or unpaired examples")
    if any(groups["off"][i]["gold"] != groups["on"][i]["gold"] for i in indices):
        raise ValueError("Mismatched gold")
    if len(times) != len({t["batch"] for t in times}) or sorted(
        t["batch"] for t in times
    ) != sorted({r["batch"] for r in records}):
        raise ValueError("Timing mismatch")
    for t in times:
        subset = [r for r in records if r["batch"] == t["batch"]]
        if not (
            t["count"] == len(subset)
            and t["tokens"] == sum(r["generated"] for r in subset)
            and t["padded_steps"] == max(r["generated"] for r in subset)
            and t["seconds"] > 0
            and all(t["batch"].endswith("-" + r["mode"]) for r in subset)
        ):
            raise ValueError("Bad batch totals")
    stats = {}
    scores = {}
    for mode, g in groups.items():
        arm = [g[i] for i in indices]
        primary = [r["correct"] for r in arm]
        shorter = [r["correct"] * int(r["generated"] <= 512) for r in arm]
        box = [r["correct"] * int(r["format"] == "box") for r in arm]
        scores[mode] = primary
        tokens = [r["generated"] for r in arm]
        wall = sum(t["seconds"] for t in times if t["batch"].endswith("-" + mode))
        stats[mode] = dict(
            n=len(arm),
            correct=sum(primary),
            boxed_correct=sum(box),
            within_512=sum(shorter),
            completed_512=sum(
                r["generated"] <= 512 and r["stop"] == "eos" for r in arm
            ),
            valid=sum(bool(r["prediction"]) for r in arm),
            capped=sum(r["stop"] == "cap" for r in arm),
            missing=sum(r["format"] == "missing" for r in arm),
            bare=sum(r["format"] == "bare" for r in arm),
            opened=sum(r["open"] > 0 for r in arm),
            closed=sum(r["close"] > 0 for r in arm),
            total_generated=sum(tokens),
            median_generated=median(tokens),
            mean_generated=np.mean(tokens).item(),
            median_through_think_close=median(r["thought_tokens"] for r in arm),
            median_after_thinking=median(
                r["generated"] - r["thought_tokens"] for r in arm
            ),
            wall_s=round(wall, 3),
            throughput=round(sum(tokens) / wall, 3),
        )
    stats["paired"] = paired(scores["on"], scores["off"])
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batches", type=Path)
    p.add_argument("--results", type=Path, default=Path(__file__).parent)
    args = p.parse_args()
    score_path = args.results / "answers.csv"
    time_path = args.results / "batches.json"
    summary_path = args.results / "summary.json"
    if args.batches:
        files = sorted(args.batches.glob("*.csv"))
        rows = [r for f in files for r in load_csv(f)]
        times = [json.loads(f.with_suffix(".json").read_text()) for f in files]
        summary = analyze(rows, times)
        args.results.mkdir(parents=True, exist_ok=True)
        with score_path.open("w") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        time_path.write_text(json.dumps(times, indent=2) + "\n")
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    else:
        rows = load_csv(score_path)
        times = json.loads(time_path.read_text())
        summary = analyze(rows, times)
        if json.loads(summary_path.read_text()) != summary:
            raise ValueError("Summary differs from recorded answers")
        with score_path.open() as f:
            for row, original in zip(rows, csv.DictReader(f), strict=True):
                if str(row["correct"]) != original["correct"]:
                    raise ValueError("Incorrect score flag")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

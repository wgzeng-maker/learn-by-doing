"""Secondary budget and extraction analyses of the paired text screen."""

import argparse
import json
from pathlib import Path
from random import Random

from data_audit import SCREEN_SEED, SCREEN_SIZE
from results import analyze, load_csv, paired
from screen import LIMIT


def breakdown(rows, timings):
    stats = analyze(rows, timings)
    ids = Random(SCREEN_SEED).sample(range(7473), SCREEN_SIZE)
    lookup = {(r["index"], r["mode"]): r for r in rows}
    output = {}
    for label, budget, boxes in [
        ("complete_by_512", 512, False),
        ("boxed_only", LIMIT, True),
        ("primary", LIMIT, False),
    ]:
        stats_by_mode = {}
        flags = {}
        for arm in ("on", "off"):
            entries = [lookup[i, arm] for i in ids]
            finished = [
                r["stop"] == "eos" and r["generated"] <= budget for r in entries
            ]
            valid = [
                stop and r["format"] in (["box"] if boxes else ["box", "bare"])
                for stop, r in zip(finished, entries, strict=True)
            ]
            correct = [
                int(accepted and r["correct"])
                for accepted, r in zip(valid, entries, strict=True)
            ]
            flags[arm] = correct
            gold_rate = sum(correct)
            if label == "complete_by_512":
                assert gold_rate == stats[arm]["within_512"]
            if boxes:
                assert gold_rate == stats[arm]["boxed_correct"]
            stats_by_mode[arm] = dict(
                correct=gold_rate,
                valid=sum(valid),
                finished=sum(finished),
                tokens=sum(min(budget, r["generated"]) for r in entries),
            )
        output[label] = dict(**stats_by_mode, paired=paired(flags["on"], flags["off"]))
    assert output["primary"]["paired"] == stats["paired"]
    d = {}
    for arm in ("on", "off"):
        entries = [lookup[i, arm] for i in ids]
        cuts = [r for r in entries if r["stop"] == "cap"]
        invalid = [r for r in entries if r["stop"] == "eos" and not r["prediction"]]
        d[arm] = dict(
            capped=len(cuts),
            no_closing_marker_at_cap=sum(r["close"] == 0 for r in cuts),
            closed_marker_by_cap=sum(r["close"] >= 1 for r in cuts),
            invalid_after_stop=len(invalid),
            exact_single_block=sum(r["open"] == 1 and r["close"] == 1 for r in entries),
            zero_markers=sum(r["open"] == 0 and r["close"] == 0 for r in entries),
            multiple_markers=sum(r["open"] > 1 or r["close"] > 1 for r in entries),
            original_correct=stats[arm]["correct"],
            upper_if_all_caps_correct=stats[arm]["correct"] + len(cuts),
        )
    lower = stats["on"]["correct"] - d["off"]["upper_if_all_caps_correct"]
    upper = d["on"]["upper_if_all_caps_correct"] - stats["off"]["correct"]
    return dict(
        analyses=output,
        diagnostics=d,
        possible_difference_if_only_truncations_changed_pp=[lower, upper],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path(__file__).parent)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    results = breakdown(
        load_csv(args.results / "answers.csv"),
        json.loads((args.results / "batches.json").read_text()),
    )
    path = args.results / "sensitivity.json"
    if args.write:
        path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    else:
        assert results == json.loads(path.read_text())
    print(json.dumps(results, indent=2))

"""Recompute the pilot comparison from the two exported CSVs. Requires NumPy."""
import csv
from math import comb
from pathlib import Path
from statistics import median
import numpy as np


def rows(name):
    with Path(__file__).with_name(name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


runs, scores = rows("runs.csv"), rows("scores.csv")
seeds = sorted({int(r["seed"]) for r in runs})
assert len(seeds) == 8 and len(runs) == 32
assert {(int(r["seed"]), r["variant"]) for r in runs} == {
    (s, v) for s in seeds for v in ("answer", "lesson", "positions", "pause")
}
expected = [(s, f) for s in seeds for f in range(1, 33)]
assert [(int(r["seed"]), int(r["family"])) for r in scores] == expected
assert len({(r["family"], r["gold"]) for r in scores}) == 32
assert all(len(r[k]) == 4 and set(r[k]) <= set("1234")
           for r in scores for k in ("gold", "answer_top", "lesson_top"))


def strings(key):
    return np.array([list(r[key]) for r in scores])


def grid(key):
    return np.array([float(r[key]) for r in scores]).reshape(8, 32)


gold = strings("gold")
for arm in ("answer", "lesson"):
    ok = (strings(arm + "_top") == gold).reshape(-1, 2, 2)
    print(arm, "correct", ok.sum(), "both rule versions", ok.all(1).sum(),
          "complete families", ok.all((1, 2)).sum(), "reader", grid(arm + "_reader").mean())
changed = strings("answer_top") != strings("lesson_top")
print("changed", changed.sum(), "fixed", (changed & (strings("lesson_top") == gold)).sum())
delta = grid("answer_loss") - grid("lesson_loss")
rng = np.random.default_rng(2026)
boot = []
for i in range(0, 10000, 64):
    n = min(64, 10000 - i)
    # All sampled runs see the same sampled development columns in a draw.
    a = rng.integers(8, size=(n, 8))
    b = rng.integers(32, size=(n, 32))
    boot.extend(delta[a[:, :, None], b[:, None, :]].mean((1, 2)))
diffs = delta.mean(1)
wins, losses = int(sum(diffs > 1e-6)), int(sum(diffs < -1e-6))
count = wins + losses
tail = sum(comb(count, k) for k in range(min(wins, losses) + 1))
print("mean", delta.mean(), "95% interval", np.quantile(boot, [.025, .975]))
print("wins", wins, "losses", losses, "two-sided sign p", min(1, 2 * tail / 2**count))
print("model and reader clips", *(sum(int(r[k]) for r in runs)
      for k in ("model_clips", "reader_clips")))
print("median relative change", median(float(r["reset_A_relative_change"])
      for r in runs if r["variant"] == "lesson"))
print("summed CPU run hours", sum(float(r[k]) for r in runs
      for k in ("training_seconds", "evaluation_seconds")) / 3600)

"""Exact planning calculation for a future paired comparison. No outcome data."""

import argparse
import json
from functools import lru_cache
from math import comb
from pathlib import Path


def mass(n, k, p):
    return comb(n, k) * p**k * (1 - p) ** (n - k)


@lru_cache(maxsize=None)
def critical(n, alpha):
    """Fewest discordances in the intended direction yielding two-sided p <= alpha."""
    num = 0
    for k in range(n, n // 2, -1):
        num += comb(n, k)
        if 2 * num > alpha * (2**n):
            return k + 1
    return n // 2 + 1


def detect(n, disagreement, advantage, alpha=0.025, threshold=0):
    """P(significant positive change with empirical gain >= threshold)."""
    if not (0 < disagreement <= 1 and 0 <= advantage <= disagreement):
        raise ValueError("Invalid probabilities")
    p = (disagreement + advantage) / (2 * disagreement)
    power = 0.0
    for d in range(1, n + 1):
        start = critical(d, alpha)
        success = sum(
            mass(d, j, p) for j in range(start, d + 1) if (2 * j - d) / n >= threshold
        )
        power += mass(n, d, disagreement) * success
    return power


def report():
    conditions = []
    for d in [0.20, 0.30, 0.40]:
        for a in [0, 0.05, 0.10, 0.15, 0.20]:
            conditions.append(
                dict(
                    disagreement=d,
                    advantage=a,
                    significant_gain=round(detect(128, d, a), 6),
                    significant_gain_over_floor=round(
                        detect(128, d, a, threshold=0.10), 6
                    ),
                )
            )
    return dict(n=128, alpha_per_test=0.025, floor=0.10, cases=conditions)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--out", type=Path)
    a = args.parse_args()
    result = report()
    if a.out:
        a.out.write_text(json.dumps(result, indent=2) + "\n")
    else:
        assert result == json.loads(Path(__file__).with_suffix(".json").read_text())
    print("Probability of clearing one test at 30% disagreement")
    for c in result["cases"]:
        if c["disagreement"] == 0.30:
            print(
                c["advantage"], c["significant_gain"], c["significant_gain_over_floor"]
            )

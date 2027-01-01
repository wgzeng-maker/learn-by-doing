"""Recheck paper arithmetic and planning sensitivity. Python standard library."""

from math import ceil, comb, sqrt
from statistics import NormalDist, mean

# Latent-SFT score, length, Latent-GRPO score, length, explicit GRPO score, length.
LOW = [
    (47.55, 22.0, 66.29, 23.8, 62.26, 111.1),
    (10.25, 25.5, 15.83, 28.0, 14.70, 130.8),
    (53.22, 15.3, 56.50, 15.8, 60.78, 69.4),
    (90.80, 16.3, 94.65, 17.2, 94.16, 65.5),
]
HIGH = [
    (64.85, 1070, 80.40, 929, 75.15, 2982),
    (6.67, 1651, 26.56, 2548, 16.61, 7500),
    (6.61, 1299, 23.23, 1735, 19.79, 6815),
    (29.67, 1214, 36.68, 1384, 38.25, 4568),
]


def bounds(n, a, b):
    """All feasible overlaps of two sets of successes of sizes a,b."""
    probs = []
    for both in range(max(0, a + b - n), min(a, b) + 1):
        x, y = a - both, b - both
        small_tail = sum(comb(x + y, i) for i in range(min(x, y) + 1)) / 2 ** (x + y)
        probs.append(min(1, 2 * small_tail))
    return min(probs), max(probs)


def approx_n(discordant, gain, alpha=0.05, power=0.8):
    """Simple independent-pair planning approximation, specified two-sided alpha."""
    normal = NormalDist()
    z = normal.inv_cdf(1 - alpha / 2) + normal.inv_cdf(power)
    return ceil(discordant * z**2 / gain**2)


if __name__ == "__main__":
    for name, table, target in [
        ("low", LOW, (7.8625, 0.3425)),
        ("high", HIGH, (14.7675, 4.2675)),
    ]:
        start, length0, end, length1, text, length2 = map(
            mean, zip(*table, strict=True)
        )
        print(
            name,
            "points vs start and text",
            round(end - start, 4),
            round(end - text, 4),
        )
        print(
            "mean lengths",
            length0,
            length1,
            length2,
            "ratio text/end",
            length2 / length1,
        )
        assert (round(end - start, 4), round(end - text, 4)) == target
    for a, b in [(7, 15), (9, 16)]:
        print("possible paired p-values at n=30", a, b, bounds(30, a, b))
    for d in [0.05, 0.10, 0.20, 0.40]:
        print(
            "discordance",
            d,
            "n for 5pp",
            approx_n(d, 0.05),
            "nominal 95% half-width at 92",
            1.96 * sqrt(d / 92),
        )
    print("eight failures at p=.06", 0.94**8)

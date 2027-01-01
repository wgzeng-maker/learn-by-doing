"""No model. Enumerate counts of the four gate/outcome pairs for one G=8 group."""

from math import comb, factorial, isclose, prod, sqrt

G, EPS = 8, 1.0e-8


def coeff(p):
    return (
        (G - 1)
        / G
        * sum(
            comb(G - 2, h)
            * p**h
            * (1 - p) ** (G - 2 - h)
            / (sqrt((h + 1) * (G - h - 1)) / G + EPS)
            for h in range(G - 1)
        )
    )


def counts(g, n=4):
    if n == 1:
        yield (g,)
        return
    for k in range(g + 1):
        for suffix in counts(g - k, n - 1):
            yield (k,) + suffix


def check(q, s, t, us, ut):
    # q=take probability. s,t=conditional success. us,ut=conditional logit slopes.
    # q has a separate trainable gate logit. Entry order S0 S1 T0 T1.
    w = ((1 - q) * (1 - s), (1 - q) * s, q * (1 - t), q * t)
    scores = (
        (-q, -s * us),
        (-q, (1 - s) * us),
        (1 - q, -t * ut),
        (1 - q, (1 - t) * ut),
    )
    p = (1 - q) * s + q * t
    mass = 0.0
    ascent = [0.0, 0.0]
    for n in counts(G):
        m = factorial(G) * prod(a**b / factorial(b) for a, b in zip(w, n))
        mass += m
        f = (n[1] + n[3]) / G
        for i in range(2):
            ascent[i] += (
                m
                * sum(n[j] * ((j % 2) - f) * scores[j][i] for j in range(4))
                / G
                / (sqrt(f * (1 - f)) + EPS)
            )
    assert isclose(mass, 1, abs_tol=1e-12)
    dp = (q * (1 - q) * (t - s), (1 - q) * s * (1 - s) * us + q * t * (1 - t) * ut)
    err = max(abs(a - coeff(p) * b) for a, b in zip(ascent, dp))
    assert err < 1e-12
    return err


if __name__ == "__main__":
    tests = [
        (0.5, 0.5, 0.5, 0.0, 2.0),
        (0.5, 0.5, 0.5, 0.0, 0.0),
        (0.5, 0.5, 0.5, 2.0, 0.0),
        (0.5, 0.5, 0.5, 2.0, 2.0),
        (0.1, 0.012, 0.22, 1.0, -2.0),
        (0.72, 0.95, 0.52, 2.0, 3.0),
        (0.5, 0.99999, 0.999999, 0.4, 0.3),
        (0.9, 1e-6, 1e-5, -0.8, 0.12),
        (0.5, 0.1, 0.9, -0.3, 0.3),
        (0.5, 0.1, 0.9, -0.3, 0.2),
    ]
    print(len(tests), "settings,", len(list(counts(G))), "count vectors each")
    print("Max abs error", max(check(*t) for t in tests))
    print(
        "Weight at 1/2",
        coeff(0.5),
        "and toy absolute directional effect",
        coeff(0.5) / 16,
    )

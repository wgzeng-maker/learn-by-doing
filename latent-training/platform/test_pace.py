"""Exhaustive checks of the proposed promotion rule using synthetic inputs."""

import itertools
import json
import unittest
from dataclasses import asdict

from pace import (
    ARMS,
    SPLIT,
    N,
    State,
    advance,
    batches,
    check,
    mock_scores,
    monitor,
    rate,
    scenarios,
    validate,
)


class Controller(unittest.TestCase):
    def test_readiness_thresholds(self):
        validate()
        ready = State(consecutive=1, written=1)
        for valid in range(N + 1):
            for correct in range(valid + 1):
                x = advance(ready, dict(written=mock_scores(valid, correct)))
                self.assertEqual(x.phase == "mixed", valid >= 28 and correct >= 16)
        bad = advance(ready, dict(written=mock_scores(28, 15)))
        self.assertEqual(bad.consecutive, 0)

    def test_all_mixed_paths_match_cutoff(self):
        for valid in itertools.product([23, 24], repeat=4):
            report = {a: mock_scores(q, 12) for a, q in zip(ARMS, valid, strict=True)}
            for done in [0, 1]:
                x = advance(State("mixed", 2, 2, done), report)
                expected = (
                    "full" if min(valid) >= 24 else ("stopped" if done else "mixed")
                )
                self.assertEqual(x.phase, expected)

    def test_mixed_cannot_pass_by_format_alone(self):
        original = State("mixed", 2, 2)
        for counts in itertools.product([0, 11, 12], repeat=4):
            r = {arm: mock_scores(24, c) for arm, c in zip(ARMS, counts, strict=True)}
            state = advance(original, r)
            self.assertEqual(state.phase == "full", min(counts) >= 12)
        r = {
            "written": mock_scores(30, 18),
            "feedback": mock_scores(23, 4),
            "pause": mock_scores(26, 13),
            "omit": mock_scores(25, 12),
        }
        retry = advance(original, r)
        self.assertEqual(retry.phase, "mixed")
        r["feedback"] = mock_scores(24, 4)
        stop = advance(retry, r)
        self.assertEqual((stop.phase, stop.aggregate_updates), ("stopped", 320))
        r["feedback"] = mock_scores(24, 12)
        self.assertEqual(advance(retry, r).phase, "full")

    def test_scenarios_roundtrip(self):
        self.assertEqual(scenarios(), json.loads(json.dumps(scenarios())))

    def test_oneway(self):
        for name, sim in scenarios().items():
            if name == "source":
                continue
            last = State(**sim["final"])
            self.assertFalse(last.arms)
            with self.assertRaises(ValueError):
                advance(last, {})
            with self.assertRaises(ValueError):
                list(batches(last, "written"))
            self.assertEqual(
                last.aggregate_updates,
                {"shortest": 320, "repeat": 480, "written_stop": 96, "mixed_stop": 320}[
                    name
                ],
            )

    def test_inputs(self):
        for key in ["practice", "comparison"]:
            bad = mock_scores(32, 31)
            bad[SPLIT[key][0]] = bad.pop(SPLIT["readiness"][0])
            with self.assertRaises(ValueError):
                check(bad)
        with self.assertRaises(ValueError):
            check({})
        with self.assertRaises(ValueError):
            check({k: "yes" for k in SPLIT["readiness"]})
        with self.assertRaises(ValueError):
            advance(State(), {})
        with self.assertRaises(ValueError):
            advance(State("full", 2, 2, 1), {a: mock_scores(32, 32) for a in ARMS})
        with self.assertRaises(ValueError):
            advance(State("mixed", 2, 2, 0), {"written": mock_scores(32, 30)})

    def test_assignments_and_roundtrip(self):
        sets = list(SPLIT.values())
        for a, b in itertools.combinations(sets, 2):
            self.assertFalse(set(a) & set(b))
        for state, n in [
            (State("mixed", 2, 2), 2),
            (State("mixed", 2, 2, 1), 2),
            (State("full", 2, 2, 1), 4),
        ]:
            restored = State(**json.loads(json.dumps(asdict(state))))
            ref = list(batches(restored, "feedback"))
            for a in ARMS:
                blocks = list(batches(state, a))
                self.assertEqual(len(blocks), 32)
                self.assertEqual(
                    [[i for i, _ in b] for b in blocks],
                    [[i for i, _ in b] for b in ref],
                )
                self.assertCountEqual(
                    [i for b in blocks for i, _ in b], SPLIT["practice"]
                )
                for actual, goal in zip(blocks, ref, strict=True):
                    self.assertEqual(
                        sum(t != "written" for _, t in actual),
                        0 if a == "written" else n,
                    )
                    if a != "written":
                        self.assertEqual(
                            [t != a for _, t in actual],
                            [t != "feedback" for _, t in goal],
                        )
        self.assertNotEqual(
            list(batches(State("mixed", 2, 2), "feedback")),
            list(batches(State("mixed", 2, 2, 1), "feedback")),
        )

    def test_rates_and_watchdog(self):
        for step in range(1, 193):
            self.assertAlmostEqual(rate(step), 0.000025 * min(step, 4))
        with self.assertRaises(ValueError):
            rate(0)
        for bad in [float("nan"), float("inf"), -1.0, True, "1.5"]:
            with self.assertRaises(ValueError):
                monitor(dict(loss=bad, gradient_norm=1))
        monitor(dict(loss=0.1, grad_norm=0.0))


if __name__ == "__main__":
    unittest.main()

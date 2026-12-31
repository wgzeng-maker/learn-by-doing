"""Regression checks for the extra diagnostic comparisons. No model downloads."""

import csv
import unittest
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import numpy as np

from equation_check import paired as equation_stats
from results import analyze, load_csv
from screen import FIELDS
from teacher_check import choose as teacher_ids
from teacher_check import paired as teacher_stats


class Followups(unittest.TestCase):
    def test_equation_pairs(self):
        d = np.zeros((2, 50), dtype=int)
        d[0, :6] = 1
        obs = equation_stats(d)
        self.assertEqual(obs["two_sided_p"], 0.03125)
        self.assertEqual(obs["gain_pp"], 6)
        self.assertEqual(equation_stats(-d)["gain_pp"], -6)
        self.assertEqual(equation_stats(np.zeros((2, 50)))["two_sided_p"], 1)

    def test_numeric_scoring(self):
        with TemporaryDirectory() as temp:
            fn = Path(temp) / "raw.csv"
            with fn.open("w") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                w.writeheader()
                w.writerow(
                    dict(
                        index=5355,
                        mode="off",
                        gold=40,
                        prediction="4E+1",
                        correct=0,
                        format="box",
                        stop="eos",
                        prompt_tokens=83,
                        generated=141,
                        open=0,
                        close=0,
                        thought_tokens=0,
                        batch="000-off",
                    )
                )
            self.assertEqual(load_csv(fn)[0]["correct"], 1)
            fn.write_text(fn.read_text().replace("box,eos", "box,cap"))
            with self.assertRaises(ValueError):
                load_csv(fn)

    def test_uncertainty(self):
        zero = teacher_stats(np.zeros(100))
        self.assertEqual(zero["p"], 1)
        self.assertEqual(zero["interval95"], [0.0, 0.0])
        with self.assertRaises(ValueError):
            teacher_stats([1] * 99)
        with self.assertRaises(ValueError):
            teacher_stats([float("nan")] * 100)

    def test_diagnostics_split(self):
        from balance import select
        from cost_probe import picks

        pool = tuple(range(7370))
        t, b, c = teacher_ids(pool), select(pool), picks(pool)
        self.assertEqual(len(set(t + b + c)), 118)
        self.assertFalse(set(t + b + c) & set(pool[:50]))

    def test_matrix_cosine(self):
        import torch

        from balance import cosine

        t = torch.arange(1.0, 7.0).reshape(2, 3)
        self.assertAlmostEqual(cosine(t, t), 1.0)
        self.assertAlmostEqual(cosine(t, -t), -1.0)
        self.assertAlmostEqual(cosine(t, t.flatten()), 1.0)

    def test_exact_requires_close_and_right_answer(self):
        import torch

        from format_check import evaluate

        z = torch.eye(10) * 40
        s = evaluate(z[[5, 1, 2]], [5, 1], [8], set(range(8)))
        self.assertTrue(s["prefix"] and s["more_digits"])
        self.assertFalse(s["complete"])
        t = evaluate(z[[5, 2, 8]], [5, 1], [8], set(range(8)))
        self.assertTrue(t["first"])
        self.assertFalse(t["prefix"] or t["complete"])
        u = evaluate(z[[5, 1, 8]], [5, 1], [8], set(range(8)))
        self.assertTrue(u["complete"])
        self.assertFalse(u["more_digits"])

    def test_paired_record_integrity(self):
        rs = []
        ts = []
        ids = Random(1729).sample(range(7473), 100)
        for m in ["on", "off"]:
            name = "x-" + m
            for i in ids:
                rs.append(
                    dict(
                        index=i,
                        mode=m,
                        gold=5,
                        batch=name,
                        stop="eos",
                        format="box",
                        prediction="5",
                        correct=1,
                        generated=12,
                        open=0,
                        close=0,
                        thought_tokens=0,
                    )
                )
            ts.append(
                dict(batch=name, count=100, tokens=1200, seconds=60, padded_steps=12)
            )
        self.assertEqual(analyze(rs, ts)["paired"]["both"], 100)
        from sensitivity import breakdown

        sensitivity = breakdown(rs, ts)
        self.assertEqual(sensitivity["diagnostics"]["on"]["capped"], 0)
        self.assertEqual(sensitivity["analyses"]["boxed_only"]["on"]["correct"], 100)
        self.assertEqual(
            sensitivity["analyses"]["complete_by_512"]["paired"]["exact_p"], 1
        )
        slow = [dict(r) for r in rs]
        slow[0].update(generated=600, format="bare")
        adjusted = [dict(r) for r in ts]
        adjusted[0].update(tokens=1788, padded_steps=600)
        limited = breakdown(slow, adjusted)
        self.assertEqual(limited["analyses"]["primary"]["on"]["correct"], 100)
        self.assertEqual(limited["analyses"]["complete_by_512"]["on"]["correct"], 99)
        self.assertEqual(limited["analyses"]["boxed_only"]["on"]["correct"], 99)
        slow[0].update(
            generated=2048, format="cut", stop="cap", prediction="", correct=0
        )
        adjusted[0].update(tokens=3236, padded_steps=2048)
        capped = breakdown(slow, adjusted)
        self.assertEqual(
            capped["possible_difference_if_only_truncations_changed_pp"], [-1, 0]
        )
        with self.assertRaises(ValueError):
            analyze(rs[:-1] + [rs[-2]], ts)
        with self.assertRaises(ValueError):
            analyze(rs, ts + ts[:1])
        bad = [dict(t) for t in ts]
        bad[0]["tokens"] = 2399
        with self.assertRaises(ValueError):
            analyze(rs, bad)
        rs[0]["gold"] = 6
        with self.assertRaises(ValueError):
            analyze(rs, ts)

    def test_equation_fact_normalization(self):
        from transition_audit import fact
        from verify_transition import operation

        for examples in [
            [(7, "*", 5, 35), (5, "*", 7, 35), (35, "/", 5, 7), (35, "/", 7, 5)],
            [
                (35, "+", 14, 49),
                (14, "+", 35, 49),
                (49, "-", 35, 14),
                (49, "-", 14, 35),
            ],
        ]:
            self.assertEqual(len({fact(*t) for t in examples}), 1)
            self.assertEqual(
                len({operation(f"{a}{op}{b}={v}.00") for a, op, b, v in examples}), 1
            )
        self.assertNotEqual(fact(7, "*", 5, 35), fact(7, "+", 5, 12))
        with self.assertRaises(AssertionError):
            operation("7*5=34")

    def test_reuse_filter(self):
        from transition_audit import classify, pair

        r = dict(
            question="Given 7, 5 and 14",
            answer=(
                "Seven times five <<7*5=35.00>>35.\n"
                "Add to 35 the next amount <<35+14=49>>49.\n#### 49"
            ),
        )
        t = ("7", "*", "5", "35", "+", "14", "49")
        self.assertEqual(pair(r), t)
        self.assertTrue(classify(r)["also_before_expression"])
        self.assertIsNone(pair(dict(r, question="35 plus 14")))
        self.assertIsNone(pair(dict(r, question="49 plus 9")))
        self.assertIsNone(pair(dict(r, answer=r["answer"].replace("35+14", "14+35"))))
        self.assertIsNone(pair(dict(r, answer=r["answer"].replace("35.00", "34.00"))))
        self.assertIsNone(
            pair(dict(r, answer=r["answer"].replace("#### 49", "#### 5")))
        )
        self.assertIsNone(
            pair(dict(r, answer=r["answer"].replace("<<7*5=35.00>>", "")))
        )

    def test_equation_score(self):
        from transition_probe import equations, evaluate

        t = ("7", "*", "5", "35", "+", "14", "49")
        self.assertEqual(equations(t), ("7*5=35", "35+14=49"))
        self.assertTrue(evaluate("35+14=49", t, True)["exact"])
        self.assertFalse(evaluate("35+14=49", t, False)["valid"])
        self.assertFalse(evaluate("35+14=49 or 15", t, True)["valid"])
        self.assertTrue(evaluate("14+35=49", t, True)["answer"])
        self.assertFalse(evaluate("14+35=49", t, True)["both"])
        self.assertFalse(evaluate("35+14=50", t, True)["both"])
        self.assertFalse(evaluate("35-2=49", t, True)["exact"])
        self.assertFalse(evaluate("35-2=49", t, True)["both"])
        self.assertTrue(evaluate("14+35=49", t, True)["either_order"])
        self.assertFalse(evaluate("3+46=49", t, True)["either_order"])

    def test_sensitivity_exact(self):
        from math import comb

        from sizing import critical, detect

        self.assertEqual(critical(6, 0.025), 7)
        self.assertEqual(critical(7, 0.025), 7)
        self.assertEqual(detect(128, 1, 1), 1.0)
        with self.assertRaises(ValueError):
            detect(128, 0.30, 0.40)
        for n in range(1, 129):
            for w in range((n // 2) + 1, n + 1):
                p = 2 * sum(comb(n, t) for t in range(n - w + 1)) / (2**n)
                self.assertEqual(w >= critical(n, 0.025), p <= 0.025)
        # A direct trinomial enumeration with the planned rule as a second check.
        n = 128
        p = 0
        for wins in range(n + 1):
            for losses in range(n - wins + 1):
                d = wins + losses
                if (wins - losses) / n < 0.1:
                    continue
                two_sided = 2 * sum(comb(d, k) for k in range(losses + 1)) / (2**d)
                if two_sided <= 0.025:
                    p += (
                        comb(n, wins)
                        * comb(n - wins, losses)
                        * 0.2**wins
                        * 0.1**losses
                        * 0.7 ** (n - d)
                    )
        self.assertAlmostEqual(p, detect(n, 0.30, 0.10, threshold=0.10), places=11)


if __name__ == "__main__":
    unittest.main()

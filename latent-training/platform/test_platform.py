"""Small tests. No downloads or model loads."""

import random
import unittest
from decimal import Decimal

from data_audit import (
    near_template_pairs,
    parse_solution,
    question_words,
    training_indices,
)
from exposure import visible
from results import analyze, paired
from screen import canonical, draw, extract, numeric, parse_tokens, prompt


class TinyTokenizer:
    def convert_tokens_to_ids(self, s):
        return {"<think>": 1, "</think>": 2}[s]

    def decode(self, ids, **kwargs):
        return "".join({3: r"\boxed{33}", 4: "44", 5: r"\boxed{55}"}[x] for x in ids)

    def apply_chat_template(self, msgs, **kw):
        return msgs, kw


class ScreeningTests(unittest.TestCase):
    def test_steps_and_answers(self):
        s = parse_solution("Some prose\nA = <<6/2=3>>3.\n#### 1,500")
        self.assertEqual(len(s.steps), 2)
        self.assertEqual(s.final_answer, 1500)
        self.assertTrue(s.steps[1].calculations[0].exact)
        self.assertFalse(
            parse_solution("<<1+1=3>>3\n#### 3").steps[0].calculations[0].exact
        )
        with self.assertRaises(ValueError):
            parse_solution("<<unknown=6>>\n#### 6")

    def test_near_matches(self):
        sentences = ["At noon Tim had 4 boxes", "at noon Tim had 5 boxes", "Only a hat"]
        tpl = [question_words(s, mask_numbers=True) for s in sentences]
        pairs = list(near_template_pairs(tpl, {0}))
        self.assertEqual(pairs, [(0, 1)])
        self.assertEqual(training_indices(tpl, {0}, pairs), (2,))

    def test_decimal(self):
        self.assertEqual(canonical("4E+1"), "40")
        self.assertEqual(canonical("10000.0"), "10000")
        self.assertEqual(extract(r"\boxed{\$1,000.00}"), ("1000", "box"))
        self.assertEqual(numeric("$0.50"), "0.50")
        self.assertEqual(Decimal(canonical("22.5")), Decimal("22.5"))
        self.assertEqual(numeric("10,00"), "")
        self.assertEqual(numeric("1" * 50), "1" * 50)

    def test_strict_output(self):
        self.assertEqual(extract(r"First 15. \boxed{12} or \boxed{13}"), ("13", "box"))
        self.assertEqual(extract("40."), ("40", "bare"))
        for s in ["An intermediate 3", "4.2.1", r"\boxed{12 kg}", r"\boxed{1/2}", ""]:
            self.assertEqual(extract(s), ("", "missing"))

    def test_never_read_thought(self):
        tok = TinyTokenizer()
        parse = lambda s: parse_tokens(tok, s, {0})
        self.assertEqual(parse([1, 3, 2, 4, 0])["prediction"], "44")
        self.assertEqual(parse([1, 3, 2, 0])["prediction"], "")
        self.assertEqual(parse([1, 3, 0])["format"], "open")
        self.assertEqual(parse([1, 3, 2, 5])["format"], "cut")
        self.assertEqual(parse([1, 3, 2, 5, 0])["thought_tokens"], 3)
        self.assertEqual(parse([5, 0])["thought_tokens"], 0)

    def test_prompt_only(self):
        a, b = [prompt(TinyTokenizer(), "Question", mode) for mode in ("on", "off")]
        self.assertEqual(a[0], b[0])
        self.assertTrue(a[1]["enable_thinking"])
        self.assertFalse(b[1]["enable_thinking"])
        self.assertEqual(len(a[0]), 1)

    def test_sampler(self):
        import torch

        values = torch.arange(30, dtype=torch.float32).expand(2, -1)
        streams = [random.Random(seed) for seed in [12, 23]]
        single = random.Random(12)
        for _ in range(8):
            x = draw(values, streams)
            self.assertEqual(x[0], draw(values[:1], [single])[0])
            self.assertGreaterEqual(min(x), 28)

    def test_answer_exposure(self):
        self.assertTrue(visible(1000, "Result = 1,000.00"))
        self.assertFalse(visible(1, "Result = 1,000.00"))
        self.assertTrue(visible(-101, "Result = -101"))
        self.assertTrue(visible(30, "4-30=-26"))
        self.assertFalse(visible(2, "12 and 0.20"))
        self.assertFalse(visible(2, "5-7=-2"))
        self.assertTrue(visible(12, "<<3*4=12>>"))

    def test_paired(self):
        self.assertEqual(paired([1] * 6, [0] * 6)["exact_p"], 0.03125)
        self.assertEqual(paired([1, 0], [1, 0])["exact_p"], 1)
        self.assertEqual(paired([1, 0, 1, 0], [1, 1, 0, 0])["delta_pp"], 0)
        with self.assertRaises(ValueError):
            analyze([], [])


if __name__ == "__main__":
    unittest.main()

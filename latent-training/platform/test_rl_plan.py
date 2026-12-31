"""Synthetic checks for the proposed RL interface. No checkpoint or optimizer."""

import itertools
import json
import unittest
from fractions import Fraction
from pathlib import Path

from rl_plan import (
    advantages,
    budget,
    expected_score,
    step_loss,
    transfer,
    validate_actions,
)


class TestRLPlan(unittest.TestCase):
    def test_held_out_counts(self):
        here = Path(__file__).parent
        d = json.loads((here / "rl-plan.json").read_text())
        self.assertEqual(d["budget"], budget())
        self.assertEqual(budget()["planned_training_attempts"], 1536)
        self.assertEqual(budget()["precheck_attempts"], 96)
        self.assertEqual(budget()["forced_route_decodes"], 1152)
        s = d["split"]
        old = json.loads((here / "transition.json").read_text())["split"]
        blocked = set(old["wiring"]).union(*old["proposed"].values())
        combined = s["precheck"] + s["practice"] + s["transfer"]
        self.assertEqual(len(set(combined)), 132)
        self.assertFalse(blocked.intersection(combined))

    def test_relative_advantage(self):
        for r in itertools.product([0, 1], repeat=8):
            a = advantages(r)
            self.assertAlmostEqual(sum(a), 0)
            if len(set(r)) == 1:
                self.assertEqual(a, [0.0] * 8)
            else:
                for reward, v in zip(r, a, strict=True):
                    self.assertEqual(v > 0, reward == 1)
        with self.assertRaises(ValueError):
            advantages([1, 0])
        with self.assertRaises(ValueError):
            advantages([1] * 7 + [2])

    def test_mask_and_order(self):
        self.assertEqual(validate_actions(["take", "digit", "stop"]), 3)
        self.assertEqual(validate_actions(["skip"] + ["digit"] * 12), 13)
        for seq in [
            [],
            ["take"],
            ["digit", "stop"],
            ["skip", "stop"],
            ["take", "latent", "digit", "stop"],
            ["skip", "digit", "close"],
            ["take", "digit", "stop", "digit"],
            ["take", "digit"],
            ["take"] + ["digit"] * 12 + ["stop"],
        ]:
            with self.assertRaises(ValueError):
                validate_actions(seq)
        with self.assertRaises(ValueError):
            step_loss([[-0.3] * 4] * 8, [["take", "digit", "stop"]] * 8, [1, 0] * 4)

    def test_one_gate_gradient(self):
        import torch

        # Analytic check of sign and magnitude. Four rewarded 'take' samples,
        # four unrewarded 'skip' samples. Digits are a separate policy.
        logit = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
        gate = torch.stack([logit * 0, logit]).log_softmax(0)
        labels = [1, 0] * 4
        actions = [["take" if y else "skip", "digit", "stop"] for y in labels]
        logs = [[gate[y], -1.0, -0.3] for y in labels]
        reward = labels[:]
        loss = step_loss(logs, actions, reward)
        (g,) = torch.autograd.grad(loss, logit, retain_graph=True)
        self.assertAlmostEqual(g.item(), -0.5 / (1 + 2e-8), places=10)
        (reverse,) = torch.autograd.grad(
            step_loss(logs, actions, [1 - y for y in labels]), logit, retain_graph=True
        )
        self.assertAlmostEqual(reverse.item(), -g.item(), places=10)
        (flat,) = torch.autograd.grad(step_loss(logs, actions, [0] * 8), logit)
        self.assertEqual(flat.item(), 0.0)

    def test_transfer_shift(self):
        raw = dict(
            question="Given 7, 5 and 49",
            answer="First <<7*5=35>>35\nRest <<49-35=14>>14\n#### 14",
        )
        self.assertEqual(transfer(raw), ("-", {("*", 5, 7), ("+", 14, 35)}))
        copy = dict(raw, question="35 out of 49")
        self.assertIsNone(transfer(copy))
        swapped = dict(raw, answer=raw["answer"].replace("49-35=14", "35-21=14"))
        self.assertIsNone(transfer(swapped))

    def test_policy_expectation(self):
        for p in [Fraction(j, 10) for j in range(11)]:
            for a, b in itertools.product([0, 1], repeat=2):
                outcomes = [a] * (10 - int(p * 10)) + [b] * int(p * 10)
                self.assertEqual(expected_score(p, a, b), Fraction(sum(outcomes), 10))
        with self.assertRaises(ValueError):
            expected_score(1.001, 1, 0)


if __name__ == "__main__":
    unittest.main()

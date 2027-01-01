"""Reproduce the read-through in README.md using small, invented inputs.

No LLM, dataset or internet needed. The three-coordinate example exercises
the math in direction.py, feedback.py and choice.py. The association between
the third coordinate and the helpful turn is deliberately built into the
two practice rows. Its existence in a real model is the open question.
"""

import numpy as np
from choice import choose, linear_kernel
from direction import fit_axis, tangent
from feedback import Write

# Two imaginary tokens. Only the first and second coordinates affect their scores.
TOKENS = np.eye(3)[:2]
# The two practice questions and the held-out pencil question, in that order.
STATES = np.array([[1, 1, 1], [1, 1, -1], [1, 1, 1]], dtype=float)
# In each row: probability of the true answer after keep, +, - respectively.
# Each entry comes from a different hypothetical continuation.
PRACTICE = np.array([[0.40, 0.60, 0.10], [0.40, 0.10, 0.60]])
ACTIONS = ("keep", "+", "-")


def inspect_inputs():
    # Pretend these derivatives came from separate direction-finding problems.
    # The large proposed screen requires 32 real examples and at least 16
    # usable directions. This arithmetic illustration bypasses that gate.
    gradients = np.array([[2, -3, 1], [1, 3, -1]], dtype=float)
    allowed = np.stack([tangent(TOKENS, g) for g in gradients])
    axis, _ = fit_axis(allowed)
    np.testing.assert_allclose(axis[:, 0], [0, 0, 1], atol=1e-12)
    logits = STATES @ TOKENS.T
    np.testing.assert_allclose(logits, 1)
    weights = np.exp(logits)
    weights /= weights.sum(axis=1, keepdims=True)
    writes = [Write.prepare(TOKENS, p, h, axis) for p, h in zip(weights, STATES)]
    inputs = np.array([[w.apply([z]) for z in (0, 1, -1)] for w in writes])
    expected = np.array([[33, 33, 0], [31, 31, 16], [31, 31, -16]]) / 66
    for menu in inputs:
        np.testing.assert_allclose(menu, expected, atol=1e-12)
        np.testing.assert_allclose((menu**2).sum(axis=1), 0.5)
    print("Same three inputs for all questions, in order keep, +, -")
    print(inputs[0].round(3))

    # Match screen.py. The component recoverable from the score differences
    # is zero because the two scores are equal. The zero block stays zero.
    blocks = [
        np.tile(TOKENS.ravel(), (3, 1)),
        weights,
        [w.x for w in writes],
        [w.visible for w in writes],
    ]
    short = sum(linear_kernel(block) for block in blocks) / len(blocks)
    residual = linear_kernel([w.residual for w in writes])
    return short, (short + residual) / 2


def predict(kernel):
    # Make the two regression outputs visible for the reader. Compare this
    # calculation to the repository's actual selector using a dummy final row.
    targets = PRACTICE[:, 1:] - PRACTICE[:, :1]
    coefficient = np.linalg.solve(1 + kernel[:2, :2] + np.eye(2), targets)
    predicted = (1 + kernel[2, :2]) @ coefficient
    action = int(np.argmax([0, *predicted]))
    folds = np.array([0, 0, 1])
    for hidden in ([0, 0, 0], [0, 1, 0], [0, 0, 1]):
        scores = np.vstack([PRACTICE, hidden])
        assert choose(kernel, scores, folds)[2] == action
    return action, predicted


def main():
    print("Constructed example. No model performance measured.")
    short, extra = inspect_inputs()
    a, prediction_a = predict(short)
    b, prediction_b = predict(extra)
    assert (a, b) == (0, 1)
    for label, action, gain in (("A", a, prediction_a), ("B", b, prediction_b)):
        print(
            f"{label} predicts {100 * gain[0]:+.1f}, {100 * gain[1]:+.1f} percentage points "
            f"(+ and -). Selects {ACTIONS[action]}."
        )
    np.testing.assert_allclose(prediction_a, [-7 / 180, -7 / 180])
    np.testing.assert_allclose(prediction_b, [53 / 600, -97 / 600])

    # Only now reveal imaginary outcomes for the held-aside question.
    correct = 7 * 5 + 7
    scenarios = [
        ("The practice pattern holds", [48, 42, 35]),
        ("The practice pattern fails", [42, 48, 35]),
    ]
    for name, answers in scenarios:
        print(f"{name}. A answers {answers[a]}. B answers {answers[b]}.")
        assert (answers[a] == correct) != (answers[b] == correct)
    q = np.array([0.30, 0.51, 0.09])
    np.testing.assert_allclose(q[1:] - q[0], [0.21, -0.21])
    print("In the first scenario the assigned differences are +21 and -21 points.")


if __name__ == "__main__":
    main()

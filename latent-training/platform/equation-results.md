# Give the teacher the operation and withhold the result

**The teacher answered 83 of 100 selected questions correctly when given the final expression. Only 44 of the 100 passed the operator-change check.** This missed the threshold we set before seeing results. I would keep this teacher out of the first training run.

## What we tested

Imagine a solution that ends with “42 − 5 = 37”. Deleting the whole line can remove the very operation we want the teacher to finish. Instead, we can supply “42 − 5 =” and withhold 37. We also tried “42 ? 5 =” and “42 + 5 =”. This example illustrates the idea. The measured set required the two possible results to have the same number of digits and different first digits.

All 100 questions were fresh, equally split between addition and subtraction. Earlier lines came from the dataset. Neither possible answer occurred as a literal number in the question, earlier lines or operands under our scan. We supplied the opening of the answer box and required the entire number and the closing brace to be the model’s top choices. Every arm used the same checkpoint with no learning.

| What the teacher saw after the earlier lines | Correct out of 100 | Original addition cases, out of 50 | Original subtraction cases, out of 50 |
|---|---:|---:|---:|
| Nothing further | 31 | 16 | 15 |
| Two operands, operator hidden | 64 | 30 | 34 |
| Correct expression with result withheld | 83 | 42 | 41 |
| Opposite operator, scored against the changed expression | 46 | 22 | 24 |
| Correct on both the original and changed expression | 44 | 21 | 23 |

Giving the true expression **corrected 53 answers and spoiled one** in the primary comparison. The 52 percentage point increase versus earlier lines alone was statistically significant (stratified paired 95% bootstrap interval +42 to +62 points, two-sided exact paired p = 6.1 × 10⁻¹⁵). This effect includes the benefit of supplying the final operands. The operands-only arm already reached 64. Comparing the expression to the operands alone gave 21 gains and two losses (exploratory paired p = 0.000066, unadjusted).

## Why the second check matters

The predeclared decision required at least 80 correct, a significant positive primary result with a positive lower interval bound, and at least 70 pairs correct under both operators. The third condition failed. The changed sign conflicts with the story. A model following the story might ignore a wrong sign, while a model that struggles with the operation might also fail. These measurements cannot separate those explanations. A future test should make both the story and the expression agree with each change.

The teacher had privileged access to the last operation. The student would have to find that operation for itself. We have no evidence from this check that matching the teacher’s hidden state helps a student. The direct alternative would be to train the student to predict the expression in text.

[Plan frozen before measurement](https://github.com/wgzeng-maker/learn-by-doing/blob/f2c9effaf6c3a1275a642bf2ccb4c8df5ccc048b/latent-training/platform/equation-plan.md) · [Code](equation_check.py) · [All outcomes](equations.json) · [Independent recomputation](verify_diagnostics.py)

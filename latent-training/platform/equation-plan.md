# Can a teacher finish an operation instead of repeating an intermediate number?

The [format follow-up](format-results.md) suggested that deleting the last solution line often removes the operation required to finish. Test one repair on fresh training candidates. Supply the last arithmetic expression, with its numerical result withheld. This is privileged training information. It is never available to the student at evaluation.

## Test before considering any training

Take a different sample from the eligible training pool. Exclude the first 50 rows and the previous 100 teacher questions, eight gradient and ten cost examples. The last line must have a verified single addition or subtraction of integers (a>b>1) with the result equal to the label. Require both possible results (a+b) and (a-b) to have the same digit count and different first tokens. Neither value may occur numerically in the question, earlier lines or operands. There are 359 eligible additions and 579 eligible subtractions by an initial data scan. Uniformly sample 50 of each in source order with Python 3.12 Random(4498), additions first. Keep every selected question.

All versions use the same requested box and the same preceding solution lines, then the same end marker and supplied opening box as in the format check. Compare four teacher contexts.

1. Earlier lines only.
2. Earlier lines and the two operands with the operation unspecified, such as `12 ? 5 =`.
3. Earlier lines and the final expression, such as `12 - 5 =`.
4. Earlier lines and the same expression with the opposite operator, such as `12 + 5 =`. This probe intentionally conflicts with the story. Evaluate whether the predicted answer follows the supplied expression.

**Primary** is the difference in exact boxed correct answers between the true expression and earlier lines only, using all 100 cases. Include a two-sided exact paired test at 0.05, a 95% paired percentile bootstrap interval resampling within operation type (20,000 draws, seed 4499), and discordant counts. Also report both arms by operation and all four contexts descriptively. Count a pair as tracking the operator only if the model gets both the true and swapped expressions right. Check this separately from ordinary correctness. Compare with operands alone to separate the value of the operation from simply seeing the numbers.

This deliberately favorable test measures elementary computation. Solving the word problem itself requires choosing the operation. Candidate for a later teaching test only if at least 80 of 100 true expressions are correct, the primary difference is significant with a positive lower confidence bound and at least 70 of 100 pairs track the operator. These cutoffs are engineering choices. If it falls short, retain the negative result and do not search for another prompt on these questions. If it passes, compare any future distillation to simply predicting the equation in text. The operation already encodes a major part of the solution.

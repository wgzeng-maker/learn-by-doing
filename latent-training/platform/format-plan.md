# Does the negative teacher result depend on the answer format?

This is a follow-up to [the first teacher check](teacher-plan.md). We saw worse gold-token log loss with the earlier solution lines, yet the full solution predicted the first token 99 times and the integer plus an immediate stop only 7 times. A stopping convention could hide useful predictions. Another possibility is that the model treats the last intermediate calculation as the final answer.

Use the same 100 diagnostic questions. Preserve all previous results. Report each measurement as exploratory. No test-set use, gradient updates or selection of a winning prompt.

* **Separate digits from stopping.** Check whether *every* gold integer token is the top choice before requiring an immediate stop. Count separately whether the next prediction after the integer would continue a number. A correct digit prefix alone is not a complete answer.
* **Test an alternative wrapper.** Keep the same supplied lines. Use the numerical box instruction from the generation screen, a newline after the opening think marker and a blank line before a supplied opening box. Check gold-digit probability, top choices for all digits, and completion including the closing brace. This changes a bundle of formatting choices. It cannot isolate one token.
* **Test for an intermediate value.** Where the last retained line has a whole-number calculator result whose first token differs from the answer's, compare predictions of those two first tokens before and after supplying the earlier lines. Also count how often the entire intermediate number is the top-choice prefix. Arithmetic annotations and both number strings are only for scoring. They do not enter the model before that prediction. Exclude ineligible rows by a fixed rule in both formats.

These are checks on the same data that raised the question. They can guide what to train next. They cannot establish causal copying, hidden-state usefulness, generalization or a novel method.

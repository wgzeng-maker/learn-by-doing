# Does the proposed teacher know the answer before reading the last line?

This extra diagnostic follows the [data audit](data.md). The inference screen uses free generation on 100 **different** questions. Here we check a training signal, with no model updates. We wrote the comparison after counting answer occurrences and before evaluating these teacher inputs.

For the 7,370 eligible training rows, the gold number occurs somewhere in 7,354 written solutions. Omit the last solution line, as suggested by [CODI](distillation.md), and 862 still contain it. The question and earlier lines combined contain it in 903 cases. An occurrence can be a coincidence or a quantity in a calculation. The [literal scan](exposure.py) counts numeric values in text and annotations, including decimals. Subtraction and punctuation can make a numeric match ambiguous. A correct delimiter and causal mask cannot hide a number already written earlier.

## Fixed comparison

Reserve a separate exploratory sample of 100 training candidates with Python 3.12 and Random(2761).sample(pool[50:], 100), using the sorted pool after the earlier exclusions. The first 50 were available to implementation checks. Keep the new sample aside for later diagnostics. Use the same frozen Qwen3-0.6B, float32, chat question, opening think marker, selected lines, closing marker and fixed answer prefix as the backward check.

- **None** supplies no solution lines.
- **Earlier** supplies all lines except the last.
- **Full** supplies all lines, an intentionally permissive reference that often contains the answer.

Measure the average negative log probability per token of the gold integer, averaging tokens within each question first. The model sees the preceding reference tokens. The final EOS is excluded from this loss. Positive paired improvement means lower loss for Earlier than None. This is the single primary comparison. Report a 95% paired percentile bootstrap interval (20,000 question resamples, seed 6731) and a two-sided paired random sign-flip test (100,000 draws, seed 6732, plus-one correction, 0.05 level). The latter assumes exchangeability of signs under the null.

Also report the number of rows where each gold token and the following EOS are the top choices. This equals exact greedy completion of the specified sequence. Show how often the gold number already appears and repeat the descriptive summaries on rows where it does not occur in the question or earlier lines. Record all three conditions and failures.

Different lengths and the fixed template matter. This checks whether a supplied worked prefix enables a stronger answer prediction in this setup. It cannot establish that the model could generate the steps, that hidden matching helps students, or that any effect comes from arithmetic instead of extra context. No significance claim for secondary comparisons.

## Additional summary requested by the independent reviewer

Before collecting teacher predictions, the [reviewer](review.md) recommended reporting first-answer-token log loss and top-1 counts. This position is precisely where the hidden states would be matched and has no earlier gold digits in its answer field. These measures are exploratory. They do not replace the primary test.

See also the [gradient breakdown plan](balance-plan.md) for a separate set of training candidates.

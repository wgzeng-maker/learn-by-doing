# Can gradients reach the silent steps?

**Yes, with a warning about long feedback chains.** We tried two ways of computing the same training signal. One saved past computations and the other recalculated them. They agreed closely with two silent steps. A longer version made their gradients diverge enough to investigate before spending on training.

The [protocol](protocol.md) asked for a gradient check. The 0.5% relative error tolerance was a programming choice before the first probe. The [follow-ups](diagnostic-plan.md) came after the first failure. These are implementation checks on three examples at initialization. They carry no test of statistical significance or learning.

## What reached the model?

Both schemes use the student's own vectors as inputs. The distinction is **what teaches the student**.

| Simplified training path | What we fed back | What we used to check the gradient |
|---|---|---|
| [Curriculum](curriculum.md) | Two raw final hidden states in place of the first line | Predict the remaining written solution and answer |
| [Distillation](distillation.md) | Two or six hidden states transformed by a small neural network | Match a teacher's states right before the answer. Also check the student answer loss separately. |

In the first path, we cut the link back to the source of the first hidden state without changing its value. Predictions remained identical and that gradient disappeared. With the link intact, both slots received gradients. Using two full stops as placeholders preserved the number of positions and supervised tokens. These checks confirm connectivity. They do not compare trained methods.

In the second path, one checkpoint takes two roles. The teacher reads a worked solution. The student takes silent steps. We align their states at the common space token before the first answer token, checking all 29 returned states, including the zero-loss embedding term. Teacher targets are detached. The teacher's text loss is tested separately with gradients enabled. Recomputing the teacher without future tokens changed the target by at most 0.00015% in relative L2 norm. A different risk remains. The teacher already saw the whole written solution, usually including the answer. [The teacher check](teacher-plan.md) removes the final line.

## What failed?

Each entry is the largest relative error over the examples and slots tested. The last column checks the first value adapter's output matrix and the first projector weight separately for the matching and student answer losses.

| Feedback path | Examples passing | Worst slot gradient error | Worst sampled parameter error |
|---|---:|---:|---:|
| [Raw, two steps](unscaled.json) | 3/3 | 0.0041% | Not compared |
| [Projected, six steps](unscaled.json) | 0/3 | 6.35% | 23.96% |
| [Projected, six steps, higher precision](double.json) | 1/1 | below 0.000001% | below 0.000001% |
| [Projected, two steps](short.json) | 3/3 | 0.0214% | 0.0490% |
| [Projected, six steps, scaled](matched.json) | 2/3 | 0.615% | 0.600% |

The six-step mismatch concerns the agreement of two calculation methods. Neither is a ground truth. The matching gradients still point in similar directions (minimum cosine 0.9982). The first reported failure aborted at 2.88% on one slot. We reran the same configuration and kept all errors. In double precision we also changed RMS normalization to preserve the higher precision. The collapse in disagreement supports sensitivity to rounding. It does not identify any single operation as the cause.

With six projected inputs, the first slot's matching gradient norm was 923–3,219 times the last one's. Multiplying each projected input by the average RMS size of a vocabulary embedding (0.02895) reduced this ratio to 26–61. A smaller discrepancy does not tell us whether that change helps learning. The two-step raw and projected checks use different objectives. They cannot rank the two training methods.

## Independent review of the worst case

The [reviewer](review.md) flagged a limitation of the higher-precision check. We first tested row 0, while the largest sampled parameter discrepancy occurred on row 1. On row 1 the two float32 results for the student answer loss at the first projector matrix differed by 23.96%. Against one common higher-precision recomputation, the cached relative discrepancy was 18.19% and full recomputation differed by 8.31%. Their cosines to that reference were 0.9843 and 0.9976 respectively. Recomputing alone does not solve this particular problem.

The first reporting attempt treated a matrix as a vector without flattening it and raised a shape error. We fixed the summary calculation, reran the probe and verified that the float32 comparison reproduced the earlier discrepancy. [Precision check](precision.py) · [Measurements](precision.json)

## How to use the finding

Keep the uncached reference. Start any next check at two steps. We repeated that check on [eight fresh rows at a second initialization](balance-results.md). Any future change to the teacher format or precision needs its own check. If six steps matter later, retest their gradients in the exact precision and implementation planned for deployment.

These are Qwen adaptations, with existing think markers, the original GSM8K line breaks, rank-8 zero-output adapters on query and value projections, and one random projector initialization. The base checkpoint stayed fixed. There were no optimizer steps. [Probe code](gradient_probe.py) · [Reproduce](reproduce.md)

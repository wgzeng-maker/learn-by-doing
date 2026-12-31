# What did the teacher mistake for the answer?

Consider the example of 3 boxes of 4 pens, followed by a sale of 5 pens. We would want the teacher to turn 12 into 7. What happens when we supply the line ending in 12 and immediately tell it to finish?

**The model often gives the intermediate number as its final answer.** This matters for distillation. Removing the final line can leave the teacher in the middle of the calculation when we ask the student to imitate it.

## Separate the number from the stop signal

We revisited the [same 100 exploratory questions](teacher-results.md) with the original answer format and a second format requesting a numerical box. In both cases we supplied the start of the answer. The following counts use greedy next-token predictions with the preceding correct tokens supplied. For the first column we require every digit to be the highest-ranked choice. The next column adds the original requirement of immediately ending the message. The last two columns use the alternative format, where the closing brace finishes the number.

| Written solution supplied | Right digit prefix, plain | Also ends immediately, plain | Right digit prefix, box | Also closes the box |
|---|---:|---:|---:|---:|
| None | 3 | 0 | 6 | 5 |
| All except the last line | 13 | 0 | 22 | 22 |
| Full | 97 | 7 | 98 | 98 |

With the full solution, the stopping convention explains the gap between 97 and 7 in the plain format. With earlier lines, boxed completions increased from 5 to 22 (20 gains, 3 losses, exploratory exact paired p = 0.00049). Average loss still went from 2.091 to 2.716 nats per numeric token. A model can give more exact answers and assign less probability to the right answer overall by becoming confident about other wrong answers. Both measures matter. The two formats change several things at once.

## What number came out instead?

On 76 questions the last retained line has an integer calculator result whose first token differs from the final answer’s. The alternate number comes from that annotation. We checked both numbers under the same prompt without giving the model either one in the answer box.

| Supplied lines on those same 76 questions | Boxed intermediate number | Boxed final answer |
|---|---:|---:|
| None | 3 | 1 |
| All except the last | 38 | 11 |

For the intermediate number there were 35 gains and zero losses, two-sided paired exact p = 5.82 × 10⁻¹¹. The strong association in this selected subset supports the concern about incomplete calculations. It cannot distinguish copying from a misunderstanding of what comes next. Both paired tests are exploratory, unadjusted and use the same data that motivated the follow-up.

These are **teacher inputs**. The model has been given parts of a correct solution. These counts cannot be interpreted as open-ended math accuracy, or as evidence of learning. [The next check](equation-results.md) asks what happens when we preserve the operation but withhold its result.

[Follow-up design](format-plan.md) · [Code](format_check.py) · [Per-question outcomes](formats.json) · [Teacher results](teacher-results.md)

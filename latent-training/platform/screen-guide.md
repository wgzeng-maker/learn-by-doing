# Is our small model ready to practice?

**Learning guide · 1 minute**  |  [Technical review and paired results](screen-results.md)

**Keep Qwen3-0.6B for the next experiment.** It can solve enough of these math problems for us to study how it learns. This check changed no weights.

## What did we actually compare?

We gave the **same model the same 100 questions** twice. In one setting it could write a thinking block before answering. In the other we supplied an empty block. Both settings used text.

| How much room it had to answer | Thinking on, correct out of 100 | Thinking off, correct out of 100 |
|---|---:|---:|
| Up to 2,048 tokens | 74 | 54 |
| Only answers finished by token 512 | 6 | 54 |

A token is a small piece of text. Imagine a student working through a long calculation when time is called. Their answer sheet is still blank. Only six responses with thinking on finished by the shorter deadline. We counted the same attempts at two cutoffs.

## What should you ask when a score goes up?

**What did the gain cost?** With more room, thinking on fixed 28 answers and spoiled 8. That net gain of 20 points was statistically significant. The 95% interval ran from 9 to 31 points. It used about 5.8 times as many tokens. The reversal at 512 was significant too.

**Did we test our idea?** We tested whether the model can do the math. We still need to find out if it benefits from feeding its own internal numbers back in. [Follow the proposed experiment](../recipe.md).

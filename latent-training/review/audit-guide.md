# Did latent reasoning help, or did the experiment change?

[Full paper and code audit](audit.md) · [Our proposed experiment](README.md) · [Research desk](../../research/README.md)

A model can give more correct answers after reinforcement learning (RL). We want to know **what led to the improvement**. Four experiments illustrate why that is hard to tell. The scores below come from the authors. We checked the tables and available code. We did not rerun these models.

A **silent step** feeds a vector back into a model so it can continue without printing a word. A **written step** generates text. A model can use many steps to produce one answer. An **attempt** is a complete run that gives one answer. Keeping steps and attempts separate makes the results much easier to read.

## 1. Did the model get better at each step or use more steps?

[Latent-GRPO, Table 2](https://arxiv.org/html/2604.27998v1#S4.T2) starts with Qwen2.5-Math-7B. The researchers taught one version to solve problems with internal vectors, then rewarded successful attempts. A separate version learned to write out solutions. All three rows below are for the same AIME 2024 math benchmark.

| Version that attempted each problem | Reported accuracy for one attempt | Mean output positions per attempt |
|---|---:|---:|
| Silent reasoning after supervised training | 6.67% | 1,651 |
| Silent reasoning after further RL | 26.56% | 2,548 |
| Written reasoning after RL | 16.61% | 7,500 |

Compare the first two rows. The measured gain was 19.89 percentage points. The model also used 897 more positions on average. It may have learned a better calculation, when to spend more effort, or both.

Now compare the last two rows. The silent model used fewer positions than the written model even after its own solutions grew longer. Both statements are true because the comparison changed. Position counts alone cannot tell us how much time or money either answer cost.

**Our design choice.** Give all versions the same number of silent positions when we test the content of the first one. Check natural stopping separately. [Scoring limits, model versions and uncertainty](audit.md#latent-grpo--260427998v1)

## 2. If the model finds a solution, can it pick that solution?

[Rationale Distribution Distillation, Table 1](https://arxiv.org/html/2610.19871v1#S4.T1) trained a small GPT-2 model to produce different internal solutions to the same problem. The researchers generated **512 attempts per question**. They then asked two questions about those same attempts on MATH500.

- **How often is one attempt right?** Counting the fraction of correct attempts and averaging across questions gave **1.5%**.
- **How often is at least one of the 512 answers right?** The researchers could check each answer against the answer key. **43.4% of questions** had at least one correct answer somewhere in that set.

Suppose one question gets 511 wrong answers and one right answer. That question counts as completely solved by the second measure. Someone taking a random attempt gets a 1-in-512 chance for that question. The model has not shown it can identify the good attempt.

**Our design choice.** Use the answer key to learn whether any change could help. Separately measure a predictor that must commit before seeing the answers. [How attempts were counted](audit.md#rationale-distribution-distillation--261019871v1)

## 3. If we remove a silent step and the score stays flat, was it useless?

[SWITCH, Table 6](https://arxiv.org/html/2606.13106v2#S5.T6) let a Qwen3-8B model alternate between written and silent work. The researchers then **changed how the same trained model ran** on MATH-500. In one condition they skipped the silent block, including its opening marker.

With normal operation and with skipping, the paper reported **70% accuracy**. Yet **26% of extracted answers changed**. Some incorrect answers could have changed to other incorrect answers. Some fixes could have canceled losses. The totals do not tell us the breakdown.

In a separate calculation the paper included only problems the normal model got right after using a silent block. Accuracy on that selected group fell from 100% to 81% when the block was skipped. That group excludes every original mistake the intervention could have fixed. It measures vulnerability among selected successes.

**Our design choice.** Report both directions of change over the whole set. Count every originally correct answer we break. [Why the selection and other interventions matter](audit.md#switch--260613106v2)

## 4. How can RL learn if every attempt is identical?

[Dropout-GRPO, Table 3](https://arxiv.org/html/2606.10184v1#S5.T3) tested Qwen2.5-1.5B after it had learned to feed hidden states back for six silent positions. A group-based RL method compares attempts at the same problem. If every attempt is identical, they receive the same score and this comparison supplies no preference.

The researchers temporarily disabled a random subset of neural units for each training attempt. They kept that choice fixed within the attempt and replayed it when calculating the update. They switched the randomness off for evaluation.

On GSM8K arithmetic problems, the silent starting model scored **27.29%**. The fully deterministic RL version also scored **27.29%**. The version with dropout scored **29.01%**, up 1.72 points from the silent start. The authors used only one training seed for that baseline, so the reliability of the difference is unclear. The original model without this silent training scored **62.47%**. A gain over the silent start still left a large gap to the original model.

**Our design choice.** Before optimizing how to reward exploration, check that different available actions can actually lead to better outcomes. Keep a strong ordinary baseline in the eventual training comparison. [Why the seeds and data split limit this result](audit.md#dropout-grpo--260610184v1)

## What these studies justify

None of the comparisons above establishes a statistically significant advantage for continuous feedback itself. Some compare different budgets. Others lack the paired outcomes or repeated training runs needed to assess a difference. The two RDD percentages measure different quantities, so their gap is not a treatment effect.

The next useful question is narrower. **Given one trained model, one step budget and one answer, can extra information from the model help it choose a better first input?** [Follow a single question through that test](README.md).

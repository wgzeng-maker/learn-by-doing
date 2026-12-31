# Can we test a silent step without giving the result away?

**Make the first number the model has to write the one it was supposed to calculate silently.** Then ask for the remainder of the equation. This is a proposed way to test a first transition. We have not trained any of the branches.

## One example from GSM8K

Seven animals have five arms each. One more has fourteen arms. How many arms altogether? The two calculations are `7×5=35` and `35+14=49`. This example paraphrases [training row 69](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl#L70). It stays out of the proposed training and evaluation sets.

| Version | What happens before the final equation | What the model has to write next |
|---|---|---|
| Written reference | Generate `7*5=35` | `35+14=49` |
| Feedback | Feed the model’s own output vector back twice | `35+14=49` |
| Pause | Read two fixed period embeddings | `35+14=49` |
| Omission | Go straight to the final equation | `35+14=49` |

The three short versions receive the same text and targets. The model sees the problem throughout. It never receives `35`, `+` or `49` before it begins answering in the short versions. It must generate the entire equation on its own at evaluation. In the written version it has to generate the first calculation on its own too.

**What teaches the vectors?** During practice we score each successive token of the correct continuation, starting with `3`. The error on that first digit can flow through both vectors. We supply earlier correct tokens while training the later ones. At evaluation we supply none of them. This is the first move in a [Coconut-style curriculum](curriculum.md). [CODI-style distillation](distillation.md) would add a different signal, asking the student to resemble the internal state of a teacher that saw a written solution. We would first need a dependable teacher target.

## Why change the data?

After removing our previous examples, we examined 7,102 training problems. We found 3,514 where an integer result of the first line, absent as a literal number in the question and different from the final answer, appeared as an operand in a simple calculation on line two. **In 3,511 of these, that number was already printed in the line before the calculator tag.** Scoring just the expression after supplying that prose would reward copying. Predicting the entire line from scratch would avoid the problem too.

These are counts from a literal scan. A repeated number need not play the same role in the story. We cannot rule out exposure to the original training set during Qwen pretraining.

We found 717 cases with two verified integer calculations, the missing result as the first operand of the second calculation, and a final value matching the dataset. We excluded literal mentions of both results in the question. Five examples were set aside for software checks. We filtered the remainder to avoid repeated arithmetic facts, including inverses such as `35/5=7` and `7*5=35`, and similar wording under our [masked-trigram rule](data.md). The greedy filter kept 297. The proposed split uses 128 for practice, 32 to check whether the model can write the solutions and 128 for the eventual comparison. Nine are unused. This is an exploratory selection of relatively simple problems. We chose the split after examining pool sizes.

[Counts and indices](transition.json) · [Selection code](transition_audit.py) · [Second implementation of the split checks](verify_transition.py)

## Did the training signal reach both silent steps?

Yes, at initialization. On the five separate examples, both vectors received a finite nonzero gradient from **the first digit alone**. We compared the first prediction during supervised scoring with a second implementation that stops at the question and scheduled inputs, before seeing any solution. The same token ranked first on all 20 checks across four versions. The largest absolute difference in raw scores was 0.000239. The largest relative discrepancy in the feedback adapter gradient with and without a cache was 0.0057%.

These are software checks. Agreement does not mean the predicted token was correct. No weights changed, so there is no learning effect to test for statistical significance.

[Measurements](transition_check.json) · [Backward check](transition_probe.py) · [Training recipe](../recipe.md)

## Proposed next run

1. Start with Qwen3-0.6B and rank-eight adapters on the query and value projections. Teach it to write both equations on the 128 practice cases. Use the separate 32 to check format, arithmetic and free generation. If it cannot do the written version, stop and fix the task before interpreting a silent version.
2. Copy the same checkpoint **and optimizer state** to each of the four versions. Reuse the same practice set, order, update count, prompt, answer boundary and end criterion. Hold the two silent positions fixed for this test. The written reference gets extra supervision, so report its compute and supervised positions separately. A learned choice of when to switch is a later question.
3. On the untouched comparison cases, produce the full continuation without the reference. Primary outcome per case is a well-formed, completed, arithmetically correct final equation beginning with the expected intermediate value and ending with the correct answer. Report final answer alone, exact equation, acceptable reversed operand order, stop failures and output length separately. Several valid solutions can reach the answer. A different decomposition can lose this strict measure.
4. Compare feedback with **both** pause and omission on the same questions. A pause gives the network extra computation, even though its input embedding is fixed. Omission tests whether the question alone suffices. A win over both would justify investigating a learned pause and exchanging vectors between questions to see if their contents matter. The outcome alone could not establish what was stored in them.

## What could this size detect?

As a planning example, use a 10 percentage point observed gain and a two-sided exact paired test at 0.025 per control. If two versions disagree on 30% of questions, 128 comparisons have only a **38%** chance to clear those requirements for one comparison when the true gain is 10 points. For a 15-point gain that chance is **79%**. Passing both tests can be harder. This calculation assumes independent questions and one fixed pair of models. It ignores uncertainty from training. A small inconclusive result could not rule out a useful method.

Before training, fix the optimizer settings, written-readiness requirement, decoding limits, seeds, statistical rule and budget in an independently reviewed protocol. This page is a proposal. The feasibility checks involved no updates.

[Planning calculation](sizing.py) · [Other assumptions](sizing.json) · [Back to Step 1](README.md)

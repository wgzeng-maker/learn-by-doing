# Leading a latent reasoning project

[Technical notes and worked decisions](review.md) · [Practice cases](practice.md) · [Research desk](../../research/README.md)

**Which question did the experiment actually answer?** Two engineers can read the same paper, report the numbers correctly and recommend opposite experiments. Look at what each one held fixed.

## Where this project fits

Imagine an engineering agent debugging a failed build. It has seen the same failure before, buried under a different error message. Three things could make it better at the job.

| What improves? | What you would see | How you could tell |
|---|---|---|
| Reasoning now | It traces the error to a missing package. | Vary how much work it can do. Keep weights and clues fixed. |
| Recall | It finds a clue in an old report. | Give it the useful report or an unrelated report of equal length. Start fresh each time. |
| Lasting expertise | In a new codebase, it checks the right package even after the notes are gone. | Test old and new weights with the same fresh start. Switch back to see if the gain goes away. |

A single agent could do all three. A test that demonstrates one leaves the others open. The last row is our [long-term goal](../../README.md). **Our current experiment concerns the first row.** It asks what a trained model can use during a single answer. It only earns a place in the larger project if it helps us decide what to teach or retain.

## Lesson 1 · Which setting would you ship?

A team wants to enable a model's written thinking mode by default. The engineer says it solves **74 of 100** math questions. With the setting off, the model solves **54**. Would you approve the change?

First, find out how the engineers counted an answer.

### Follow one real question

In [our earlier test](../platform/protocol.md), we ran the same small model, Qwen3-0.6B, on each question twice. In one run the model could write a block of work before the final answer. In the other the software supplied an empty block. Both modes generated text. Both received the same question and instructions.

One question described 80 plants. Forty percent flower. A quarter of the flowering plants go on a porch. Each produces five flowers. How many flowers are on the porch?

There are 32 flowering plants, eight on the porch and **40 flowers**. Here is what the [saved predictions for question 5355](../platform/answers.csv) tell us.

| Setting | Final answer | Finished at token |
|---|---:|---:|
| Written thinking off | 40 | 141 |
| Written thinking on | 40 | 684 |

Each token is a small piece of generated text. The count includes the stop signal. If the system needs a **finished** response by token 512, one answer earns a point and the other earns zero. With room for 2,048 tokens, both earn a point. The two final answers agree. One arrives too late to count at 512.

### Now look at all 100 questions

We scored the same saved attempts twice. An unfinished answer earns zero. The model received no warning about the shorter deadline.

| Finish by | On, correct | Off, correct | Which scored higher? |
|---|---:|---:|---|
| 512 tokens | 6 | 54 | Off by 48 |
| 2,048 tokens | 74 | 54 | On by 20 |

**Only six of the 100 responses with thinking enabled finished by 512. All six were correct.** The short deadline exposed a completion problem. Looking only at finished responses would have given the losing setting a perfect score.

Both differences were statistically significant on these paired questions. We sampled each mode once on each question. We do not know how a fresh run or a model warned about the deadline would perform. [See the paired results and limits](review.md#case-1--what-did-the-deadline-change).

### Your decision

A customer needs answers within 512 generated tokens. An engineer suggests replacing written work with silent vectors because the long written answers missed the deadline.

**What would you ship today? What would you ask the team to prove before investing in silent reasoning?** Give a recommendation and one reason. Try it before opening the review.

<details>
<summary>Compare your reasoning with the lead's decision</summary>

Of the two settings we tested, I would use the empty block for this deadline, subject to a check on the customer's real workload. It finished 98 times and gave 54 correct answers. I would also test a cheap alternative, explicitly telling the model to finish within the budget.

The result motivates a search for a more economical way to reason. We have no silent arm in this experiment. Before paying to train one, I would ask for a comparison with concise text that charges for internal work too. If customers care about seconds, measure time on their hardware.

</details>

## Bring that skill to a paper

[Latent-GRPO, Table 2](https://arxiv.org/html/2604.27998v1#S4.T2) studied a different model, Qwen2.5-Math-7B. The researchers compared several trained versions on AIME 2024 contest math. A silent version continues by feeding a blend of candidate token vectors into the model. A written version continues with one text token at a time. Length counts positions in the output sequence, including silent ones.

| Version | Accuracy per attempt | Mean output length |
|---|---:|---:|
| Silent, after demonstrations | 6.67% | 1,651 |
| Silent, after further reinforcement learning | 26.56% | 2,548 |
| Written, after reinforcement learning | 16.61% | 7,500 |

**Did the silent solutions get longer or shorter?** Relative to their own starting point they grew by 897 positions. Relative to the written competitor they used 4,952 fewer positions. Neither comparison measures wall time. Statistical significance of the accuracy differences is unresolved.

Here is the consequential question. Did reinforcement learning teach the model a better operation at each step, or teach it when to work longer? Both can be valuable. They lead to different investments. [Try to separate them](practice.md#2--did-the-model-learn-a-better-operation).

## How to lead the next review

Ask the team to complete this sentence before starting a run.

> If we change ___ while holding ___ fixed, then a result of ___ would make us choose ___ over ___.

For [our current proposal](../review/README.md), both small predictors choose among the same three possible first steps. One sees the shortlisted tokens and their relative scores. The other also sees information from the model's hidden state that those token scores leave out. The language model, questions and number of silent steps stay fixed. Each predictor chooses before seeing any answer.

If the extra information cannot help us pick a better first step, we can stop funding this particular approach even if one of the three choices often works. If it helps, the next competitor is a simpler way of giving the model more information, such as widening the shortlist. That comparison still lies ahead.

## What to practice next

Each case is independent. Make one decision, explain the trade-off, then compare it with the review.

1. [Architecture](practice.md#1--what-crosses-a-step) · What extra information does a continuous vector carry?
2. [Experiment design](practice.md#2--did-the-model-learn-a-better-operation) · How can we separate better reasoning from longer attempts?
3. [Supervised training](practice.md#3--what-can-we-teach-without-an-ideal-vector) · How can a student learn a silent step nobody can demonstrate?
4. [Reinforcement learning](practice.md#4--what-actually-explored) · Where do distinct attempts first differ?
5. [Lifelong learning](practice.md#5--does-a-successful-pilot-serve-the-mission) · What durable skill would survive removal of the support?
6. [Lead the review](practice.md#final-exercise--lead-a-review-in-four-sentences) · Decide whether to pay for a training run.

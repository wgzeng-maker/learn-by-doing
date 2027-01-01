# Can a model tell when to change its first silent step?

[Engineering review](technical.md) · [What the papers actually tested](audit-guide.md) · [Research desk](../../research/README.md)

**We have a proposal and a worked example. We haven’t tested it on a language model yet.**

When a model writes a solution, it commits to one small piece of text at a time. Each piece is called a token. Some models can also work silently by blending several possible next tokens. Weiguo asked whether building each silent step out of familiar tokens helps a model learn at first, then limits what it can discover through practice.

I’d start with a model that already knows how to take silent steps. **Can information left out of the blend help it choose a better first step?** We can test that while keeping the language model’s weights fixed.

[How a silent step works](#what-the-model-does-today) · [What we would change](#the-first-experiment) · [What would justify another experiment](#what-would-persuade-us-to-keep-going)

## What the model does today

> A shop has seven packs of five pencils and seven loose pencils. How many pencils does it have?

A written solution might start with “Seven packs contain 35 pencils.” A model writing this out picks one token at a time. After each choice, the token goes back into the model as a list of numbers called its **embedding**. The model uses that input and the preceding context to continue.

The [released Llama model we would use](https://huggingface.co/DJCheng/LLaMA3.2-1B-Instruct-Latent-SFT-Top10/tree/58e69c152c3b404bd62057f848be20ed57e01fb0) has learned a second way to continue. It can feed a **blend** of ten embeddings back into itself. This gives it another step of computation without committing to a written word.

There are two lists of numbers here that are easy to confuse.

1. **What the model has.** After reading the question, the model produces a hidden state. It uses that state to score every possible next token.
2. **What the model sends back.** It takes the ten highest-scoring candidates and averages their embeddings, giving higher-scoring candidates more weight. That average becomes the next input.

Both lists contain 2,048 numbers. The ten candidates concern what comes next, long before the model gives its final pencil count.

**Why ten?** We inherited that choice. The [Latent-GRPO authors](https://arxiv.org/html/2604.27998v1#A2) say that using more tokens risked running out of memory during training. That gives us a practical reason for the limit. It leaves open how many tokens would actually be best for solving problems.

## Why change that blend?

Imagine two tokens whose embeddings are **(1, 0, 0)** and **(0, 1, 0)**. Blend them equally and you get **(0.5, 0.5, 0)**. Give either token more weight and the third number still stays zero.

Now imagine the model’s hidden state is **(1, 1, +1)** on one question and **(1, 1, −1)** on another. With these particular embeddings, the first token’s score is the first number in the state, and the second token’s score is the second number. Both scores are 1 on both questions. The blend comes out identical.

**What if that third number helps tell us how to continue?** The model might already use it another way, through attention. It might also be irrelevant. We would compare two small predictors. A sees what went into the blend. B also sees the part of the hidden state that the selected tokens miss.

![Two hidden states differ in their third number. Two token scores and the resulting blend are identical. A second predictor can also see the differing number.](first-step.svg)

This example gives the two questions identical token scores on purpose. Real questions may produce different shortlists. Predictor A could already have enough information to do well. That is why we need to compare B with A as well as with the original model.

## Why start with a model that has already been trained?

**Stage 1 teaches a starting skill.** Researchers used worked solutions to teach the model how to continue with internal vectors. In [one published comparison](https://arxiv.org/html/2510.15522v2#S5.T1), using vocabulary guidance during this training gave higher average accuracy than feeding back the raw hidden state. Removing the guidance at the start might make the skill harder to learn.

**Stage 2 rewards successful attempts.** [Latent-GRPO](https://arxiv.org/html/2604.27998v1#S4.T2) reported higher accuracy after reinforcement learning. On three of four hard benchmarks, the model also took more steps. The comparisons leave uncertainty about both statistical significance and what caused the differences.

That leaves a question about timing. Once the model has learned the skill, does the same restriction still help? Training several versions from scratch would be expensive. Our first experiment would keep the trained model fixed and change a single input. **This tests whether the existing model can benefit immediately.** It could miss a skill that only develops during further training.

## The first experiment

We need a change that can sometimes help, and a way to tell **when** to make it. A change that fixes one question might spoil the next. We intervene just once, at the first silent step, so we can trace any difference in the answer back to that one choice.

### 1. Find one change worth trying

We can check the final pencil count. We have no example of an ideal first silent vector. We don’t even know whether the model computes 35 at that point.

We can still measure how much probability the model assigns to the right answer at the end. On **32 separate practice problems**, we would work backward through the calculation and ask which changes to the first input would make the correct answer more likely. That calculation is called backpropagation. It tells us which numbers in that input we could raise or lower a little. We save those directions without updating the model’s weights.

Remember how changing the blend could never move the third number away from zero? We keep the part of each suggested change that reweighting the same tokens cannot produce. Then we look for one direction shared across practice problems. If one question benefits from increasing the third number and another from decreasing it, they still agree on **which number matters**. That is why we try both signs.

### 2. Try three versions of the same first step

With our three-number example, the choices look like this. These values come from the [adjustment code](feedback.py), rounded to three decimals.

| Choice | Vector fed back |
|---|---|
| Keep the blend | (0.500, 0.500, 0.000) |
| Turn one way, called + | (0.470, 0.470, +0.242) |
| Turn the other way, called − | (0.470, 0.470, −0.242) |

Both turns shrink the first two numbers slightly to keep the vector the same length. Otherwise we might be measuring the effect of feeding the model a stronger signal. Neither sign means “better.”

Start each run from the same question. If the budget were four silent steps, we would vary the first one and let the model compute the next three from there. Those later steps can differ because the first input changed. The step count stays fixed so a longer attempt cannot explain a win.

For this first test we would use arithmetic problems with an answer between 1 and 999. Each allowed integer fits into one token in this model. We can read off both the model’s top answer and the probability it gave the correct number. If the chance of 42 rises from 10% to 30% but 48 still wins, we have a training signal and a wrong answer. We keep track of both.

### 3. Teach two predictors when to make the change

The direction is now fixed. On a **separate set of problems**, we would run the model three times per question. Comparing those three outcomes provides examples for training the predictors.

Here are **two invented practice cases**. Both have the same two token scores. The extra number is the third number of the hidden state in the diagram. We deliberately made it useful here so we can see how learning would work.

| Case | Extra number | Keep | Turn + | Turn − |
|---|---:|---:|---:|---:|
| Q1 | +1 | 40% | 60% | 10% |
| Q2 | −1 | 40% | 10% | 60% |

Each percentage is the probability assigned to that question’s correct answer **in a separate run**. Turning + raised that probability by 20 percentage points on the first question. On the second, the same change lowered it by 30 points.

- **Predictor A** sees the two tokens and their relative scores. The two cases look identical to it. Across them, either turn hurt on average.
- **Predictor B** sees the same information and the extra number. It has a clue that distinguishes the two cases. It can learn to prefer different turns.

Both predictors get the same choices. B can use the extra number only to pick one of the three inputs. **The language model still solves the problem.** The predictors never output a pencil count.

### 4. Make the choice before revealing the answer

Now give both predictors the pencil problem. Suppose the extra number is +1. Our [prediction code](worked_example.py) calculates two choices from the invented practice rows. **A keeps the blend. B chooses +.** The code makes these decisions without seeing the answers below. [Inspect the calculation](technical.md#predict-on-the-pencil-question).

<details>
<summary>Reveal the pencil answers and see how the same decision could fail</summary>

The correct answer is 7 × 5 + 7 = **42**. The answers below are invented. Each row describes a different possible outcome of the same choice.

| What happens on the pencil question | A keeps the blend | B chooses + | Unused turn − |
|---|---:|---:|---:|
| The practice pattern holds | 48 | **42** | 35 |
| The practice pattern reverses | **42** | 48 | 35 |

In either case, someone with the answer key could find 42 among the three attempts. B helps in the first case and hurts in the second. Counting “42 appeared somewhere” would give the two cases the same score and hide the difference we care about.

</details>

**A predictor that fixes the pencil problem can still make the system worse overall.** During development we can compute the three outcomes once and hide them until the predictors commit. We count only the result each predictor selected. A deployed system would run just the selected continuation.

## What would persuade us to keep going?

We reserved eight arithmetic questions to check the software and set the step count, 32 to find the direction and **92 to compare the predictors**. For each round, fit both predictors on 69 of those 92 questions and hide the other 23 answers until scoring. Rotate the groups over four rounds so that each question gets scored once. [How we screened the questions for prior exposure](technical.md#which-questions-can-we-use)

First ask whether either turn could fix at least five of the original model’s mistakes, even with the answer key. If fewer than five are fixable, no predictor can meet our target with those choices.

Then count fixes **and** damage. B needs at least five more correct answers overall than A and at least five more than the unchanged model. Fixing eight mistakes and spoiling four good answers yields only four. B also has to beat A in at least three of four rounds and raise the average probability of the right answer against both rivals. [Full stopping rules](technical.md#budget-and-stopping-rules)

Five is an engineering threshold for spending more time. It carries no guarantee of statistical significance. We would check simpler explanations, including whether using more than ten tokens works just as well, and require a larger independent test for a reliable gain.

**My recommendation.** First verify that our software reproduces the released model’s ordinary behavior and that we can measure how its answer depends on the first input. That check needs a separate budget decision. I would defer a full training run.

Even if B wins, we still need to test when to give the model more freedom. The [later training comparison](technical.md#when-should-the-extra-path-open) would give one model that freedom from the start, another only during reinforcement learning, and a third neither. A fourth would lose it after the first stage to reveal how much it had come to depend on it.

[Check the example and the exact procedure](technical.md#what-happens-on-one-question) · [Read the evidence behind the design](audit-guide.md)

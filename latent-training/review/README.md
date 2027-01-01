# Can the model choose a better first silent step?

[Technical walkthrough](technical.md) · [Why these papers matter](audit-guide.md) · [Research desk](../../research/README.md)

**Proposal only.** We checked the data and the math. We haven’t run this experiment.

Weiguo’s question is whether **learning from demonstrations** in Stage 1 could limit what a model discovers through **reinforcement learning** in Stage 2. I’d start with a [model that has finished Stage 1](https://huggingface.co/DJCheng/LLaMA3.2-1B-Instruct-Latent-SFT-Top10/tree/58e69c152c3b404bd62057f848be20ed57e01fb0).

## What I’d test first

> A shop has seven packs of five pencils and seven loose pencils. How many pencils does it have?

The model reads the question and uses its **hidden state** to score possible next tokens. It blends the vectors representing its top ten tokens, giving more weight to higher scores. Feeding that blend back lets the model take a **silent step** without writing a word.

Can a clue missing from those ten scores tell us when to adjust the vector going back in?

**1. Find a direction.** Freeze the model’s weights. On 32 practice problems, work backward from the correct answer to see which way to turn the first vector to increase that answer’s probability. Look for a direction that recurs.

**2. Try three inputs.** Change the first vector fed back, keeping its length and the number of silent steps fixed.

| First vector fed back | Invented answer for the pencil example |
|---|---:|
| Original blend | 48 |
| Turn it slightly one way | **42** |
| Turn it the other way | 35 |

The shop has 7 × 5 + 7 = **42** pencils. **Could we pick the helpful turn before seeing any answer?**

**3. Train two predictors** on other questions using the outcomes of all three choices. Each predicts how much each turn will help. On a new question each picks one input, keeping the original if neither turn looks helpful.

- **A** sees the ten tokens and their relative scores.
- **B** also sees the part of the hidden state those scores miss. It uses that information solely to choose among the same three inputs.

[See exactly what changes in the vector](technical.md#one-adjustment-in-three-numbers) · [Follow the two predictors](technical.md#what-happens-on-one-question)

## How we would decide

Across 92 questions, B must get **at least five more answers right** than A and at least five more than the unchanged model. Fixing eight mistakes and spoiling four correct answers falls short. Passing the [checks](technical.md#budget-and-stopping-rules) would justify a larger test. Statistical significance and the best training recipe would remain open questions.

<details>
<summary>Why start here, and what would come next?</summary>

[Latent-SFT](https://arxiv.org/html/2510.15522v2#S5.T1) reported better supervised results with vocabulary guidance than with direct hidden-state feedback in one comparison. [A different study](https://arxiv.org/html/2608.31069v1#S3.T1) reported that a freer method found more solutions across 32 attempts while getting fewer answers right on a single try. Statistical significance for these contrasts is uncertain.

That’s why we keep the trained model and ask for one useful decision. A positive result would tell us that B can use the extra clue to pick a better first step. A failure could mean that these two turns rarely help, or that B cannot tell when to use them. If a simpler change works just as well, use it. If the extra information helps on independent problems, the [later training comparison](technical.md#when-should-the-extra-path-open) would test when to let the model use it.

</details>

<details>
<summary>Where did the questions come from?</summary>

We discarded our first selection because 92 of 100 questions also appeared in a public supervised training file. We screened a replacement set of 100 arithmetic problems. Eight are for checking the software. The other 92 are for comparing predictions. We fit each predictor on 69 questions and score it on the remaining 23. Four rounds give each question one turn in the scoring group. The 32 problems for finding the direction stay separate. [Selection rules and remaining risks](technical.md#which-questions-can-we-use).

</details>

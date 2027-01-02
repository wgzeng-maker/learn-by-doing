# Can we teach a model to use a silent step?

[Where we left off](../research/discussion.md)

[AVTR and GFNet in pictures](lead/avtr.md) · [Training and routing details](lead/avtr-review.md)

[How do we know silent reasoning helps?](lead/skill.md) · [Evidence and evaluation design](lead/skill-review.md)

[When should we teach switching?](lead/switching.md) · [Compare prior training recipes](lead/switching-review.md)

**[Start with one question](review/README.md) · [Check the worked example](review/technical.md#what-happens-on-one-question) · [Technical review](review/technical.md) · [Research desk](../research/README.md)**

A trained model can keep working without writing a word. It feeds a blend of ten possible next tokens back into itself. Does its hidden state contain a clue about when to change that blend? The teaching guide follows a pencil problem and shows how the same change can fix one answer and spoil another. The example uses invented outcomes. The experiment on the language model remains a proposal.

**[Learn to read published scores](review/audit-guide.md) · [Inspect the four-paper audit](review/audit.md)**

[Lead a research review](lead/README.md) · [Practice five decisions](lead/practice.md) · [Check the evidence](lead/review.md)

## Earlier training plan

[Follow one example](recipe.md) · [Review the implementation](recipe-settings.md) · [Step 1 results](platform/README.md)

We retained Qwen3-0.6B as a possible curriculum baseline. The [first-digit check](platform/first-step.md) shows a signal reaches two silent vectors. We have not tested whether training with those vectors helps.

Earlier puzzle pilot. Can a model work out which possibilities belong together, keep that information in a hidden vector, then use a later clue to answer correctly?

Imagine two puzzles. In both, the fish and dessert could each be in house 1 or 3. In one puzzle they go together. In the other they go in opposite houses. Now we reveal that the fish is in house 1. **Which house has the dessert?** Remembering the two possible numbers alone is useless.

This is one small part of [learning from experience](../README.md). Before we try to turn a useful internal representation into lasting expertise, we need evidence that the model uses it.

## Decision log

**Pause the two extra lessons at this budget.** Across eight training runs, adding lessons about locations and pairings corrected zero mistakes. The difference in answer loss was statistically inconclusive. Both models already had silent steps. [See the comparison and check the numbers](evidence.md).

**Deferred puzzle proposal.** Teach the model to write both possible layouts before it sees the last clue. Can it do that on new puzzles and get all four answers right more often than a model trained to give answers directly?

If the written version struggles too, check the task and training budget. If it works, replace one written step with a vector, a learned pause or nothing. Keep access to the original rules identical. [Compare the five training options](options.md).

## What needs to work together?

| Sol 6.2 report | What could go wrong across components? |
|---|---|
| [Data, preprocessing and loss](data.md) | Many labels per puzzle can still leave each output with very little practice. |
| [Architecture and gradients](feedback.md) | A reader can extract information that the model bypasses when answering. |
| [Optimizer and regularization](optimizer.md) | Our 5% warmup reached full speed on the first of 16 updates. |
| [Training schedule](schedule.md) | Hiding a step removes teaching signals. Resetting AdamW at the same time changes the comparison. |
| [Evaluation and cost](evaluation.md) | A faster answer has little value if the model never learned the task. |

## How we run the project

Weiguo sets the research direction. Codex leads research and engineering, reconciles the reports and maintains the [research desk](../research/README.md). Specialist agents investigate individual components and review each other’s assumptions.

For each proposed change, use [the handoff](handoff.md). Keep one decision active. A component report can suggest a test. The desk tracks status and this log explains each choice. Keep [learned switching](../latent-switching.md), reinforcement learning and long-term memory updates open for later.

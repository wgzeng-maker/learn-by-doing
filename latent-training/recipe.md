# Teaching a language model to reason silently

**We want a better starting point for reinforcement learning.** A model might score higher after supervised practice and still learn less from the same RL budget. We need to measure both.

| Where we are | What happens | What counts |
|---|---|---|
| **Step 1 · Feasibility** | Check an existing model, the data, the training signal and cost. | Can we run a fair experiment? |
| **Stage 1 · Supervised practice** | Gradually remove written work and let the model use its own vectors. | Does that help beyond giving it extra time to compute? |
| **Stage 2 · Reinforcement learning** | Let the model try different strategies and learn from the outcomes. | Which starting point leads to better answers for the same budget? |

[Step 1 results](platform/README.md) · [Full schedule and implementation](recipe-settings.md) · [Stage 2](recipe-settings.md#stage-2-implementation-plan) · [Research desk](../research/README.md)

**Status.** Step 1 prepares for Stage 1. We have tested the wiring. The schedule below is a proposal. No weights have changed in this study.

## What does “gradually” mean?

Seven animals have five arms each. Another has fourteen. How many arms altogether?

| During practice | First calculation | What the model must write next |
|---|---|---|
| Begin | Write `7*5=35` | `35+14=49` |
| Halfway | On half the problems, feed two of the model’s own vectors back in place of the first calculation | `35+14=49` |
| Finish the first transition | Use two silent steps on every problem | `35+14=49` |

The error on the first digit, **3**, can teach both silent steps. We never specify what the vector for “35” should look like. Two other versions get fixed pauses or skip the first calculation. A fourth keeps writing both calculations. [See the four versions side by side](platform/first-step.md).

## Who controls the pace?

The program checks **32 separate problems** after each pass through 128 practice problems. The final 128 comparison problems stay sealed.

1. Start removing written work after two consecutive checks with at least 28 valid responses and 16 correct worked solutions. Stop if the third pass ends without meeting that rule.
2. At the halfway point, require at least 24 valid responses and 12 correct equations from each version. If any falls short, everyone repeats once. Stop if any version misses either target again.
3. Finish one matched pass and compare all four versions on fresh problems.

These thresholds are suggestions. [See the schedule in code](platform/pace.py) or [step through a simulated run](recipe-settings.md#what-controls-the-pace). We track training losses throughout. A drop in average loss can simply mean we removed difficult words from the target, so it cannot decide when to advance on its own.

## How does the model recognize the mode?

**Use markers from the start.** Our first check reuses Qwen’s `<think>` and `</think>` tokens. The program supplies both in the short versions. The same opening marker appears before written work, so it cannot tell the model which type of block comes next.

**Test a mode signature separately.** Add a learned vector to every silent input, starting at zero. A cue at the opening marker could give advance notice. [Our five-example check](platform/signature.md) showed why the size of the cue matters. [Learning when to switch](../latent-switching.md) is a separate decision.

## What would change our minds?

First give the model one real choice, **skip the silent block or take two steps**. Then give the same RL procedure three starting points. One gets written practice, one gets latent practice, and one skips task-specific practice. Compare at equal RL budgets, then include the cost of preparation. If latent practice saves no compute and produces no better answers, revisit it.

[Training settings, losses and Stage 2 design](recipe-settings.md) · [Five ways to teach a silent step](options.md)

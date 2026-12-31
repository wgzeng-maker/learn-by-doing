# How long would the first training experiment take?

**Learning guide · 1 minute**  |  [Technical review and calculations](costs.md)

**Allow roughly two hours of CPU time for the model work in Stage 1.** We timed small pieces and projected the total. We have yet to run the full trainer. This estimate excludes setup, saving the model and Stage 2.

## Why isn’t there one number?

Imagine teaching 128 problems and making one weight update after every four problems. That gives **32 updates per pass**. If the first check shows the model needs another pass, we spend 32 more updates. After the model splits into four versions, repeating one round costs 128 more updates.

| If all four versions eventually pass | Proposed weight updates in total | Estimated time on this CPU |
|---|---:|---:|
| They advance as soon as allowed | 320 | 1 hour 41 minutes |
| They need every allowed repeat | 480 | 2 hours 20 minutes |

**A detail worth watching.** Checking answers takes roughly 40–44% of that time. A faster way to train might save less time than you expect if checking answers stays slow.

**My recommendation.** Use the CPU for the first small comparison. Before running many versions, benchmark a GPU on both practice and checking answers. A fivefold speedup would cut these estimates to 20–28 minutes. We haven’t measured that speedup or rented a GPU.

[Follow one training example](../recipe.md) · [Check the estimates](costs.md)

# Step 1 · Can we start from a model that already reasons?

Weiguo proposed trying a pretrained reasoner and a standard math dataset before training another teacher. The earlier puzzle proposal is deferred. This step covers inference and backward checks only. There are no optimizer updates or rentals.

The ongoing screen compares the same Qwen3-0.6B checkpoint with thinking enabled and disabled on a fixed sample of 100 GSM8K training questions reserved for development. The official test set stays untouched.

[Living training recipe](../recipe.md) · [A worked example and the first-digit gradient check](first-step.md)

**First decision.** Keep the two-step curriculum as the first candidate. A [teacher check on 100 fresh questions](equation-results.md) missed our threshold. Before any training, we also found that the [fixed answer phrase dominated the initial gradient](balance-results.md). These are reasons to change the setup. We still need to measure actual learning.

[Protocol](protocol.md) · [Data](data.md) · [Backward checks and failures](mechanics.md) · [Teacher check](teacher-results.md) · [Reproduce](reproduce.md)

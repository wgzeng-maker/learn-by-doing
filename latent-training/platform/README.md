# Phase 1 · Can we start from a model that already reasons?

Weiguo proposed trying a pretrained reasoner and a standard math dataset before training another teacher. The earlier puzzle proposal is deferred. This phase covers inference and backward checks only. There are no optimizer updates or rentals.

Compare the same Qwen3-0.6B checkpoint with thinking enabled and disabled on a fixed sample of 100 GSM8K training questions reserved for development. Keep the test set untouched. Check the mechanics of a curriculum and hidden-state distillation separately. Include the controls and the cost of the next decision before choosing either method.

[Protocol](protocol.md) · [Data](data.md) · [Backward checks and failures](mechanics.md) · [Teacher check](teacher-results.md) · [Reproduce](reproduce.md)

# Which parts of the training signal reach the model?

The [independent reviewer](review.md) asked whether we might be teaching a format instead of a solution. This is an exploratory follow-up at initialization. The aim is to remove a preventable confound before proposing any updates, without selecting loss weights based on held-out scores.

Use the same two projected inputs, a second initialization (702), single-example passes and float32. Take the first eight candidates from Random(5012).sample applied to the ordered pool after removing the first 50 and the 100 [teacher diagnostics](teacher-plan.md). Record two groups of four in order. Check all adapter and projector weights. Omit the final teacher solution line. Only the hidden target uses the teacher in this diagnostic.

Split the student cross-entropy gradient into three additive contributions, each divided by the total number of supervised tokens per question.

1. The text prefix that the runtime could supply.
2. The integer.
3. The end of the answer.

Report L2 norms, the ratio of the prefix norm to the combined number and stop norm, and the angle between those two gradients as a cosine. Also compare the masked loss, averaged only over the integer and stop, with the matching gradient, unweighted and at the published Llama coefficient of 20. We do not assume that coefficient is right for Qwen. A gradient contribution can reinforce or cancel another one. Norm ratios are not shares of learning.

Use both the original cache and full recomputation for the masked and matching objectives. Keep the 0.5% engineering tolerance on the full gradient vector for each of two parameter groups, each loss and each row. Check the split sums against a direct pass. Check two groups of four by averaging gradients across questions before taking norms. The per-example loss normalization is deliberate. Record all failures. There is no optimizer step, teacher text update or learning claim.

Separately recheck the worst six-step row with a high-precision reference before considering that length. Compare both float32 paths to the same reference. This can locate disagreement at initialization. It does not establish which recipe will train best.

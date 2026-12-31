# Follow-up to an unexpected gradient mismatch

These checks are exploratory engineering diagnostics. We discovered the mismatch after setting up the screen. No test set or model update is involved.

The released methods use different numbers of hidden inputs and different transformations. A two-step raw input passed a cache comparison. Six projected inputs failed on all three initial training examples. Comparing these outcomes directly confounds the transformation, loss and number of steps. Preserve the failed results.

## What we change

1. **Precision.** Recheck the first failed example at six projected steps in float64, computing RMS normalization in float64 as well. If the discrepancy shrinks sharply, finite precision is implicated. A persistent discrepancy would point to our implementation.
2. **Length.** Use the same projected input, objective and starting weights with two steps instead of six on the original three questions. This checks whether shorter feedback is more numerically stable.
3. **Input scale.** In a separate six-step test, multiply each projected input by the mean root-mean-square size of the base token embeddings. This fixed, label-free choice is inspired by [SpiralThinker §3.2.3](https://arxiv.org/abs/2511.08983) and [Look Ahead, Speak Once, Eq. 1](https://arxiv.org/abs/2612.15943). The initial projector ends in LayerNorm and has output RMS near 1, much larger than a typical embedding. No sweep for a favorable multiplier.

## What we check

Compare full recomputation with reuse of the prefix through the stock differentiable cache. Error is the L2 norm of the difference divided by the norm from recomputation, floored at 1e-12. Keep the 0.5% engineering tolerance for all checked matching-loss slot gradients and student logits. Include sampled parameter gradients of both matching and student answer losses as an additional safety check. Report gradient direction separately, since a discrepancy in size can be compatible with similar directions.

Matching the two implementations says nothing about reasoning quality. The numerical check can reject an implementation for our small pilot. It cannot reject the published method. Keep a simple uncached reference even for variants that pass.

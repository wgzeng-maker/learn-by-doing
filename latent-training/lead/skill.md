# How can we tell whether silent reasoning helped?

[Technical review and checked data](skill-review.md) · [How to teach switching](switching.md) · [Research desk](../../research/README.md)

**Keep the staged curriculum as a candidate. Save a checkpoint before changing stages.** At every change, check two things. Can the model still follow a fact that changes the answer? Does its silent work help it do so? Validation loss alone can miss the distinction.

## One answer, several ways to get there

If you ask for a drawing, you can inspect the drawing. Suppose instead you ask which chair is nearer the window. A model could answer immediately, imagine the layout, reason in words, or do both. Every path can end with the same word, “left.”

In [AVTR](https://arxiv.org/pdf/2611.24161v1#page=5), researchers trained an internal visual representation, then forced all four approaches on each training question used for routing. They scored repeated answers. Comparing approaches taught the choice. Comparing attempts within one approach helped train its execution. The model kept the visual representation at inference and discarded the image generator.

That is the useful analogy for us. We can grade the answer while leaving the model free to invent how it works silently. AVTR also had visual targets for practice. We have no equivalent picture of a correct mathematical thought.

## What can we measure without reading a thought?

Imagine a shop has four boxes of six pens and sells five. It has **19** left.

1. **Change something that matters.** Make it five boxes. The answer should become **25**. Change only the shop’s name and it should stay **19**. Score whether the model gets both versions right.
2. **Test what the hidden state contributes.** Swap in part of a state from a different problem whose subtotal is 30 and whose final answer is 68. If the shop now reports **25**, it behaved as if it used 30 and subtracted five. Copying the other answer gives **68**. Ignoring the swap could give **19**.
3. **Check simpler explanations.** Try an unrelated state carrying the same subtotal of 24. The answer should stay **19**. Try random directions. Separately, train a model with the same number of pauses to test whether extra computation alone suffices.

The shop is an illustration. We do not know which silent step, if any, contains the subtotal. Search for a useful part of the state on development examples, then lock the choice before evaluating it elsewhere.

In a [published arithmetic study](skill-review.md#recount-of-published-arithmetic-predictions), I counted 564 of 856 swaps that produced the predicted result on one model. Five copied the donor’s answer. The difference from random swaps was statistically significant. The researchers tested problems the model already solved, and reuse was much less frequent in two other models.

## Why check before and after a transition?

In a [graph reasoning study](https://arxiv.org/pdf/2607.06648v3#page=16), ordinary accuracy rose across one change in training. Yet the number of questions answered correctly **both before and after a decisive fact changed** fell from 220 to 128 out of 405. The authors found a statistically significant drop on a related measure of responsiveness. The finding concerns that training setup.

My recommendation is to try the next stage briefly on a copy. If ordinary accuracy improves while the model increasingly ignores decisive facts, investigate the transition before committing more compute. If both hold up, compare with the simpler alternative at the same cost. We have yet to validate this rule on our model.

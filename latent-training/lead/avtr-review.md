# AVTR and GFNet · What trains, what stays fixed, what transfers

[Illustrated guide](avtr.md) · [Hidden skill evidence](skill-review.md) · [Research desk](../../research/README.md)

**Scope.** This reading note compares mechanisms. The shelf label and bird are illustrations. There are no new model runs, performance claims or changes to the active experiment.

## AVTR in the authors’ stage numbering

In [§3.1 and Figure 2](https://arxiv.org/pdf/2611.24161v1#page=3), the vision-language model takes the scene, a prompt and 64 learnable query vectors. Think of the queries as 64 input slots. Their starting values are learned parameters shared across examples. The **output** hidden states at those slots vary with the input. The model computes the block in one forward pass. It does not feed back the previous final state 64 times.

| Stage | Inputs and supervision | What updates |
|---|---|---|
| 0 · Replay | Photo plus caption or reconstruction request. Visual target is the original photo. | Queries, connector and generator. The language and vision backbone and visual autoencoder stay fixed. |
| 1 · Reflection | Scene plus question. Replace the whole-image target with the relevant crop or a supporting video frame. | Same trainable components as replay. The backbone already conditions its outputs on the prompt even while frozen. |
| 2 · Imagination-guided SFT | Put visual queries between special tokens before the answer on examples with targets. Score discrete response tokens and the visual objective. On target-free examples skip the query block and visual loss. | Update the vision-language model, queries and connector. Freeze the generator and visual autoencoder. |
| 3 · Adaptive routing | Collect attempts under all four forced paths. Supervise the two gates using relative route performance and cost. Use within-route GRPO for content. | The gate loss scores the forced choices. The GRPO loss masks the gate tokens and continuous query positions. A masked position can still influence downstream losses. |

**What “reconstruct” means.** The generator receives a noisy encoding of the target and a conditioning signal from the query states through the connector. It learns to predict a flow direction in the autoencoder’s latent space ([Eq. 1](https://arxiv.org/pdf/2611.24161v1#page=4)). The visual objective compares that prediction with a known direction. It never supplies an ideal vector for each of the 64 positions. This also differs from matching a hand-labeled feature map. During stage 2, the response loss and 0.2 times the visual loss are added on examples with targets. Gradients can flow through a frozen generator to train its inputs. The generator, connector and autoencoder are removed at inference.

**How relevance enters.** [Appendix C](https://arxiv.org/pdf/2611.24161v1#page=17) describes a separate data preparation step. Use a labeled box or temporal interval where possible. Otherwise Qwen3.5-27B proposes a region or interval. The same model family verifies evidence against the reference answer. Score the base model with and without that extra crop or frame. Retain wrong-to-right changes on exact-match or multiple-choice tasks and positive temporal overlap gains on temporal grounding. This selects promising teaching examples. It cannot establish that the trained model later used the internal state. For that distinction see [Table 10](https://arxiv.org/pdf/2611.24161v1#page=19), which changes the visual state at inference.

## Two gates, four paths

The first token decision is between `<imagine>` and `</imagine>`. After the selected visual computation or skip, the second decision is between `<think>` and `</think>`. The closing tokens in these decisions signal a skip. The text decision can therefore depend on the visual states just computed. “Direct” still has access to the original visual input. All four paths produce an answer.

In [§3.3](https://arxiv.org/pdf/2611.24161v1#page=5) and [Appendix A](https://arxiv.org/pdf/2611.24161v1#page=16), the authors force four attempts per route on each routing question. Subtract a route cost from the fraction correct, then apply a softmax over the four routes to set gate targets. The costs for direct, visual, text and both are 0, 0.01, 0.04 and 0.05. Content updates use each attempt’s answer reward minus the mean for that route. Uniformly correct or uniformly wrong attempts within a route provide zero relative content signal. Forced exploration happens in training. Deployment executes one path. These costs and the fixed visual-first order are design choices.

## Why GFNet alternates

[GFNet §3.3](https://arxiv.org/pdf/2201.03014v2) trains image encoders and a classifier on a global view and random crops. It then holds them fixed while training the patch policy. Finally it freezes the policy and fine-tunes recognition on selected crops. Section 4.1 contrasts confidence on the correct label after the selected patch with expected confidence after a random crop. This matters when almost any crop helps. A frozen chooser’s weights stay fixed, although its decisions can change if the features it receives change.

## When to pause or repeat a phase

Adaptive reasoning describes deciding how to reason at runtime. An **adaptive curriculum** adjusts training based on observed progress. Robotics calls the composition problem **skill chaining**. We use “transition competence” descriptively. Our [proposed checks](skill-review.md#proposed-low-cost-decision-procedure) would guide the following decisions.

| Pattern on held-out development problems | What to check before the next iteration |
|---|---|
| Silent-only accuracy rises while sensitivity to answer-changing edits falls | Pause. Compare with the previous checkpoint, answer-preserving edits and direct answering. Investigate shortcuts before adding more steps. |
| Both modes work alone, but switching spoils more answers than it rescues | From identical prefixes compare switching with staying, separately by direction and remaining cost. Try targeted transition practice if the deficit persists. |
| Forced routes succeed on different cases, but the selector loses to a fixed route | Check repeated draws and compare with random selection at the same frequencies. Look for predictive information available before the choice. |
| The selector changes which states the model encounters | Try a short reader update on those states with the selector frozen. Test against an equal-budget continuation and remeasure the realized choices. |

Before each iteration set a cost cap, a minimum worthwhile improvement and an acceptable regression margin. Pause to compare paired accuracy, completion and cost on the same cases, including a transfer set. Use uncertainty across problem families and independent runs. If the target is met and the safeguards hold, stop and confirm once on fresh data. If the estimate is inconclusive, diagnose the uncertainty or stop at the cap. If performance degrades, restore the earlier checkpoint and change one suspected cause. No universal numeric threshold follows from these papers.

## Open questions from the reading discussion

**Simpler alternative raised by Weiguo.** [Section 2](https://arxiv.org/pdf/2611.24161v1#page=3) acknowledges crop, zoom and re-encoding tools. I found no matched comparison in [Appendix B](https://arxiv.org/pdf/2611.24161v1#page=16) against a separate question-conditioned crop selector using the same backbone, source resolution and inference budget. The extra crop in Appendix C is used to select training examples with reference-answer access. A deployed crop selector would have to find it unaided. A fair comparison would include selection and re-encoding time and report training cost separately.

**Prompt continuity raised by Weiguo.** Stages 0 and 1 share the visual query mechanism. They change both the prompt and target. From stage 1 onward, the model receives the task question. This design is compatible with a smoother transition. The paper does not isolate the effect of prompt continuity.

**Proposed analogy from Codex.** A candidate clue for general reasoning might be a hint that helps the student across repeated attempts. Check against no hint and a length-matched irrelevant hint, exclude answer leakage, and repeat the comparison on fresh problems without supplying hints at deployment. Keep the data used to select clues separate from evaluation. Which objective would teach a model to produce the useful information remains open. [Discussion record](../../research/discussion.md)

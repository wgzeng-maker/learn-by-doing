# Feasibility screen · frozen before generation

**Decision.** Can we use one existing checkpoint and the same examples to study how a model learns a silent step? Weiguo asked to check existing resources first. This is a local inference and gradient study. No parameter updates, GPU purchases, teacher training, or test-set selection.

## What goes into the model

Use post-trained [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) in float32 and [GSM8K](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data). Draw 100 zero-based training rows with Python 3.12 and random.Random(1729).sample(range(7473), 100). Freeze these as development only. The [data audit](data.md) excludes three near matches as well. Never feed reference answers to the generator. Checkpoint exposure to public questions is unknown.

Use a single user turn with the question followed by two newlines and “Put only the final numerical answer in your response, in the form `\boxed{number}`.” Here the displayed backslash is a single character. No demonstrations. Qwen’s template leaves the assistant turn open in the on condition and supplies an empty thinking block in the off condition. Score only the final response. Check actual tag usage and lengths. These are two textual modes. Neither uses continuous feedback.

Use one sample per question per mode, the same per-question random stream (seed 41000 + source index), temperature 0.6, top-k 20, top-p 0.95 in both, no repetition penalty. Match the on-mode recommendations for both to hold decoding fixed. The off-mode card recommends different settings. Allow at most 2,048 generated tokens in either mode, including EOS. The cap is a local budget, much shorter than Qwen’s recommended maximum. Retain lengths and stop reasons. Compute an additional 512-token result by requiring completion by then.

## What counts

Primary outcome is correct numeric answer within budget, out of all 100. Count truncation, malformed output, unclosed thinking or no parse as incorrect. Use the last numeric box, otherwise a standalone numeric response. Accept unambiguous currency, thousands separators and exact decimals. Record a boxed-only sensitivity. No use of the last number in a rationale. No manual repairs. Compare on and off correct counts, both discordant counts, a two-sided exact paired test (0.05), and a paired 95% percentile bootstrap interval over questions (20,000 draws). A single decoding seed per question misses sampling uncertainty. Length and throughput are descriptive and costs include the thinking block.

## How to interpret it

Treat 50/100 correct with at least 90/100 finished, parseable responses in one mode as a pragmatic usability floor for this screen. For evidence favoring on-mode generation require a gain of at least 10 points, a positive lower interval bound and a significant paired test. These cutoffs are engineering choices. An inconclusive result does not imply equivalence. If over 10% of a mode hits the cap or fails parsing, diagnose that limitation before considering a larger model. If neither mode reaches the accuracy floor despite reliable completion and extraction, check the 1.7B alternative before proposing training. A verbal advantage alone cannot establish the benefit of silent vectors or the quality of intermediate steps.

Before proposing a recipe, test suffix gradients with and without reinjection, a matched pause, pre-answer alignment, detached teacher targets, and student gradient flow through a projector. Use separate training-pool examples. Verify that a cached implementation agrees with an uncached reference. Report costs separately for this check and any proposed run. The next experiment must control for the effect of an extra computation step. Keep teacher costs explicit.

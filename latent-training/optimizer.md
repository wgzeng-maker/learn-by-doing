# How much did the adapter learn in 16 steps?

The pilot used AdamW at a flat 0.0001 for adapters and learned inputs and 0.001 for the separate readers. We used no dropout. The planned warmup lasted one step, so training started at full rate. Weight decay was 0.01, which by itself would shrink a model weight by about 0.0016% over 16 steps. Model gradients exceeded the norm cap of 1 on all 512 steps. Reader gradients stayed below it. AdamW largely cancels uniform gradient scaling on its first step.

The first LoRA factor gets zero task gradient on step one because the second starts at zero. Across eight lesson checkpoints, putting the first factor back at initialization while keeping the second fixed changed the fitted attention-weight update by a median of 3.28% in norm. The first factor may have contributed little to predictions at this budget. LoRA+ motivates testing separate factor learning rates. [Pilot evidence](evidence.md) · [LoRA+](https://proceedings.mlr.press/v235/hayou24a.html)

Restore the initial first factor in the saved models and rescore the same development puzzles. A material change in choice loss or paired answers would show that the small weight difference mattered.

— Sol 6.2, optimization and regularization · Edited by Codex · [Decision log](README.md)

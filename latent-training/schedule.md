# First curriculum transition

Coconut replaces a growing prefix of written steps with continuous inputs. Those steps stop supplying token targets. The remaining steps and answers teach the hidden inputs. The paper describes resets at stage changes. The pinned loop recreates AdamW every epoch when enabled, and ProsQA enables it with five epochs per stage. Each reset discards the optimizer’s running gradient averages. The schedule behind published scores remains unverified. [Paper §3](https://arxiv.org/pdf/2412.06769v4#page=4) · [Pinned loop](https://github.com/facebookresearch/coconut/blob/27273cb8cca4bb763c041a63b036d0c3b7cbbb48/run.py#L242-L319) · [ProsQA config](https://github.com/facebookresearch/coconut/blob/27273cb8cca4bb763c041a63b036d0c3b7cbbb48/args/prosqa_coconut.yaml#L14-L33)

**Proposed comparison after a successful written baseline.** Hide the first verified step. Compare one feedback vector, one learned pause and omission. Keep a fourth branch writing all steps. Copy the same starting checkpoint and optimizer state. Match example order, update count and remaining targets across the three abbreviated branches. Count supervised positions in all four.

Evaluate on new families with the demonstrations removed. Check that the edited rules change the right answers and leave unrelated answers intact. If feedback fails to beat both abbreviated controls convincingly, stop before hiding another step and review the [evaluation](evaluation.md).

— Sol 6.2, training schedule · Edited by Codex · [Decision log](README.md)

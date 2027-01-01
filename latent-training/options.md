# What supervision can we give a silent step?

[Back to the decision log](README.md) · [Current research question](review/README.md) · [Nearest methods and controls](review/technical.md#the-closest-competitors)

**What changed after the review?** [ATP-Latent](https://arxiv.org/pdf/2601.21598v1#page=15) already compares four ways to prepare a model for reinforcement learning. Our next proposal starts from an existing trained model and tests what information could improve a silent step. These five methods remain relevant baselines.

The purpose of Stage 1 is to give the model a useful starting point before reinforcement learning. The five ideas change different parts of training and can be combined.

| Approach | What changes? | What would we need to check? |
|---|---|---|
| [Coconut curriculum](https://arxiv.org/abs/2412.06769) | Replace written steps gradually with the student's own vectors. | Do pauses or simply deleting those steps work just as well? |
| [CODI distillation](https://arxiv.org/abs/2502.21074) | Teach a silent student to match selected internal states of a written solution. | Is the written teacher reliable, and do better matches improve answers? |
| Latent teacher forcing | Feed teacher vectors during practice. [Latent-SFT](https://arxiv.org/html/2510.15522v2#S4) provides a concrete reference for supervising intermediate distributions. | Can the student produce useful vectors after we remove that help? |
| [Auxiliary supervision](evidence.md) | Predict intermediate facts with temporary output layers. | Do the facts change the final answer? This is the one we piloted. |
| Weiguo’s multi-trajectory idea | Use several verified written solutions to teach one silent student. | [RDD](https://arxiv.org/html/2610.19871v1#S4.T3) already tests several correct traces. Would a particular aggregation rule improve subsequent RL at the same teacher cost? |

**Why try a written solution first?** If it works, it supplies the baseline for a curriculum and a candidate teacher for distillation. If it fails, a weak teacher could hide the value of either method. This check leaves both options open.

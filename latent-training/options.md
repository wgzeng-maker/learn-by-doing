# What supervision can we give a silent step?

[Back to the decision log](README.md)

The purpose of phase one is to give the model a useful starting point before reinforcement learning. The five ideas change different parts of training and can be combined.

| Approach | What changes? | What would we need to check? |
|---|---|---|
| [Coconut curriculum](https://arxiv.org/abs/2412.06769) | Replace written steps gradually with the student's own vectors. | Do pauses or simply deleting those steps work just as well? |
| [CODI distillation](https://arxiv.org/abs/2502.21074) | Teach a silent student to match selected internal states of a written solution. | Is the written teacher reliable, and do better matches improve answers? |
| Latent teacher forcing | Feed teacher vectors directly to the student during practice. | Can the student produce useful vectors after we remove that help? |
| [Auxiliary supervision](evidence.md) | Predict intermediate facts with temporary output layers. | Do the facts change the final answer? This is the one we piloted. |
| Weiguo’s multi-trajectory idea | Use several verified written solutions to teach one silent student. | Can we align equivalent steps and beat repeating one solution for the same teacher cost? Novelty is open. |

**Why try a written solution first?** If it works, it supplies the baseline for a curriculum and a candidate teacher for distillation. If it fails, a weak teacher could hide the value of either method. This check leaves both options open.

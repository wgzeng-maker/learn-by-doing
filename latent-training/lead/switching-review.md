# What did models learn before they could choose a reasoning mode?

[Read the teaching guide first](switching.md) · [Boundary implementation choices](../../latent-switching.md) · [Research desk](../../research/README.md)

**Finding.** Prior work covers forced mixed practice followed by learned routing, including a latent-first variant for agents. Retire the broad priority claim. I found no controlled comparison in the papers below isolating the order of one-switch and two-switch exercises within one solution. That leaves priority and practical benefit unestablished. This is a methods review. No new model runs or spending.

## Three distinct decisions

The data builder can choose the mode for each position. The optimizer can train a selector to imitate those choices, even while the builder still dictates the path. At generation time the selector can finally control the path. Delaying that last step alone says little about when the selector began to learn.

Here V means written intermediate reasoning and L means a continuous block. All paths end in a visible answer, excluded from the switch count. In an L-only example the model still has to produce that answer. The letters here describe whole passages. The [four boundary variants](../../latent-switching.md) describe which input to feed a model at a switch.

## How the named systems start

**[SWITCH, §3.2 and Figure 2](https://arxiv.org/html/2606.13106v2#S3.SS2).** Tag contiguous stretches of high next-token uncertainty in written math solutions. In phase 1, ordinary next-token supervision teaches both the solution and the opening and closing tags. In phase 2, replace written material inside the tags with recurrent hidden states. The boundary tokens remain supervised. Both phases precede Switch-GRPO. The model receives timing labels before it practices silent computation.

The authors considered converting the leftmost spans first, which can progressively add transitions. Their default increases latent length across all marked spans together. This is an important overlap with any proposal to increase the number of transitions. It also changes which parts are silent and how much text remains supervised. [Appendix I](https://arxiv.org/html/2606.13106v2#A9) reports single-step exits without a minimum duration. That observation concerns duration. It cannot tell us whether a longer block carries useful information.

**[TARPO, §§3.2–3.3](https://arxiv.org/html/2606.05859v1#S3.SS2).** Start from an instruction-tuned checkpoint. A two-choice head with an initial bias toward text samples a decision at each reasoning step. The next input represents one token or a weighted mixture of candidate token embeddings. Reinforcement learning trains the selector and backbone together. The method describes no separate supervised stage for learning to use both modes.

## Closer precedents

- **[ALAR, §3.5](https://arxiv.org/html/2606.02871v1#S3.SS5) and [§4.1](https://arxiv.org/html/2606.02871v1#S4.SS1).** Replace each reasoning span in successful teacher trajectories with a fixed-length latent block. Supervise the ensuing action. This left too little probability on written reasoning, according to the authors. They therefore used 20,000 warmup instances, assigning each turn either mode with equal probability. Written turns receive teacher reasoning supervision. Then AR-GRPO optimizes choices over full trajectories. Random assignment helps restore exploration. The model already receives mode cues during warmup, and an action and observation separate successive choices.
- **[LiteReason, §3.1](https://arxiv.org/html/2512.02240v2#S3.SS1).** Randomly replace sentences from positively rewarded narrative traces with tags specifying the silent duration. Freeze the language model and train a projector on the likelihood of remaining text. During GRPO the model can generate invocation tags. The projector gets separate supervised refreshes after RL epochs. This is a direct precedent for practicing how to resume text before choosing where to pause.
- **[Latent-SLT, Appendix A.1](https://arxiv.org/html/2605.25745v2#A1.SS1).** This additional variant practices random segmentations with explicit tokens and compressed mixtures. Freeze the student, branch at boundaries on held-out examples and score each choice by continuation loss and cost. Train the gate on those comparisons. The authors report that memorized continuations made the student’s own training rows uninformative for this purpose.
- **[Tyler, §4](https://arxiv.org/html/2606.16360v1#S4).** Train specialized latent operations at supplied locations, freeze them, then learn a policy for invoking them. [SpiralThinker, §3.2.1](https://arxiv.org/html/2511.08983v2#S3.SS2.SSS1) practices alternating odd and even steps. [VITAL, §4.3](https://arxiv.org/html/2611.06108v1#S4.SS3) adds gate supervision during mixed practice. These setups separate the cases of delayed routing, imposed alternation and simultaneous gate training.

## A comparison that could change the recipe

Start both arms from the same latent-only checkpoint. Construct a fixed set of V→L, L→V, V→L→V and L→V→L examples. One arm practices the first pair before the second pair. Shuffle the same complete examples in the other arm. Keep the router inactive with no routing loss. Match total supervised tokens, latent steps, batch construction, update counts and learning-rate schedule. Give both arms the same subsequent router training protocol and compute budget.

Before routing, replace feedback vectors with matched fixed inputs at evaluation while preserving positions and computation. A drop would show sensitivity to the intervention. Use a separately trained pause control to check whether extra positions alone suffice. After routing, compare paired held-out answer accuracy at matched measured inference cost. Count unfinished answers as failures. Report completion, mode usage, uncertainty across questions and independent training seeds. Pick a worthwhile margin before running. A wide interval is inconclusive.

This isolates exercise order. Testing whether to delay router training would require a separate comparison. The search covered arXiv methods, appendices and related citations. It cannot rule out other implementations or establish statistical superiority.

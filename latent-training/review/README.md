# Does the model know more than its ten best guesses?

[Technical plan](technical.md) · [Guide to the published scores](audit-guide.md) · [Research desk](../../research/README.md)

**Weiguo’s question is about timing.** [Latent-GRPO](https://arxiv.org/html/2604.27998v1#A2) starts with a model that mixes ten possible next tokens into one vector and feeds it back to keep thinking. Could that structure help it learn initially, then limit what it discovers through practice?

The evidence cuts both ways. [Latent-SFT](https://arxiv.org/html/2510.15522v2#S5.T1) reported 55.8% accuracy with vocabulary guidance and 47.7% with raw feedback in one comparison. [Another team](https://arxiv.org/html/2608.31069v1#S3.T1) found a freer alternative did better with 32 chances and worse with one. Statistical significance for these contrasts is unclear. Neither study settles the timing question.

**What I’d test first.** Freeze the trained model. Use 32 practice problems with known answers to find one way to adjust its first silent step. On other problems, try the original step and two opposite adjustments. Give each the same number of steps.

For seven packs of five plus seven loose items, suppose the three answers are 48, **42** and 35. The adjustment that gave 42 fixed a mistake. Can we choose it **before** trying all three?

Teach two predictors to choose. One sees the ten tokens and their weights. The other also sees information in the hidden state that those scores omit. Each gets one answer.

**Stop** unless the second predictor gets at least five more answers right than both the original model and the first predictor on 92 questions and passes the [other checks](technical.md#budget-and-stopping-rules). That threshold only decides whether a larger experiment is worth funding.

We discarded a draft set after finding 92 of 100 questions in the supervised file. We checked the replacement split and the math. **No model run yet.** Novelty and practical value remain open.

[What would make this a training contribution?](technical.md#what-would-count-as-a-training-contribution) · [Evidence audit](audit.md)

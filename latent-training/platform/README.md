# Step 1 · Can we start from a model that already reasons?

[Current research guide](../review/README.md) · [Why the question changed](../review/technical.md#what-our-earlier-plan-can-establish)

**Yes. Qwen3-0.6B passed our earlier feasibility check.** The supervised curriculum is deferred. Our checks covered inference and gradients. We made no optimizer updates. We have no evidence yet that silent steps improve accuracy or make the model better at learning from reinforcement.

| Topic | Learn the idea | Review the details |
|---|---|---|
| Training schedule | [Follow one problem](../recipe.md) | [Settings and implementation](../recipe-settings.md) |
| Model selection | [Why the score reversed](screen-guide.md) | [Paired results](screen-results.md) |
| Time and cost | [Decide what to budget](cost-guide.md) | [Measurements and projections](costs.md) |

[One example in four versions](first-step.md) · [Reproduction instructions](reproduce.md)

## What we learned

| Question | Result | Decision |
|---|---|---|
| [Can this checkpoint handle the math?](screen-results.md) | At 2,048 tokens, thinking on scored 74/100 and off scored 54/100. The paired gain was significant, +20 points with a 95% interval of +9 to +31. At 512 tokens the result reversed. | Keep this model. The disabled mode cleared our combined accuracy and completion floor. Both modes generate text. |
| [Can an answer error reach a silent step?](first-step.md) | On five examples, the first digit alone sent a gradient through both silent inputs. | Compare two feedback vectors with two pauses, omission and a written reference. |
| [Can we rely on a teacher’s internal state?](equation-results.md) | Supplying the final operation helped the teacher, but only 44/100 questions passed the paired operator check. We required 70. | Defer this teacher. The test has an ambiguity because the changed sign conflicts with the story. |
| [Should we signal the reasoning mode?](signature.md) | The initial gradient reached both proposed cue locations. Its apparent size depended on the units. | Start with scheduled boundaries and test a scale-matched signature separately. |
| [Is the implementation stable?](mechanics.md) | Two feedback steps passed the checks. Six projected steps produced gradient discrepancies as large as 23.96% in a sampled parameter tensor. | Hold six steps. Separate numerical behavior from learning performance. |

The immediate question is whether Qwen can learn to use the silent steps, given the same problems, order and budget as simpler alternatives. The eventual test is whether that practice earns its cost **after RL**. [Proposed Stage 2 comparison](../recipe-settings.md#stage-2-implementation-plan).

## Evidence and decisions

- [Frozen evaluation protocol](protocol.md), [dataset audit](data.md) and [measured generations](answers.csv)
- [Coconut curriculum](curriculum.md), [CODI distillation](distillation.md) and [independent review](review.md)
- [Initial teacher check](teacher-results.md), [format follow-up](format-results.md) and [gradient breakdown](balance-results.md)
- [Schedule review](pace-review.md), [RL exploration review](rl-transfer-review.md) and [team work log](../../research/delegation.md)

# Teaching a skill, testing its use and learning when to choose it

[Teaching guide](skill.md) · [Checked calculation](check_transplants.py) · [Earlier review of switching](switching-review.md) · [Research desk](../../research/README.md)

**R&D recommendation.** Keep independent practice, forced transitions and learned choice as a candidate sequence. Add paired checks immediately before and after each change in training. With a limited budget, start with input edits and a control using fixed pauses. Escalate to interventions when they could distinguish competing explanations. No training run was launched. This review leaves the project’s [active proposal](../../research/desk.json) unchanged.

## What counts as a close analogy?

Weiguo’s distinction narrows the problem. The new skill competes with a familiar way to produce the **same output**. The selected path consumes time and determines what the model can practice. The work inside the path may be unreadable. At a particular step only one path runs, though a complete solution can use several. A reward for the final answer alone cannot tell us whether another path would have done better.

Three issues can look identical in the score. The model may lack the skill. It may have the skill but fail to use the result after a switch. Or the skill may work if forced while the selector rarely chooses it. The following papers help separate those cases. This is a targeted review of primary methods and reported evaluations. The search cannot establish novelty.

## How other teams teach and evaluate the choice

| System | What gets trained and who chooses | What they measured and what transfers |
|---|---|---|
| [AVTR, §3.3](https://arxiv.org/pdf/2611.24161v1#page=5) | Learn visual queries from reconstruction and relevant region or frame targets. Fine-tune on answers. Force direct, visual, text and visual-then-text paths during routing training. | [Tables 4, 10 and 11](https://arxiv.org/pdf/2611.24161v1#page=19) force routes in one trained model, substitute visual inputs and compare accuracy and latency. The two gates have a fixed order. No arbitrary alternation. |
| [MIRA, §§3.2–3.3](https://arxiv.org/pdf/2612.15131v1#page=5) | Interleave text with tokens aligned to depth, segmentation or visual features. During RL reward the chosen set of modalities against machine-generated labels alongside answer and format rewards. | [Tables 3–4](https://arxiv.org/pdf/2612.15131v1#page=8) separate answer accuracy from agreement with human modality judgments. Agreement measures whether the model selected a plausible tool. It leaves open whether using it helped. A general silent step has no comparable annotated type. |
| [AVIC-R, §4.3](https://arxiv.org/pdf/2602.08236v3#page=6) | Train a policy to skip or request imagined viewpoints and plan them. Hold the visual world model and answerer fixed. | [Table 16](https://arxiv.org/pdf/2602.08236v3#page=20) uses answer-key access first to choose whether to look and then to select a trajectory. The difference estimates remaining opportunity among those candidates. An agent cannot rely on this information at deployment. |
| [GFNet, §3.3](https://arxiv.org/pdf/2201.03014v2) | Train recognition on random crops. Freeze the reader, learn where to look, then adapt the reader to chosen crops. | The [patch policy](https://arxiv.org/pdf/2201.03014v2#page=17) is selected by final-step validation accuracy after training for 15 epochs. Our analogue is to evaluate the reader again on the switches the selector actually makes. |
| [T-STAR, §4.3](https://arxiv.org/pdf/2111.07999v1#page=7) | Train robot assembly subtasks separately. Then encourage one skill to end in states where the next can start. The assembly order is supplied. | The authors measure progress through four subtasks and full completion. They report failure at the last chair subtask under simpler sequencing. Test the next mode from real preceding states, including poor ones. This paper addresses handoffs, not free selection. |

**Evidence against treating our order as mandatory.** [Option-Critic](https://arxiv.org/pdf/1609.05140v2) learns skill policies, termination and selection together. [SkipNet §4.3](https://arxiv.org/pdf/1711.09485v2#page=13) compares staged and from-scratch training with the same number of iterations on CIFAR-10. The authors favor supervised initialization, but even their pretraining trains the gates. [Routing Networks §3.1](https://arxiv.org/pdf/1904.12774v1#page=6) discusses the instability of rating immature modules. These precedents justify a joint-training control. None establishes our preferred order.

### One useful technique from AVTR

For a given question the authors force four runs per route, 16 in total, during adaptive training. They subtract route costs from mean correctness and turn those four scores into soft targets for the gates. They compare each sampled continuation with others **within its route** for the content update. A route that usually loses can still receive a useful learning signal when some attempts work. Uniformly failing attempts provide no relative signal. The [training subset](https://arxiv.org/pdf/2611.24161v1#page=16) filters unanimous successes and failures and balances sole winners. Keep an unfiltered evaluation set to recover deployment frequencies.

I checked the arithmetic of [Table 11](https://arxiv.org/pdf/2611.24161v1#page=20). Across 11 benchmark means the adaptive setting scored 73.2% at 8.9 seconds per query. The highest-scoring fixed route, visual alone, scored 71.0% at 5.1 seconds. The 2.2-point difference has no reported paired interval in that table and costs extra time. Text alone scored 70.7% at 9.3 seconds. Using the highest accuracy and using similar latency lead to different comparisons. Neither isolates the value of curriculum order.

## Evaluating something humans cannot read

**Readout.** [Othello-GPT §4](https://arxiv.org/pdf/2210.13382v5#page=7) probes a board from a move sequence, changes a tile’s internal representation, then compares the legal moves implied by the edited board with the model’s predictions. Use a rule-based solver to grade consequences. A probe alone may do the calculation itself. Compare against a probe on the prompt state, with the same capacity and split. A vocabulary projection or unusual vector statistics alone cannot establish meaningful use.

**Reliance.** [Visual Latents Know More Than They Say §3.1](https://arxiv.org/pdf/2605.02735v2#page=4) gives a fixed starting model the visual states produced by later checkpoints. Its performance and the later models’ own performance follow different trajectories. This motivates a fixed reader where interfaces are compatible. A negative result can also reflect changing representations. [Zheng et al., Table 4](https://arxiv.org/pdf/2612.26220v1#page=7) distinguishes replacing states in a trained model from training a separate fixed-input control. Both matter. The former tests disruption and the latter tests whether the model could learn another way.

**Reuse.** [Ashuach and Recanatesi, §5 and Appendix D.5](https://arxiv.org/pdf/2612.46372v1#page=19) test whether a transplanted state leads the receiver to apply its own remaining operations. They learn a 16-dimensional subspace for swaps. Position choice varies by checkpoint. [Appendix A](https://arxiv.org/pdf/2612.46372v1#page=12) describes earlier analyses for GPT-2 Coconut and development searches for the others. This is evidence for particular interventions on selected examples. It does not locate one universal arithmetic step.

### Recount of published arithmetic predictions

I independently counted predictions in the [released records](https://github.com/MatanAshuach/steering-or-storing/tree/b1b623ac726db117f89faa668485413616cd43c4/results/cross_problem_transplant). I did not regenerate them. Receivers are development problems where the model already answered the original and edited versions correctly and enough donors existed. Each receiver gets four different donors with the edited subtotal. Each donor’s answer differs from both possible receiver answers. The target is what the receiver would answer using that subtotal. The four outcome columns partition the swaps.

| Checkpoint | Receivers | Changed-subtotal swaps | Reused subtotal as predicted | Copied donor answer | Kept original | Other |
|---|---:|---:|---:|---:|---:|---:|
| GPT-2 Coconut | 214 | 856 | 564 | 5 | 69 | 218 |
| GPT-2 CODI | 229 | 916 | 138 | 3 | 439 | 336 |
| Llama-3.2-1B Coconut | 200 | 800 | 127 | 4 | 518 | 151 |

The [authors’ analysis](https://github.com/MatanAshuach/steering-or-storing/blob/b1b623ac726db117f89faa668485413616cd43c4/results/cross_problem_transplant/RESULTS.md) reports statistically significant differences from random subspaces for all three models. For GPT-2 Coconut, the difference is +65.9 percentage points (95% interval +60.9 to +70.8, Holm-adjusted p below 0.001). Receivers are the unit. The four swaps per receiver are correlated. The model-specific selected sets preclude a clean ranking of training algorithms.

**Additional descriptive check.** For GPT-2 Coconut, 84 of 214 questions produced the expected answer with all four changed-subtotal donors. Only 54 of 214 also kept the original answer with all four same-subtotal donors. This deliberately strict check depends on the number and choice of donors. It was devised after inspecting the data and has no confirmatory test or proposed pass threshold.

To reproduce the counts with Python 3.9 or later, point [the checker](check_transplants.py) at the linked directory from the pinned revision. It reads the donor file and 32 prediction files. It validates answer collisions, donor values and baseline predictions. Intervals and statistical tests above are the authors’ calculations.

```sh
python latent-training/lead/check_transplants.py /path/to/steering-or-storing/results/cross_problem_transplant
```

## When should we try the next phase?

[Jin, Yang and Wang, Tables 4 and 7](https://arxiv.org/pdf/2607.06648v3#page=16) followed GPT-2 Coconut on ProsQA. A program edited one edge in a directed graph and verified that the reachable answer changed. This worked for 405 of 500 test questions. At the transition from two to three latent positions, the authors report the following. I recomputed the conditional rates from the joint counts and rounded original accuracies.

| Checkpoint of one run | Original correct | Both original and edit correct | Correct on edit among originally correct |
|---|---:|---:|---:|
| Epoch 15 | 322/405 | 220/405 | 68.3% |
| Epoch 16 | 339/405 | 128/405 | 37.8% |

The last column fell 30.56 percentage points, statistically significant within this run (paired question bootstrap, 95% interval −37.1 to −23.8, Holm-adjusted p = 0.0006). The denominator changes, so keep the middle column. No significance claim for the increase in original accuracy. Two other training seeds showed drops in the same direction. [Figure 7](https://arxiv.org/pdf/2607.06648v3#page=8) reports that holding the earlier stage for six more epochs delayed the drop until the transition. Extending practice alone did not prevent it. Their transition removed more written steps. It differs from our proposed introduction of mixed practice. An edit can also shift the input distribution, so this result alone cannot identify a latent mechanism.

### What to automate

Record one row per checkpoint, question family, question variant, forced path and draw. Save the prompt version, budget, actual steps in each mode, predicted answer, completion status, reference score and measured cost. Keep reference answers outside the model input. Log missing outputs separately. If a mode was never exercised, label its result unmeasured. Do not infer that an unused mode failed.

For a given set of paired attempts compare the count of errors repaired by switching with the count of correct answers spoiled. Dividing the difference by the number of paired attempts gives the change in accuracy. Repeated draws of one mode alone estimate how often sampling alone produces disagreement. A selector must pick before seeing either future. Compare its decisions on unseen problems with those of the best single strategy selected on development data.

### Proposed low-cost decision procedure

1. **During independent practice**, use a development split grouped by problem family, then create variants within each split. Include answer-changing and answer-preserving edits. Verify answers with a solver, check for unintended wording cues and keep a different task family for transfer. A single math score supports a math claim. Keep final tests sealed.
2. **At scheduled checkpoints**, force the same model to answer directly, verbally and silently on the same items. Log per-item completions, accuracy, answer loss on comparable answer tokens, elapsed time and internal steps. Count timeouts as wrong and report them separately. Show gains and losses by question, including whether they recur across draws. Compare a separately trained pause baseline under matched resources before crediting continuous feedback. Fixed input embeddings still produce contextual activations.
3. **Before a transition**, preserve an earlier and a later checkpoint. From each, run an equally short forced mixed-practice trial and an equal-update continuation of independent practice. Keep the schedule, evaluation scripts, tasks and budget fixed where applicable. Test both directions from realistic partial solutions. Record paired changes in joint correctness, preservation, ordinary accuracy and cost. Compare against staying in the current mode. Preserve the cache up to the branch and recompute downstream states. No step needs to be labeled “multiplication.”
4. **Before training a selector**, look for repeatable gains in some contexts or cost savings at acceptable accuracy. Test whether features available before the choice can predict those gains on fresh questions. Compare a cheap selector with always choosing the best fixed route and with a random selector using the same route frequencies. Compare at matched total inference cost. If only a selector with access to the answer key wins, defer expensive routing experiments. This screening result would leave open what end-to-end RL could discover.

Select minimum worthwhile gains and tolerable regression margins before a confirmatory run. Resample independent question families, track training seeds separately, and reserve fresh data for the chosen comparison. If intervals permit both material harm and benefit, the decision is unresolved. Use loss plateaus to trigger review. Advance only when a short trial of the next phase justifies its cost without unacceptable regressions. We have yet to validate these checks as stopping criteria.

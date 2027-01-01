# Evidence and teaching notes for the research lead

[Start with the first decision](README.md) · [Practice cases](practice.md) · [Design review](../review/technical.md)

**Scope.** These notes teach the distinction between a system result, the mechanism producing it and a capability that persists after use. They draw on an earlier measured text experiment, published results and proposed controls. No language model was run to prepare these lessons. The silent-step pilot remains proposed.

## Case 1 · What did the deadline change?

[Protocol](../platform/protocol.md) · [Responses and lengths](../platform/answers.csv) · [Earlier review](../platform/screen-results.md) · [Independent calculation](../platform/verify_screen_details.py)

The unit of comparison is a question. Qwen3-0.6B answered 100 GSM8K development questions twice. Both modes shared weights, question text, decoding parameters and the per-question starting seed. The template either permitted a written thinking block or supplied an empty one. The inputs differ, so the same random seed does not make trajectories identical. The disabled configuration did not use its own recommended sampling settings.

We scored completed responses with a correct extracted number. The 2,048-token condition was primary. The 512-token sensitivity check used the same saved generations. This is an evaluation of a completion deadline. It does not test prompting or training for brevity. The experiment retained predictions and termination information rather than full generated responses, so we cannot infer the precise arithmetic step at which a response failed.

**Why the denominator matters.** For each setting, the chance of delivering a correct answer by the deadline equals the fraction that finished multiplied by the fraction correct among finishers. Count a completed but unparseable response as wrong.

| Cap, mode | Done | Right out of those done | Right out of 100 |
|---|---:|---:|---:|
| 512, on | 6 | 6 / 6 | 6 |
| 512, off | 98 | 54 / 98 | 54 |
| 2,048, on | 84 | 74 / 84 | 74 |
| 2,048, off | 99 | 54 / 99 | 54 |

At 512, selecting only finishers changes both denominators and the questions included. The apparent 100% versus 55.1% conditional comparison would mislead a team whose service must answer all requests.

**Why match the questions?** An improvement can coexist with serious regressions. The on setting changed 36 correctness outcomes at 2,048. The net gain was 20. The cleanest evidence about the trade-off is visible in the two middle columns.

| Deadline | Both right | Only on right | Only off right | Both miss |
|---|---:|---:|---:|---:|
| 512 | 5 | 1 | 49 | 45 |
| 2,048 | 46 | 28 | 8 | 18 |

- At 512, on minus off was −48 percentage points. The 95% paired bootstrap interval was −58 to −38. The two-sided exact paired test gave p ≈ 9.06 × 10⁻¹⁴.
- At 2,048, on minus off was +20 points. The interval was +9 to +31 and p ≈ 0.00119.
- Both comparisons reach the 5% significance threshold on these observations. The estimates are correlated across deadlines. Each mode had only one sampled continuation per question. These intervals describe variation over question pairs under that setup. They do not address new decoding seeds, task families, prior training exposure or customer workloads.

**Trace two records.** Question [5355](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl#L5356) supplied the plant example. Both attempts produced 40. They finished after 141 and 684 tokens respectively with thinking off and on. On [question 4710](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl#L4711), off gave the correct 1,400 in 138 tokens and on gave 1,000 in 1,545 tokens. Giving the second response room to finish did not repair its error. These cases illustrate two mechanisms of failure. They were chosen after scoring.

**Cost.** The two modes were allowed the same upper bound. They used 118,634 and 20,502 generated tokens in total, a ratio of about 5.79. Production evaluation should also report the latency distribution at specified batch sizes and concurrency, total cost per incoming request and cost per correct response, including failed generations. Additional tuning of either mode belongs on separate development examples.

## Which part of silent reasoning do we want to improve?

For one transformer position, call its final state h and the input at the next position x. A head maps h to vocabulary scores. In ordinary generation the program chooses one token j and sets x to its embedding. Other designs change how x is constructed.

- **Pause.** Use a learned vector shared across examples. Attention still reads previous context. The resulting activations can be problem-specific even if x is constant.
- **Mixture.** Use x = Σ pᵢ eᵢ for the selected candidate embeddings. Holding ten candidates fixed, the mixture lies in their convex hull with affine dimension at most nine. This is a constraint on that write. The identities of the ten tokens, earlier attention keys and values, and later writes can also vary.
- **Direct feedback.** Use x = h or a learned transformation of h. More allowable coordinates can help only if the model learns to write and read them. A vector trained to predict text may require adaptation before it works well as an input.
- **Switching.** A separate decision can determine which input to generate next. Entering or leaving a mode adds its own training and latency costs. The [transition choices](../../latent-switching.md) remain open. Holding the number of silent steps fixed removes this decision from the proposed first test.

The [three-number example](../review/technical.md#one-adjustment-in-three-numbers) isolates a particular lost coordinate. Real token embeddings and output projections need not share the same weights. Inspect the selected checkpoint before applying an argument that assumes tied embeddings.

### The pause control

[Coconut, §5.2 and Table 1](https://arxiv.org/html/2412.06769v4#S5.T1) has two pause rows. One trains directly on questions and answers with extra pauses. The other keeps the progressive removal of written reasoning and replaces each continuous thought with a pause. For a claim about the contribution of feeding back the state under that curriculum, use the second row.

| Training and feedback | ProsQA accuracy | GSM8K accuracy |
|---|---:|---:|
| Question and answer with pauses | 75.9% | 16.4% |
| Curriculum with pauses | 96.6% | 24.1% |
| Curriculum with state feedback | 97.0% | 34.1% |
| Written solution | 77.5% | 42.9% |

On ProsQA, changing the comparator reduces the headline difference from 21.1 to 0.4 percentage points. On GSM8K the corresponding differences are 17.7 and 10.0 points, and the written baseline scores highest. These are separately trained variants. The paper reports spreads, but the means alone cannot establish paired significance or identical training cost. The task matters. A claim about stronger reasoning across tasks would outrun this table.

### Is the gain due to extra work?

[Latent-GRPO, Table 2](https://arxiv.org/html/2604.27998v1#S4.T2) reports AIME 2024 differences of +19.89 points and +897 positions from the supervised silent start to its RL endpoint. Against the explicit RL endpoint the reported differences are +9.95 points and −4,952 positions. The second contrast also changes supervised initialization and training. Statistical significance for either accuracy difference remains unresolved. [Paper and code checks](../review/audit.md#latent-grpo--260427998v1)

Use the same final answer rule and test questions for two evaluations. In the first, let each model stop under a common cap. In the second, assign the same set of lengths to each question and each model, then force an answer. Include lengths near both models' normal behavior. Plot accuracy and completion against assigned positions. Conditioning on the lengths each model happened to choose would mix problem difficulty with effort. Forced lengths can create unfamiliar inputs, so inspect formatting failures and report both evaluations.

### The start and the finish

[Coconut §3](https://arxiv.org/html/2412.06769v4#S3) supplies a sequence of increasingly hard prediction problems with fewer written hints. [CODI §3.4](https://arxiv.org/html/2502.21074v3#S3.SS4) adds a target in activation space at a selected position preceding the answer. The student does not get the whole sequence of ideal silent thoughts. In either case, gradients from supervised targets can train earlier differentiable computations without reinforcement learning.

[ATP-Latent, Appendix D.1, Table 3](https://arxiv.org/pdf/2601.21598v1#page=15) reports averages over four benchmarks on Llama-3.2-1B-Instruct. Coconut starts at 41.7% and ends at 45.5% after RL. ATP-Latent starts at 45.8% and ends at 47.7%. The first improves more, the second finishes higher. The paper changes other parts of the recipe. Comparative significance is unresolved. [Read all four rows and the implementation caveats](../review/technical.md#2-some-groups-already-optimize-stage-1-for-stage-2).

Use a common evaluation after supervised training, immediately after any interface change, and again after matched training budgets. Include the cost of preparing demonstrations and the cost of tuning. A practical decision can favor the strongest endpoint within a budget. A scientific claim that one form of supervision improves learning during RL requires isolating that change.

### Where does the training signal enter?

Consider a deterministic continuous sequence followed by sampled answers. A reward-weighted log probability for a sampled answer can send gradients through the preceding vectors when the computation graph is retained. This can train how the vectors are produced. It does not mean the model sampled alternative vectors for that question.

Inspect the first point of divergence between repeated attempts. For deterministic steps, check whether gradients reach them. For stochastic choices, check whether the training code scores the choices actually made, including any routing decisions. With a group-relative advantage based on subtracting the group mean reward, identical rewards give no relative preference. Report how many groups have a reward difference. [Engineering review](../platform/rl-transfer-review.md) · [Dropout example and caveats](../review/audit.md#dropout-grpo--260610184v1)

## Reviewing a recommendation

Accept different recommendations if they make their assumptions clear. A defensible proposal gives all four of the following.

1. **Capability.** Define what a user would gain, under which deadline or price limit, and on what distribution of tasks.
2. **Mechanism.** Specify the operation and when information enters. Draw a boundary around what changes. Identify a plausible cheaper rival.
3. **Evidence.** State the unit of comparison and how to count misses, regressions and failed attempts. Distinguish an engineering threshold from a statistical conclusion.
4. **Decision.** Explain what to do if the result is positive, negative or too uncertain. Identify a conclusion the study cannot support.

For example, I would defer a week of training and first consider a costed check of [decoder behavior and gradients](../review/technical.md#budget-and-stopping-rules). A model that fails to reproduce ordinary behavior makes further comparisons difficult to interpret. If that check passes, the proposed 92-question pilot could show whether access to additional state helps a predictor choose one input before seeing answers. The [full screening criteria](../review/technical.md#budget-and-stopping-rules) start with at least five recoverable mistakes. To advance, the full predictor needs at least five net extra correct answers against each of two rivals, the untouched model and a matched shortlist-only predictor. It also needs higher average probability for the correct answer than both and a positive accuracy gain over the second in at least three of four groups. A pass would justify a fresh comparison against cheaper controls. It could not establish that the model acquired a durable skill.

## Verify the lesson

The commands below read saved files and require only the Python standard library. Run from the repository root. The first checks the displayed question pairs, counts, percentages and the deadline comparison. The second checks the original paired statistics. The third checks the paper arithmetic and planning assumptions.

```sh
python latent-training/lead/check.py
python latent-training/platform/verify_screen_details.py
python latent-training/review/audit_numbers.py
```

# Can a model learn to use information omitted by a short token list?

[Teaching guide](README.md) · [Score audit for readers](audit-guide.md) · [Detailed paper and code audit](audit.md) · [Decision log](../../research/desk.json)

**1 January 2027 · Literature review complete (D07) · Experiment proposed (D08).** We checked the data, tokenizer, arithmetic and a sample of token embeddings. We ran an arithmetic example with invented inputs and two small regressions. No language model was run or trained, and there is no measured accuracy change for the proposal.

## Decision

**The first experiment sits between supervised training and reinforcement learning.** Use an existing model, hold its weights fixed, and see if information missing from the ten selected token scores can help it make a better first silent step. Each predictor gets one answer per question. The first study can only establish whether the extra input helps the predictor on these cases. A training contribution requires independent confirmation and a later comparison of training recipes.

[Follow one problem](#the-proposed-experiment) · [See a vector change](#one-adjustment-in-three-numbers) · [Inspect the training targets](#what-happens-on-one-question) · [Compare Stage 1 and Stage 2](#when-should-the-extra-path-open)

[What ran](#reproduce-the-static-checks) · [Budget and stopping rules](#budget-and-stopping-rules) · [Published experiments](#what-changed-our-minds) · [Prior methods](#the-closest-competitors) · [Search scope](#search-scope)

## The proposed experiment

**Could we tell which first silent step will help before generating the answer?** The proposed test uses a [released 1B model](https://huggingface.co/DJCheng/LLaMA3.2-1B-Instruct-Latent-SFT-Top10/tree/58e69c152c3b404bd62057f848be20ed57e01fb0) after supervised training. The transformer and token embeddings stay frozen. We would fit one direction for changing an input and two small predictors for choosing a change. There is no text-versus-latent switching decision in this test.

### Why start between the two training stages?

Weiguo’s hypothesis is about **timing**. During Stage 1, supervised fine-tuning teaches the model to continue a calculation using vectors built from familiar token embeddings. During Stage 2, reinforcement learning (RL) rewards successful attempts. Could a model that needed vocabulary guidance at the beginning benefit from more freedom later?

Three published observations shaped this test.

| Observation from another team | Why it matters here |
|---|---|
| [Latent-SFT](https://arxiv.org/html/2510.15522v2#S5.T1) reported lower average accuracy when the authors replaced vocabulary alignment with raw hidden-state feedback during supervised training. | Start with a model that already learned to use token mixtures. Replacing its training from day one would change the starting skill. |
| [Latent-GRPO](https://arxiv.org/html/2604.27998v1#S4.T2) reported higher accuracy after RL. On three of four hard tasks the model also used more positions. | Give every option the same step count. A model can do better just by working longer. |
| [Soft Latent Thinking](https://arxiv.org/html/2608.31069v1#S3.T1) reported more problems solved with 32 tries, yet fewer correct answers in one try, compared with SofT-GRPO. | Check whether the right answer is reachable, then require the predictor to choose a single path in advance. |

Statistical significance of these reported comparisons remains unclear. Each study varies a different part of training or evaluation. [Read the numbers and limits](#what-changed-our-minds).

Our first test asks a smaller question. **Does this existing model already have information that a small predictor can use to improve the next input?** A positive answer would give us a reason to train an extra path for the first input. It cannot tell us how the model would change after RL. A negative answer can retire these particular edits without ruling out a capability that would emerge only through training.

### What the model normally does

> A shop has seven packs of five pencils and seven loose pencils. How many pencils does it have?

A written solution would compute 7 × 5 = 35, then 35 + 7 = 42. We give the model the question and formatting instructions. The solution and answer stay with the evaluator. There is no label saying that silent step one should mean “35.”

| At the first silent position | Concrete object in this model | What happens next |
|---|---|---|
| Read the question | **Hidden state** $h$, a vector of 2,048 numbers at the final layer | The model uses it to score 128,256 possible tokens. |
| Form a shortlist | Ten token IDs and ten scores, converted into weights that sum to one | The model looks up the vector for each selected token in its embedding table. Each candidate is a possible next token. The final numerical answer comes later. |
| Build the next input | **Mixture** $x$, a weighted average of those ten vectors, also 2,048 numbers | The model feeds this single vector back at the next position. No word appears on screen. **This is the only input we would deliberately change.** |
| Continue | New hidden states and new mixtures | The model can still attend to the question and earlier positions. It completes the remaining silent steps and gives one numerical answer. |

The state $h$ and the mixture $x$ have the same size but different jobs. We use information from $h$ to choose what to do with $x$. Information absent from the ten scores could still be available through attention. That is one reason a change may have no effect.

### One adjustment in three numbers

![The two states differ only in the third coordinate. Both token scores stay the same, so the original blends coincide.](first-step.svg)

Here is the [actual edit rule](feedback.py) in a tiny example. Replace 2,048 coordinates with three and the ten tokens with two. Let the token embeddings be **(1, 0, 0)** and **(0, 1, 0)**. They have equal weight.

- Either hidden state **(1, 1, +1)** or **(1, 1, −1)** gives the same two token scores, 1 and 1. The third coordinate never enters either dot product. We call the part of the state the selected rows cannot measure the **residual**.
- Every weighted mixture of these two embeddings has a third coordinate of zero. Reweighting them can never change that coordinate.
- Suppose the direction learned from other questions points along that third coordinate. We can tilt the original mixture in either direction while keeping its length constant.

| Possible next input | First coordinate | Second coordinate | Third coordinate |
|---|---:|---:|---:|
| Keep the mixture | 0.500 | 0.500 | 0.000 |
| Positive turn (+) | 0.470 | 0.470 | +0.242 |
| Negative turn (−) | 0.470 | 0.470 | −0.242 |

The first two coordinates shrink slightly on **both** turns to make room for the third. The exact edited coordinates are 31/66, 31/66 and ±8/33. All three inputs have squared length 1/2. The signs name directions. Either can help or hurt.

**What the extra information does.** We compare two predictors. A sees the shortlist and its relative scores. B sees those same inputs plus the residual. Both get the same three choices. B might learn that a certain pattern favors “+” or that leaving the mixture alone is safer. We do not copy the residual into the next input. Its only influence through the predictor is the choice among three vectors. In a real model the relevant directions usually involve many coordinates. [See the general construction](#what-the-edit-preserves).

<details>
<summary>Reproduce the three numbers without running a language model</summary>

Run from <code>latent-training/review</code> with NumPy. The two hidden states give opposite residuals and identical sets of available inputs.

```python
import numpy as np
from feedback import Write

rows = np.eye(3)[:2]
axis = np.array([[0.], [0.], [1.]])
for sign in (1, -1):
    h = np.array([1., 1., sign])
    assert np.allclose(rows @ h, [1, 1])
    w = Write.prepare(rows, [.5, .5], h, axis)
    actions = np.array([w.apply([a]) for a in (0, 1, -1)])
    assert np.allclose((actions**2).sum(axis=1), .5)
    assert np.allclose(actions[1:], np.array([[31, 31, 16], [31, 31, -16]]) / 66)
    print(np.sign(w.residual[-1]), actions.round(3))
```

</details>

### Where the training signal comes from

We would use three separate groups of short [GSM8K](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl) arithmetic problems. They have verifiable answers and let us try every input cheaply. Success here would say little about open-ended tasks. The [IDs](pilot.json) are fixed. The example about pencils is invented for this walkthrough.

| Order | Questions | What the experimenter can use | What we carry forward |
|---|---:|---|---|
| 1. Check the software | 8 | Compare the original decoder with our copy. Count how many silent inputs the original usually takes. | A checked implementation and one common number of steps, $L$. An unexplained mismatch stops the test. |
| 2. Find a direction | 32 | With the correct answer known, measure how sensitive its probability is to the first input. | One direction shared across questions, frozen before looking at the next group. |
| 3. Learn when to turn | 92 | Try the three inputs on each problem. Use 69 problems to fit each predictor and keep 23 aside for scoring. Rotate the four groups so each question is scored once. | A record of the choice each predictor made without seeing that question’s results. |

**How can we learn a direction without an example of an ideal silent step?** Suppose a practice answer has low probability. We can work backward through the later steps and ask how changing each number in the first mixture would change the log probability of that answer. Those derivatives form a vector called a **gradient**. We take this derivative with respect to the **input**, leaving all model weights fixed. The derivative describes a small local change. It cannot guarantee a finite turn will help.

For each problem keep the part of that gradient perpendicular to its ten token vectors. We want a change unavailable through reweighting the same tokens. Combine the surviving gradients to find a shared axis, allowing opposite signs to count as agreement about the axis. If half say “up” and half say “down,” a simple average would cancel them. For a new shortlist, project the fixed axis again so that its direction stays perpendicular to those ten vectors. This last projection uses no answer key. [Direction fit and failure conditions](#how-to-pick-a-direction-without-using-the-test-answers).

### What happens on one question

**What is measured here?** [The worked example](worked_example.py) computes a direction, three next inputs and two predictors’ decisions from **constructed** data. We chose the inputs, gradients, example answers and probabilities to demonstrate a specific dependency. This calculation tests the procedure. It supplies zero evidence for that dependency in a trained transformer.

**What changes between the illustration and the proposed test?**

| Part | Runnable example | Proposed language-model test |
|---|---|---|
| State and candidates | 3 coordinates, 2 fixed tokens | 2,048 coordinates, 10 tokens chosen anew at each silent step |
| Direction fit | Two invented gradients along one common axis after projection | 32 disjoint practice problems, with gradients through the actual remaining steps. Stop with fewer than 16 usable gradients. |
| Choosing the first input | Fit on two constructed rows, predict on the pencil example | Fit on 69 questions, predict on 23, repeat over four fixed groups |
| Consequences of each choice | Assigned values to make success and failure easy to audit | Recompute the continuation of the frozen model from that input |
| Claim supported | The selection code can use a planted difference and can also make a mistake | Only a future run could show whether this is useful on real hidden states |

#### Fit on practice questions

Take the [two states above](#one-adjustment-in-three-numbers). The example uses identical shortlist features for both cases. This is deliberate. Real problems can have different shortlists. A real predictor could exploit those differences even without the residual.

| Practice question | Third coordinate | Probability of the correct answer if unchanged | If turned + | If turned − | Two training targets, in percentage points |
|---|---:|---:|---:|---:|---:|
| 1 | +1 | 40% | 60% | 10% | +20, −30 |
| 2 | −1 | 40% | 10% | 60% | −30, +20 |

Each probability comes from a separate hypothetical distribution over answers, so they need not add up to 100%. The targets subtract the unchanged probability within each row. For example, 60% − 40% gives a target of +20 points. We would use the answer key to compute these labels on practice rows. The predictor never sees the answer key as an input.

Predictor A gets identical features on the two practice questions. Its best prediction must be the same for both. Predictor B also sees a residual whose sign differs. The two predictors use the same regression method and penalty. Each predicts two numbers, one expected gain for each turn. To act, select the largest of the two estimates and zero, preferring no change on a tie. This is supervised learning. There is no switching between verbal and latent modes here.

#### Predict on the pencil question

Give the pencil question the same illustrative hidden state as question 1. Before using any outcome from that question, the [reference regression](choice.py) gives the following estimates.

| Available information | Predicted change for + | Predicted change for − | First input selected |
|---|---:|---:|---|
| A · Shortlist alone | −3.9 points | −3.9 points | Keep the mixture |
| B · Shortlist and residual | +8.8 points | −16.2 points | Positive turn |

A keeps the mixture because both changes look harmful. B chooses + because practice favored that turn for the positive residual. Neither predictor gives a pencil count. The smaller estimates relative to the raw targets reflect the regularization penalty. These are calculated predictions on artificial features. They are **not measured accuracy changes**.

<details>
<summary>Verify the regression and check that hidden outcomes cannot affect the decision</summary>

Run `python worked_example.py` from `latent-training/review` with NumPy. The script uses [direction.py](direction.py) and [feedback.py](feedback.py), then checks the selected actions against [choice.py](choice.py) with three different dummy outcome rows for the pencil example.

For the two practice problems and the held-aside example, the ordered token rows, probabilities and input mixtures are identical. The fourth feature block, the state recoverable from the score differences, is zero. Its cosine kernel is zero by convention. Averaging those four kernels gives 0.75 in each entry of the shortlist matrix. The extra residual kernel has entries +1 for matching signs and −1 for opposite signs. Averaging it with the shortlist gives 0.875 for matching signs and −0.125 for opposite signs.

For either feature matrix, add one to every kernel entry for the regularized intercept. With fit indices $T$ and the new row $j$, let $K$ denote this augmented matrix. Solve for the two-column targets $Y$ using ridge coefficient 1. The two predictions are $K_{jT}(K_{TT}+I)^{-1}Y$. The exact values are (−7/180, −7/180) for A and (53/600, −97/600) for B, in probability units. The displayed values multiply by 100 and round to tenths of a percentage point.

This construction deliberately makes B’s extra feature perfectly predictive on the practice examples. It tests neither the frequency of such cases nor the difficulty of recognizing them among thousands of irrelevant coordinates.

</details>

#### Reveal one outcome per predictor

For the real test, we would compute three continuations offline from identical question history and cached attention values. Feed each a different first vector. If calibration picked four silent steps, each continuation would get three more. Recompute the later steps from each continuation’s own history using the usual mixing rule and a common stopping constraint. Restrict the answer to the 999 one-token integers from 1 through 999. That lets us observe the probability of every allowed answer without repeated sampling.

Here is **one invented set of consequences** for the pencil question. The right answer is 42.

| First input | Model’s top answer | Probability assigned to 42 | Top answer correct? | Whose score uses this row? |
|---|---:|---:|---|---|
| Original | 48 | 30% | No | Unmodified model and A |
| Positive turn | 42 | 51% | Yes | B |
| Negative turn | 35 | 9% | No | Neither predictor |

B had **predicted** a gain of 8.8 points. The **assigned outcome** for + is a gain of 21 points (51% − 30%). A poor magnitude prediction can still select the right input. In a different round that uses the pencil problem for practice, its two targets would be +21 and −21 points. In the round scored here, both targets remain hidden until the choice is fixed.

**Now reverse the outcome.** Keep every input and both decisions the same. Suppose instead that the unchanged answer is 42, the positive turn gives 48 and the negative turn gives 35. Now B breaks a correct answer. An evaluator allowed to choose after seeing the answer key scores one in both scenarios. The advance decision gains one in the first and loses one in the second, relative to A. That is why we separately measure the best possible choice, the learned choice and the damage it causes.

In the proposed test, all three branches for a question stay in the same fold. A deployment would pay for the choice and one continuation. The offline comparison pays for all three and reuses those same results across predictors. It would not pay for three continuations per predictor.

### How to interpret the outcome

The first comparison asks whether the edits can help at all. The second asks whether the extra information lets us recognize those cases. Keeping both choices of edit available to both predictors separates those questions.

| Possible finding on the 92 questions | What we would learn | What we would do |
|---|---|---|
| Even someone with the answers could fix at most four mistakes. | These two turns offer too few useful alternatives on this sample. We have learned little about either predictor. | Stop before fitting predictors. |
| The edits can repair many mistakes, but neither predictor can pick them reliably. | Generating alternatives is easier here than choosing among them. | Stop this selection method. Keep the two findings separate. |
| Both predictors do well, with no clear advantage for B. | The shortlist may already give a simple predictor enough information. | Prefer the simpler predictor if cost warrants it. The experiment cannot establish equivalence. |
| B wins against the unchanged model and A, including losses on formerly correct answers. | The extra state may help choose one intervention at this position. | Apply the [full decision rules](#budget-and-stopping-rules), test simpler changes, then seek independent confirmation. |

For example, repairing eight errors while breaking four correct answers yields **four** extra correct answers. That misses the minimum of five even though eight examples look impressive. A five-answer margin on 92 questions is a threshold for deciding whether to invest in a larger test. It cannot establish statistical significance, a new reasoning strategy, cheaper inference or a better RL recipe.

[What we would train next](#when-should-the-extra-path-open) · [Exact controls and code](#which-information-does-each-chooser-see) · [What actually ran](#reproduce-the-static-checks) · [Prior work](#what-changed-our-minds)

### When should the extra path open?

**This is the larger question. It would require new training runs.** In the first experiment a predictor can only pick from three precomputed inputs. If simpler controls and independent replication support it, a later experiment would give a small trainable module a continuous choice over the amount and direction of the change. We call that module the **writer** because it constructs the vector that goes back into the model. A writer initialized to make zero change starts with the existing Stage 1 behavior when evaluated without noise.

**First compare training signals.** A known answer lets us differentiate its probability directly and train the writer with supervised learning. For further practice with only a grade, we can try two changes, grade both solutions and update the writer toward the better one. [Step C](#how-we-would-train) specifies the policy-gradient version. Keep the main model frozen for this comparison. Measure the cost of generating and grading the attempts, including the backward pass for the supervised alternative. Use the simpler method if it works as well at lower cost.

**Then test Weiguo’s timing hypothesis.** This comparison would train four versions from the same pretrained backbone. The letters below identify training recipes, separate from the two predictors in the first test. In each stage “open” means the model can change the token mixture through the same extra continuous path. “Closed” means it uses the ordinary mixture. Reset the new path to zero only at its first introduction. Retain it across stages when it stays open.

| Training condition | Stage 1 · Learn from demonstrations | Stage 2 · Learn from rewards | Question it answers |
|---|---|---|---|
| A. Keep the original method | Closed | Closed | How far does the token mixture get on its own? |
| B. Add freedom after supervision | Closed | Open | Does the trained mixture provide a good starting point for a richer input? |
| C. Withdraw freedom after supervision | Open | Closed | How much does a model depend on a path it already used? |
| D. Allow freedom throughout | Open | Open | Would it be better to teach the richer input from the beginning? |

A and B can share a Stage 1 checkpoint within a seed. C and D can share the other. Measure accuracy at the end of Stage 1, immediately after any path change **before the first RL update**, and at the end of Stage 2. Removing a learned path can itself damage performance in C. Record that immediate drop separately.

B versus A measures the value of opening the path late. B versus D compares the two practical recipes that finish with the path enabled. To ask whether the effect of enabling the path in Stage 2 depends on Stage 1, compare **(B − A) with (D − C)** on the same test questions. Report starting skill, final skill and learning curves together. A larger gain from a weak start may still give the worse final model.

Match the training problems, tuning allowance and evaluation budgets. Track wall time, training cost, inference latency and old-task accuracy across independent seeds. Include continued supervised training at matched cost to isolate the value of RL. Test on new problem families where shallow cues favor the wrong answer. A claim about a new algorithm would need stronger evidence, such as disrupting and restoring a predicted intermediate computation. A claim about lifelong learning would further require durable updates, revision after contradictory evidence, privacy safeguards and limits on damage to existing skills.

## Implementation reference

The **chooser** below is the small predictor in the example plus the rule for selecting one action. A **write** is one vector fed back. The **prefix** is everything the model processed before that choice. The **suffix** is what runs afterward. The model must recompute the suffix for each different first input.

[Features](#which-information-does-each-chooser-see) · [Decoder](#fixed-inputs-and-scoring) · [Dataset](#which-questions-can-we-use) · [Math](#what-the-edit-preserves) · [Fitting the direction](#how-to-pick-a-direction-without-using-the-test-answers) · [Fitting the predictors](#how-we-would-train)

### Which information does each chooser see?

The shared prefix, downstream model, cache, possible edits, answer format and per-branch budget stay identical. Only the predictor’s input changes. This avoids confounding what the predictor can see with which actions we happened to give it.

| Chooser | Allowed input blocks before choosing | What it challenges |
|---|---|---|
| Never edit | No input | Does the original checkpoint already win? |
| One global action | Mean action advantage on fit rows only | Would a constant correction suffice? |
| Shortlist | Ten selected rows in descending order, ten probabilities, original mixture, and the component of the state recoverable from log probability ratios. | Can the existing write already predict which action would help? |
| Shortlist plus residual | Same inputs plus the part of the final state orthogonal to all ten selected rows. | **Primary treatment.** Can an omitted signal improve the decision? |
| Extra features without the state | Same shortlist plus a fixed nonlinear expansion of it with 2,048 coordinates, or an independently permuted residual block. | Does adding any equally sized feature block or changing regularization account for a gain? |
| Shortlist plus whole state | Same shortlist plus the normalized original state. | Could we avoid splitting the state? |

The full embedding rows encode token identities. Include a position-matched token-ID kernel as a robustness check if different rows are nearly identical. A separate hard control would give a larger nonlinear selector all ten IDs and logits. The shortlist almost always uniquely identifies a prompt in a small sample. A difference between finite predictors would establish comparative usefulness **for those predictors**, never information-theoretic impossibility for every function of the shortlist. Hidden components can correlate strongly with visible ones.

### Fixed inputs and scoring

- **Checkpoint.** Freeze the [released supervised 1B snapshot](https://huggingface.co/DJCheng/LLaMA3.2-1B-Instruct-Latent-SFT-Top10/tree/58e69c152c3b404bd62057f848be20ed57e01fb0), including its embeddings and vocabulary head. Use eval mode and no Gumbel noise. We chose the [Latent-SFT Hugging Face evaluator](https://github.com/DJC-GO-SOLO/Latent-SFT/blob/06bafd6adab4f39b5365a1f4f905ad5ddcef7e67/eval/eval_latent_model_hf_batch.py#L62-L84) for the input convention. The Llama evaluator uses manual user and assistant headers, a boxed-answer instruction, no automatic special tokens, and the three IDs for `<think>` appended once. Record the exact IDs. A chat template that inserts a system prompt, beginning-of-sequence token or date changes the input.
- **Boundary.** The [reference loop](https://github.com/DJC-GO-SOLO/Latent-SFT/blob/06bafd6adab4f39b5365a1f4f905ad5ddcef7e67/src/modeling/modeling_stage2.py#L398-L476) takes the ten largest logits, computes softmax in float32, casts probabilities to the table dtype and sums weighted rows. If the greedy token is ID 524, discard that mixture, stop and append the closing IDs [524, 27963, 29] before generating text. ID 524 means `</`. The code concatenates the full prefix and latent sequence again for the answer and would concatenate an empty list at an immediate stop. Log and handle that edge case. The [separate SGLang evaluator](https://github.com/DJC-GO-SOLO/Latent-GRPO/blob/e70deb8ee1a9dc8908ee473f7cafb1e01fd0de93/eval/eval_low_tasks_sglang.py#L325-L344) also checks the first closing ID. Its [scheduler](https://github.com/DJC-GO-SOLO/Latent-GRPO/blob/e70deb8ee1a9dc8908ee473f7cafb1e01fd0de93/sglang_latent_reasoning_pkg/python/sglang/srt/managers/schedule_batch.py#L730-L761) makes that single ID a hard input. These are distinct evaluation paths.
- **Development material.** [pilot.json](pilot.json) contains aggregate counts and zero-based IDs in the [pinned GSM8K training file](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl). Eight for calibration, 92 for four-fold development. The [split audit](#which-questions-can-we-use) explains the rejected first draft and remaining exposure risks.
- **Calibration.** Use the eight held-aside IDs for implementation only. Record the first two ordered lists, logits, weights, mixtures and closure decisions against an unmodified reference path. Replay with cache reuse, check one batch against its unbatched counterpart and require exact zero-edit identity in the same backend. Document numeric tolerance, tied ranks and any disagreement before a run. Unexplained mismatches block the screen. The [published evaluation driver](https://github.com/DJC-GO-SOLO/Latent-SFT/blob/06bafd6adab4f39b5365a1f4f905ad5ddcef7e67/eval/eval_latent_model_hf_batch.py#L178-L209) uses FlashAttention 2, bfloat16 and sampled text. Our diagnostic uses a single deterministic backend, a **combined** 128-position calibration cap, and greedy text for these eight. Count the post-stop wrapper and answer against that cap. Record separately if limited headroom truncates the answer. This is a port check. We make no comparison to the original paper's accuracy from it.
- **Fixed depth.** Precommit to the lower median number of natural writes up to ID 524 on those eight, clamped to 2–24, using 128 for censored rows. Call the resulting number L. If more than two of eight never close, stop for diagnosis. For the controlled task, hold off closure by masking the closing and end-of-sequence IDs **before** top-k at each of L steps, then supply the wrapper below. Record when unmasked argmax would have closed. Treat a first-position natural stop as abstention for every method. Use the same forced protocol for unchanged and edited rows. Measure natural stopping separately, since this constraint can put the model off its trained distribution.
- **Primary edit.** Step one only. Use the single anchor (the shared axis) from [the 32 training examples](#how-to-pick-a-direction-without-using-the-test-answers), projected for this shortlist as defined below. Use the scalar `z = +1` and its negative, radius 0.25. Include the unchanged action. No direction search on development labels. At each subsequent silent position compute the model's usual top-ten mixture on its own history under the common stop mask. Quantize both edited and original writes the same way. Use a stable token-ID tie rule in the controlled task and log differences from the reference top-k implementation. Log mask hits, degeneracies and cache divergences. If an edit cannot be built using the shortlist and frozen axis, all actions use unchanged behavior. Count that row. Represent a missing residual as a zero block. Never use its magnitude or coordinates to decide whether the menu exists.
- **Readout.** Force the six IDs [524, 27963, 397, 59, 80175, 90] for `</think>` followed by newline then `\boxed{`. Restrict the next choice to the 999 distinct token IDs for integers 1–999, with temperature one. A final brace can be supplied without another prediction. [tokens.py](tokens.py) verified every integer both alone and in this wrapper. The softmax probability of the target is the **exact probability of success for one draw under this restricted policy**. The primary behavioral score is whether the single greedy choice is correct. Report both and the unmasked probability mass on the allowed set. Report unrestricted decoding only for the eight calibration IDs. A matched unrestricted replication on independent evaluation problems is a later requirement. A forced-format effect is a diagnostic, never a benchmark score for the original model.
- **Implementation accounting.** The full vocabulary projection is still required on silent steps. The geometry uses at most ten-dimensional row-space bases and one projected direction. Eight directions are an optional extension. No dense 2,048 by 2,048 projector is needed. Store all computation on device for a production implementation. Time synchronization and small matrix decompositions explicitly. The CPU NumPy reference defines the math only.

### Which questions can we use?

**An exact match in a released training file is a reason to reject a question for a fresh evaluation.** It does not establish that a particular checkpoint saw it. We found **92 of 100** first-draft questions verbatim in the [GSM8k-Aug supervised file](https://huggingface.co/datasets/DJCheng/Latent-Reasoning-Data/tree/43a07b926711a65efa0a546e555166e99aeff545) named in the [training instructions](https://github.com/DJC-GO-SOLO/Latent-SFT/blob/06bafd6adab4f39b5365a1f4f905ad5ddcef7e67/README.md#L98-L118). None matched the released GSM8K RL training file. Screening only for RL exposure would have missed the problem. We rejected that selection rule before making any model calls.

[Rebuild both selections](candidate_ids.py). For each check on public releases we compare the question field alone, ignoring solution text. The [source files and SHA-256 checks](check_release.py) also cover additional RL comparisons. The audit used all 7,473 GSM8K training rows for the overlap counts and the 6,677 remaining after the project's previous reservations for development selection.

| Public file | Rows in release | GSM8K training questions matched verbatim | First draft of 100 matched verbatim |
|---|---:|---:|---:|
| Supervised training | 385,531 | 6,884 | 92 |
| Supervised test | 1,319 | 0 | 0 |
| RL training | 301,852 | 0 | 0 |
| RL test | 1,319 | 0 | 0 |

1. Remove matches after Unicode NFKC normalization, case folding and whitespace removal, including a second pass replacing digit runs by a common marker. Across all train rows, masking the digits added two matches to the RL training file. 521 of the 6,677 candidates remain.
2. Require two or three sequential solution lines with one exact tagged calculation each. Each result is a distinct positive integer absent as a numeral in the question. Each intermediate appears in the next expression, and the final one equals the reference answer between 1 and 999. These syntactic checks leave 124. They cannot guarantee causal dependence.
3. Exclude 16 whose number-masked question shares a Jaccard similarity of at least 0.20 on word trigrams with any of the four release files. For the 108 remaining, join pairs meeting the same criterion or sharing a calculation. Use [the inverse-operation rule](../platform/transition_audit.py#L138-L149) for binary positive-integer calculations, and whitespace-stripped expression equality for others. This can miss equivalent decompositions.
4. Remove the most connected row eight times, with SHA-256 tie breaking. Put eight singleton components in calibration. Allocate the other components intact to four 23-question folds, largest first, breaking ties deterministically. In all, 65 questions have two calculations and 35 have three. The 100 rows belong to 76 components. The largest has five members.

This selection favors uncommon, short, easy-to-score examples. Public pretraining, other tuning sets, paraphrases, similar templates and prior human inspection can still leak information. Reserve all 100 for development. A confirmation needs independently authored problems after the rule and chooser are fixed, with entire problem families separated. No conclusion about novelty or generalization follows from these matches alone.

### What the edit preserves

Let $h$ be the state entering the vocabulary projection **after** final normalization. Let the rows of $E$ be the $k=10$ selected token embeddings, $p$ their normalized weights and $x=E^\top p$ the next input. The [1B config](https://huggingface.co/DJCheng/LLaMA3.2-1B-Instruct-Latent-SFT-Top10/blob/58e69c152c3b404bd62057f848be20ed57e01fb0/config.json) ties input and output weights. The checkpoint header lists a single token table of shape 128,256 by 2,048 and no separate language head. For an untied model, compute the invisible feature from the output rows and the write geometry from the input rows separately. Do not reuse the tied proof blindly.

**Which information can the ten scores carry?** Hold the selected IDs fixed and assume noiseless logits with known temperature $\tau$. Let $D$ be the span of all differences $e_i-e_k$, $P$ its orthogonal projector and $R$ the projector onto the span of all rows. Then

$$
\log(p_i/p_k)=(e_i-e_k)^\top h/\tau.
$$

The ratios determine $Ph$ in exact arithmetic. Adding a vector perpendicular to $D$ leaves the ratios unchanged **as long as the support is unchanged**. We use the smaller residual $(I-R)h$, invisible even to the ten absolute dot products. This deliberately leaves one possible common-offset direction unused. A downstream state also has access to the attention cache, so no claim about all channels follows. Compute $Ph$ for **both** choosers by solving for the minimum-norm vector consistent with the selected pre-softmax score differences, using a least-squares pseudoinverse at the logged precision. Using the true projection only on one side can leak rounding information. [feedback.py](feedback.py) implements the exact-arithmetic identity. Check the discrepancy on a real port. Do not pass unselected logits, a full softmax denominator or a label to this control.

This is a **local** restriction. The IDs can change, the model has other channels, and the original state lives on a learned distribution. There is no 9-bit bound. As a counterexample to a general vocabulary bottleneck, with tied embeddings spanning the full space affinely and exact full softmax, the derivative of the weighted mean is the embedding covariance divided by temperature. In every nonzero direction the variance is positive. Integrating along a segment gives strict monotonicity and therefore injectivity. Ill-conditioning, truncation and rounding are separate issues.

**Construction.** Decompose $x=Px+b$ with $b=(I-P)x$. For fixed IDs the same $b=(I-P)e_i$ holds for every normalized reweighting. Project fixed anchor columns into the orthogonal complement of the rows and take their thin polar factor $U$. Write $t=\rho z/\sqrt{1+\|z\|^2}$, with $\rho=0.25$. Feed back

$$
w(z)=x+\frac{2}{1+\|t\|^2}\left(\|b\|Ut-\|t\|^2 b\right).
$$

- At $z=0$ this is $x$. In a port, route the zero action to the exact original tensor. The reference uses rounded probabilities. For nonzero actions compute the ideal mixture from the normalized float32 probabilities in float64, then add its proposed displacement to the actual unedited tensor in float64 and cast back once. Log ideal-versus-actual norm and contrast errors. Never substitute a higher-precision baseline for just one arm.
- $Pw=Px$ since $b$ and $Ut$ are perpendicular to $D$. So every selected dot-product difference with the **input** stays fixed. Equivalently the quantities $(e_i-e_j)^\top (w-x)$ vanish. The dot products themselves can shift by a common offset.
- $Ut$ is perpendicular to $b$. The new component outside $D$ has squared length $\|b\|^2[(1-\|t\|^2)^2+4\|t\|^2]/(1+\|t\|^2)^2=\|b\|^2$. The full norm is preserved. A nonzero edit with $b\ne0$ moves outside the affine span available to reweighting the same rows.
- The positive and negative actions have equal displacement from $x$. Their midpoint is shifted along $b$. The unchanged arm is essential. If the ten rows are degenerate, use a rank-revealing decomposition. If $b$ vanishes or a usable frame is absent, abstain.

**What the proof does not give.** The selected model logits are computed *before* the edit and are trivially identical across branches. Dot products of $w$ with these rows are a diagnostic of the embedding geometry. The transformer need never compute those dot products on $w$. Its next real logits, attention, cached states, probabilities and confidence can change. This is a reason to treat the preservation rule as an experimental control until a plain edit loses.

**Why use this constraint?** For the same ten candidates, changing their weights produces a displacement in the space spanned by differences between selected rows. The proposed perturbation moves perpendicularly to that space. This separates two engineering choices. One can change the relative contributions of existing candidates or open an additional direction. The constraint is a way to compare them, with no guarantee that preserving these particular distances helps the model.

**Plain rival.** Project the same anchors onto $x^\perp$ only and take the polar factor. Rotate the whole vector on the sphere of radius $\|x\|$ by an angle giving the same chord length $2\|b\|\|t\|/\sqrt{1+\|t\|^2}$. Both edits then have identical norm and displacement. This challenger can change token-relative input scores. A further engineering rival simply adds normalized raw hidden feedback and rescales. The first rival isolates geometry. The second asks whether the proposed machinery is worth implementing.

### How to pick a direction without using the test answers

**Why we changed the first draft.** A successful chooser might be unable to improve a bad menu. Take ten independent rows in 2,048 dimensions. The space perpendicular to the rows has dimension 2,038. If a gradient has a nonzero component in that space, one independent uniform unit direction has expected squared alignment of $1/2038$ with that component's unit vector, by rotational symmetry. Its root-mean-square alignment is **2.22%**. This is a statement about the derivative at zero. It gives no percentage prediction for accuracy. A random direction is useful as a control but would make a poor sole test of the idea.

**Use a training signal we already have.** For 32 separate problems taken from the public supervised data, construct the untouched first write. For that write only, record the derivative of the log probability of the correct answer with respect to the input vector. Use the same fixed length, masking and restricted answer distribution as in development. Backpropagate through the entire dependent suffix, including all new cache entries. Freeze backbone parameters. Treat the prefix cache as fixed. Keep gradients through top-k values, with indices locally constant. Reconstruct in a differentiable implementation and compare the forward pass with the inference path. A hard argmax answer, detached downstream cache or a no-gradient decoder cannot supply this signal.

- The 32 IDs under `direction_fit_only_sft_exposed` in [pilot.json](pilot.json) are separate from the rejected draft, the calibration and development IDs, and earlier project reservations. All 32 occur in the released supervised training file. This intentional exposure allows them to serve as training data only. They contribute **no** development score. Apply the same chain criteria, and reject shared arithmetic keys or near templates within these 32 and with the 100 selected cases. No label can influence the direction from outside the 32. A weakness is that familiar problems may give tiny or unrepresentative derivatives.
- For training problem $i$ let $R_i$ project onto the span of its ten rows. Compute $g_i=(I-R_i)\nabla_{x_i}\log q_i$. Remove unavailable or effectively zero gradients, with threshold $10^{-10}$ in the reference units, and record the count. Let $u_i=g_i/\|g_i\|$. Stack these unit rows in $G$. Set the one shared axis $a$ to the leading right singular vector of $G$. This maximizes $\sum_i (a^\top u_i)^2$ over unit vectors. Using squares retains a common direction even when different questions need opposite signs. We use the uncentered second moment. This criterion does not optimize the later normalized, projected edit, nor guarantee a benefit.
- Save $a$ before opening any development outcomes. For a new question project it outside that question's ten-row span, normalize it, and use the same axis for + and −. Either sign convention is fine if locked. Use the [reference rule](direction.py) to resolve sign. Stop for a tied leading value, nonfinite gradients or fewer than 16 usable examples. Log the eigengap, leading fraction and leave-one-out stability. Do not replace examples or select a second axis by inspecting development results. In a finite-precision port, compare a projected derivative with a central finite difference on fixed-support calibration inputs. Report any support changes or low-precision ties separately.

**What makes this feasible?** At $z=0$ and for a single projected unit axis $U$, our formula has derivative $2\rho\|b\|U$. It is tangent to the allowed surface. With independent selected rows and $b\ne0$, being perpendicular to the row differences and to $x$ is equivalent to being perpendicular to all ten rows. The training target therefore selects a locally available direction. Normalizing and taking a finite step can break the local approximation. The [synthetic check](direction.py) verifies the derivative and axis calculation. It does not measure the sensitivity of a real decoder.

### How we would train

**Step A · Record the consequences of the three inputs.** Store two outcomes for each of the three actions. Let $y_{ia}$ be the 0/1 greedy result and $q_{ia}$ the probability of the correct digit string on question $i$. Use direct enumeration of all three actions. Since the downstream program is fixed and the only action occurs at the fork, these data contain every consequence of those actions under this policy. The same scores can evaluate multiple decision rules. They **cannot** estimate a new write, a different prefix policy, or an updated transformer.

**Step B · Train the two predictors.** Fit a tiny regression on the two columns $q_{i+}-q_{i0}$ and $q_{i-}-q_{i0}$. This is supervised learning from the consequences of trying all available actions. In RL terminology it is one decision with full feedback. It requires no reference silent trace, no textual rationale and no calls to a teacher. It is not full trajectory RL. An auxiliary fit to binary correctness differences checks whether the chooser needs the dense label. The direction itself still uses correct-answer gradients. This design makes no claim of learning from a black-box reward alone.

- Keep the 8 calibration rows out. Use the four fixed 23-row folds in [pilot.json](pilot.json). Fit on 69 and predict on 23, repeating once per fold. No feature or penalty selection using these outcomes.
- Default chooser is linear ridge regression. For the shortlist, compute the average of four cosine Gram matrices from a flattened ordered list of row embeddings, probabilities, the mixture and $Ph$. For each added block average that matrix with the extra cosine kernel at equal weight. Normalize every nonzero block per row. Treat missing blocks as zeros, use the original action on ineligible rows. Always include the same regularized intercept. Use ridge 1 on the **sum** loss. Fit gains with a direct solve. Choose the largest of predicted gains and zero, resolving ties in order 0, +, −. Global baseline chooses the best mean $q$ on fit rows only. Hold the action menu, regularization and score table fixed across features.
- The extra-block controls use whole $h$, a deterministically permuted residual within each fit and prediction fold separately, and a fixed seeded random nonlinear expansion of the shortlist mixture. For the latter use independent standard normal projections of the unit mixture followed by a cosine, dimension 2,048 and seed 20270102. The permutation is diagnostic only. A stronger shortlist-only model with matched tuning budget must be included in any confirmation. Report the simple contrast of shortlist versus residual alone as well.
- Report each action's accuracy, mean $q$, selection frequency, fixes, regressions, and change relative to no edit per fold and overall. Report the **same** held-out choices on greedy accuracy and $q$. The primary screening contrast is the cross-fitted change in greedy accuracy of shortlist plus residual versus shortlist alone. Report both against no edit. The [reference scorer](choice.py) implements the kernel solve and bookkeeping. Its fixture checks that changing a held-out fold's labels cannot change its own decisions. This check cannot detect a label hidden inside the features.
- Test geometry separately on the same questions with the plain rival's actions and the same chooser pipeline. Changing both the features and the permitted edits at once would be ambiguous. Always compare a fixed common direction with an equally sized feature-dependent method. If a pairing constraint fails or rounding obliterates the edit, record failure rather than replacing examples.

**Step C · Later experiment only.** The next step would train only the mean of a continuous write action, using a frozen backbone. This is a proposed extension contingent on the controlled screen. Its richer action space is **outside** the three-action ceiling.

For this later eight-dimensional variant, use the top eight orthogonal directions from the training data only if the fit supports eight independent directions. Otherwise retain a single axis with 2,048 parameters or stop. For a frozen prefix feature $f$ of RMS 1, use a trainable $8\times 2048$ matrix $W$, initially zero. For a whole-state control use the same normalized shape and for a shortlist control use $Ph$ with the same scale. A richer predictor can concatenate blocks in a separately costed experiment. Draw $\epsilon$ from an eight-dimensional standard normal and use $z_\pm=Wf\pm\sigma\epsilon$, initially $\sigma=0.25$. The deterministic deployment action at initialization is unchanged. Training includes noise even at initialization. With a frozen suffix and scalar outcome $R$, an ascent estimator for the Gaussian-smoothed objective is

$$
\widehat{\nabla_W J}=\frac{R_+-R_-}{2\sigma}\,\epsilon f^\top.
$$

This follows from the Gaussian location score and symmetry. The two evaluations are dependent with the right marginals. The sampled variable is $z$, so the learner need not assign a density to the resulting high-dimensional embedding. All model weights outside this writer stay frozen. The two actions have matching distance from the baseline at zero mean. In general their distances can differ after learning. The method has 16,384 trainable weights plus the fixed anchors. Its extra cost includes suffix recomputation and the vocabulary head.

**Why RL must earn its place.** Use $R=q$ for a low-variance diagnostic with a known answer and $R=y$ for greedy outcome optimization. Sampling a token for a binary reward estimates $q$ in expectation, while greedy correctness is a different objective. Optimize separate arms and account for the difference. Compare with a differentiable direct answer loss and with a single deterministic normalized hidden-state adapter. With top-k decoding the local derivative holds support fixed and misses jumps at rank changes. A finite perturbation can cross those boundaries. That is one reason to try a reward-only method. A fair comparison charges each arm for backward passes, all suffixes, hyperparameter search, and evaluation. Do not add the score estimator to a pathwise derivative for the same dependence.

This candidate can also fail because the projected axes have no relevant content, small edits vanish in rounding, or the reward is nearly constant. Retire it if direct supervision or plain fusion buys as much at lower cost. Tune no Stage 2 optimizer until the cheaper screen establishes signal.

## Budget and stopping rules

**Before a run.** Freeze a reviewed protocol, specify the software environment and budget, obtain project approval, and record the actual cost per prompt from calibration. Use the same backend and numerical precision across comparisons. For the new-backend parity check, compare against a separately implemented reference forward pass with the same dtype and attention kernel, ahead of testing any edits. A failure to reproduce the released input or stopping convention blocks interpretation. Do not use the earlier Qwen timing estimate for this different model.

| Proposed part | Maximum work before repeats | Decision it informs |
|---|---:|---|
| Calibration on 8 IDs | 8 natural decodes capped at 128 positions, 8 parity replays capped at 128, 8 constrained decodes | Detect a broken port, missing closures, or unusable task format. |
| Direction fit on 32 separate IDs | 32 unchanged constrained decodes plus 32 suffix backward passes, one leading singular vector | Obtain an axis entirely from training questions. Stop if the gradients cannot be trusted. |
| Opportunity on 92 IDs | 276 constrained suffixes, three per question | Stop before fitting if the best possible improvement on this menu is too small. |
| Matched plain geometry if justified | 184 additional suffixes, reusing the unchanged arm | Does preserving input contrasts help? |
| Comparisons of predictors | Reuse the same score tables | Zero additional model decodes. |
| Later continuous optimization | Separate authorization and protocol | Two suffixes per perturbation pair plus controls. No commitment. |

At most 16 × 128 + (8 + 32 + 276 + 184) × 31 = **17,548** post-prompt positions, **plus 32 suffix backward passes**, counting up to 24 silent, six forced and one answer position per constrained path. This counts generated positions, excluding prompt processing, finite-difference checks and any replay of computed states for parity with the reference decoder. Set separate limits for those checks and for memory before authorizing work. A shared prefix can save computation. Log actual processed positions including all replayed inputs. Set a separate 512-token prompt cap. Count all input positions, cache copies and wall time in a run. The checkpoint file is 2,471,645,608 bytes (about 2.30 GiB) before cache, runtime and precision overhead. A dollar or wall-time estimate without a measured backend would be misleading. Only CPU-side static checks ran here.

**Screening decisions.** The lead chose five percentage points as a provisional engineering threshold. It carries no statistical guarantee. Eight and 92 are convenience sample sizes. The screen can reject this implementation cheaply. It cannot certify the benefit. [screen.py](screen.py) implements the first two decisions below from a table of precomputed outcomes. We verified its behavior on constructed inputs, including the boundary between four and five recoverable questions. It never queries an LLM.

1. For each question compute $\max_a y_{ia}-y_{i0}$. This equals 1 only when a baseline mistake can be fixed by the two edits. If fewer than five of 92 are recoverable, the largest achievable sample gain is at most 4/92 = 4.35 points. Stop this menu. Report the separate probability ceiling $\operatorname{mean}_i(\max_a q_{ia}-q_{i0})$. The ceiling applies only to these actions, cases and decoder.
2. If enough mistakes are recoverable, score the locked choosers out of fold. Advance only if the primary chooser has **at least five net extra correct answers against both unchanged and shortlist-only**, mean $q$ also rises against both, and the gain over shortlist is positive in at least three folds. No other screen outcome counts as success. Report any damage on previously correct questions. Do not keep trying directions until something works.
3. If whole-state or simpler features recover the gain, drop the claim that the precise split is necessary. If the plain matched edit wins or is too close to justify the extra work, prefer it for engineering and treat mechanistic attribution as unresolved. A whole-state gain can still motivate studying why shortlist feedback differs.
4. A positive development signal would justify requesting **a second test**. It cannot support a paper conclusion on its own. Freeze one chooser and its competitors before a fresh test. Run paired question-level analysis on new independently generated problem families, retain related versions together, and repeat across independent direction seeds. Include a first-direction control with an isotropic random anchor, a strong within-shortlist reweighting, wider or adaptive support, simple normalized fusion, gradients without projection, and the unchanged model. Derive any trained controls from the same 32 questions and charge each backward pass. The plain comparator in the screen shares the training axis, so it isolates only the inference-time constraint. Compare to the [released post-RL checkpoint](https://huggingface.co/DJCheng/LLaMA3.2-1B-Instruct-Latent-GRPO-Top10/tree/0db191bfd8240199db894de4de800788c845cb18) as a separate replication, never as a controlled estimate of the RL effect.

**Precision.** With 20% of independent paired outcomes differing, a 92-question screen has an approximate 95% half-width of 9.1 percentage points near zero. A conventional two-sided 5% test with 80% power for a five-point effect at this discordance needs about 628 independent pairs before adjustment for clustering and multiplicity. See [the calculation](audit_numbers.py). This is a planning approximation. Overlapping cross-fit training sets, task families and common seeds make a naïve 92-row significance calculation inappropriate. For confirmation report paired fixes and regressions, per-seed changes, and intervals with questions clustered by family and uncertainty over fit seeds. Predeclare one primary comparison and account for secondary claims. Do not count multiple rollouts as independent questions. A null result with wide intervals is inconclusive. Prefer simplicity on cost grounds without declaring equivalence.

### What would count as a training contribution?

**First try to disprove the need for a new channel.** Use the same training examples, chooser comparison, calibrated depth and evaluation split on every arm. Predeclare one ordinary competitor before scoring a fresh set. Give it the same search and compute allowance. A gain over the unchanged checkpoint alone leaves open all of the explanations below.

| Competing account | Test | Decision |
|---|---|---|
| The ten candidates were adequate. Their weights were poorly calibrated. | Temperature-sharpen or flatten only the first ten normalized scores, with scale chosen on training questions. Also allow a learned rank-matched reweighting using the same hidden-state features. Keep the initial candidates fixed. | Prefer reweighting if it gives the same benefit at lower cost. A hidden-state advantage in this arm would support better control of the original mixture. |
| Ten was too small. A larger token set is enough. | Compute a 20-token and a 64-token mixture from the same logits, with original depth. Charge vocabulary and lookup costs. | If widening works as well, the claim about a specialized path weakens. |
| The chooser just recognizes model uncertainty. | Give a simple control shortlist entropy, the margins to ranks 2 and 11, total mass on the ten candidates, state norm and prompt length. This extra control explicitly sees some information outside the ten. | A tie here suggests a cheap confidence rule. It undermines a claim about a richer silent computation. |
| The extra input acts like a generic perturbation. | Compare the two signs with the choice reversed, a globally fixed action, a matched simple rotation and a normalized raw-state addition. Report changes on correct and incorrect baseline predictions. | Drop conditional control if reversal or a constant action recovers its gain. |
| A later answer format makes the result. | Test natural stopping, unrestricted output, unseen arithmetic families and other reasoning tasks in a locked replication. Group paraphrases and changed-number versions with the original. | A gain confined to the forced number grammar is an engineering observation for that decoder only. |

A three-action controller can transmit at most $\log_2 3\approx1.585$ bits through **its decision**, given the shortlist and the fitted axis. Its hidden input can be rich but the decision is small. A positive result would say that the extra information helps select a correction. The continuous writer in [Step C](#how-we-would-train) would let us test the value of sending richer information. [See the later training comparison](#when-should-the-extra-path-open). A negative would still leave other positions and actions open.

## What the literature leaves open

| What we would want to claim | Decision after the review |
|---|---|
| A model can learn to reason silently and then improve with RL. | Already demonstrated on selected benchmarks. Use the existing starting models. |
| Remove the vocabulary head, combine hidden and token vectors, add Gaussian noise or learn when to switch. | All have direct precedents. Treat these as competing solutions. |
| Use multiple good solutions to prepare a model for RL. | Multi-path latent distillation and written-data selection for later RL both exist. A specific new selection objective would have to earn its place. |
| Show **which information** can improve the next silent step while controlling for the number of steps and the operator that writes it. | Worth a bounded feasibility test. No exact match identified in the sources checked. The closest interventions below could still invalidate novelty. |
| The model discovered a new algorithm or became a lifelong learner. | Outside what even a successful first experiment would demonstrate. |

## What changed our minds

### 1. Supervision can help. It may also constrain later learning.

**What was compared?** The first paper below changes what the model learns from while it is being taught. The second starts with a supervised model and adds reward-based practice. Their scores answer different questions.

[Latent-SFT, §§4–5, Table 1](https://arxiv.org/html/2510.15522v2#S5.T1) builds intermediate targets from written solutions. It alternates encoder and backbone training, then teaches a model to generate latent distributions with an intermediate loss and explicit-token cross-entropy. In its Llama-3.2-1B comparison, replacing the vocabulary alignment with the last hidden state reduces the four-task mean from 55.8% to 47.7% at compression ratio 2 and from 52.4% to 45.0% at ratio 4. These are reported differences of 8.1 and 7.4 points. Significance for the **paired aggregate contrasts** is unknown. This ablation changed supervised training. It did not test opening an additional path later. The original paper’s equations allow a full vocabulary. The top-ten setting comes from the specific checkpoint used for RL.

[Latent-GRPO, Appendix B](https://arxiv.org/html/2604.27998v1#A2) explicitly chooses **ten** for its initialization, citing memory during RL. Its two internal supervised phases use compression ratio 2, then Gumbel training. Both belong to what we call Stage 1. The authors then start RL at a selected Latent-SFT checkpoint, using a rule for overlong rollouts, one-sided noise and special handling of the first latent decision. The RL policy explores perturbed mixtures and can change the selected tokens. The paper reports collapse when directly applying standard GRPO. It does not establish a universal capacity limit at ten.

| Model and suite, four benchmarks each | After supervised training | After latent RL | Text GRPO endpoint | Latent RL minus initial | Latent RL minus text RL |
|---|---:|---:|---:|---:|---:|
| Llama 1B, elementary | 50.46% | 58.32% | 57.98% | +7.86 pp | +0.34 pp |
| Qwen 7B, harder | 26.95% | 41.72% | 37.45% | +14.77 pp | +4.27 pp |

Macro means from the displayed rows of [Tables 1–2](https://arxiv.org/html/2604.27998v1#S4.T1), rounded. **Significance is undetermined for these differences.** The 1B and 7B settings change data, model and limits. On the harder suite the mean reported length **grew** from 1,308.5 to 1,649 positions during latent RL. It was 5,466.25 for text RL. Three hard tasks lengthened and Math500 shortened. Output lengths do not measure latency, and a comparison across checkpoints does not isolate the effect of more steps.

We found four normalized matches across the released RL and Math500 files, two exact. At most 0.8 percentage points of the Math500 gain could come directly from flipping just those four rows. Other forms of overlap remain possible. The public training scripts also consult named test files. The [audit](audit.md) explains the limits of this evidence and the differences between the paper and code.

### 2. Some groups already optimize Stage 1 for Stage 2.

**What was compared?** Four ways to prepare a model for reinforcement learning. Read each row twice. The last column measures how much the model improved during practice. The score after RL tells us which recipe finished with the highest measured accuracy.

[ATP-Latent, §4 and Appendix D.1, Table 3, p. 15](https://arxiv.org/pdf/2601.21598v1#page=15) is the direct precedent we missed earlier. It explicitly seeks a representation suited to later RL. The variants change curriculum, variational training, latent noise, reconstruction and stopping. Its RL method includes equation coherence and formatting in addition to correctness.

| Llama-3.2-1B-Instruct starting recipe | Before RL, reported average accuracy | After RL, same four benchmarks | Change |
|---|---:|---:|---:|
| CoLaR | 42.0% | 41.8% | −0.2 pp |
| Coconut | 41.7% | 45.5% | +3.8 pp |
| Coconut followed by SIM-CoT | 46.0% | 47.1% | +1.1 pp |
| ATP-Latent | 45.8% | 47.7% | +1.9 pp |

The largest increase and highest endpoint come from different starts. No paired significance test for these contrasts was available. The averages do not isolate a better initialization with everything downstream fixed. In the release, [the supervised YAML](https://github.com/zz1358m/ATP-Latent-master/blob/ee8c327a85da7b656641fb04973cac19e3114415/args/ATP-Latent-SFT.yaml#L32-L45) specifies 25 epochs against 15 in Table 2. [The launcher](https://github.com/zz1358m/ATP-Latent-master/blob/ee8c327a85da7b656641fb04973cac19e3114415/run.py#L20-L31) references modules absent from the [pinned directory](https://github.com/zz1358m/ATP-Latent-master/tree/ee8c327a85da7b656641fb04973cac19e3114415/methods). The [RL config](https://github.com/zz1358m/ATP-Latent-master/blob/ee8c327a85da7b656641fb04973cac19e3114415/args/ATP-Latent-RL.yaml#L34-L57) names test.json for both validation and test. Clarify the exact revision, split and [coherence check](https://github.com/zz1358m/ATP-Latent-master/blob/ee8c327a85da7b656641fb04973cac19e3114415/methods/sim_cot_rl_vae_end.py#L532-L557) before attempting a reproduction.

### 3. Freeing the vector can improve coverage while hurting the first answer.

[A Model with No Head and Many Thoughts, §§4–5, Table 1](https://arxiv.org/html/2608.31069v1#S3.T1) compares two ways of constructing a silent input. Soft Latent Thinking (SLT) replaces the reasoning-time vocabulary head with a small learned basis, initialized from frequent tokens and allowed to evolve during RL. The model still uses ordinary text decoding for its final answer. Across five tasks its table gives the following averages.

| Backbone | SofT-GRPO, one attempt | SLT, one attempt | SofT-GRPO, any of 32 | SLT, any of 32 |
|---|---:|---:|---:|---:|
| DeepSeek-R1-Distill-Qwen-1.5B | 61.39% | 57.32% | 85.18% | 86.22% |
| Llama-3.2-3B-Instruct | 32.83% | 26.58% | 57.06% | 60.70% |

The authors estimate one-attempt accuracy by averaging 32 draws. A small pass@32 increase can coexist with a large pass@1 decrease. **No comparative significance established.** Coverage assumes somebody can find the right answer among all attempts. This is why we will measure an advance choice without access to the answer key.

### 4. A useful computation must survive a control.

**What was compared?** These groups removed, replaced or interrupted a computation and looked at what happened to answers. If the result survives the change, the model may be getting help from somewhere else. If the score stays similar, also check whether individual fixes and regressions canceled out.

- [SWITCH, Table 6](https://arxiv.org/html/2606.13106v2#S5.T6) reports full-set 70% normal, 70% skip and 72% with norm-matched random replacements. A subset chosen for successful switching answers a different question. The full-set score change is inconclusive. [See the reporting discrepancies](audit.md#switch--260613106v2).
- [Rethinking Latent Reasoning Methods, Table 1](https://arxiv.org/html/2612.26220v1#Sx3.T1) reports 41.56% for Q-CODI with a collapsed position-specific interface and 41.94% for CODI. The difference of −0.38 points has a reported 95% bootstrap interval of [−3.4, +2.6]. It includes zero, and the single training run does not establish equivalence. The learned context can still affect attention at every position.
- [The Weight of Silence, §§3–4 and Appendix A.8](https://arxiv.org/html/2607.20952v2) intervenes before and after RL in chess. Its results caution against interpreting gains in trained weights as proof of online scratchpad use. [Final Checkpoints Are Not Enough, §§3–5](https://arxiv.org/html/2607.06648v3) shows why measuring sensitivity during training and under the actual answer format matters.
- A positive case exists. [Not All Thinking Is Created Equal, §§3.1–3.3](https://arxiv.org/html/2609.35643v1) trains small models from scratch on ProsQA-Ext, tests deeper graphs, controls local cues and traces a recurrent search computation. That is the evidentiary standard for an algorithm claim. It does not establish that math RL on pretrained language models does the same.

## The closest competitors

The unit of comparison is the **specific change to a specific step**. Names below distinguish methods that sound similar but optimize different objects. Treat unreplicated results as reports by their authors. A claim about production at a frontier lab would require evidence beyond these research papers.

| What a skeptical reviewer could say | What already exists | How it changes the decision |
|---|---|---|
| “Your Stage 1 is standard.” | [Coconut §3](https://arxiv.org/html/2412.06769v4#S3) gradually removes written steps and feeds the student's own state back. [CODI §3.4, Eq. 5](https://arxiv.org/html/2502.21074v3#S3.SS4) aligns teacher and student states across layers at a selected readout position. [Latent-SFT §§4–5](https://arxiv.org/html/2510.15522v2#S4) actually constructs a sequence of intermediate targets. | Keep these three mechanisms separate. CODI does not mask individual words and ask the student to recover every hidden vector. Start from a released model trained for the interface we want to study. |
| “Multi-trajectory teaching has been tried.” | [RDD Table 3](https://arxiv.org/html/2610.19871v1#S4.T3) gives CODI multiple answer-correct traces and also models a distribution over compressed paths. On advanced math the multi-path CODI change is 28.4→37.0% any-of-512 and 3.8→3.5% single-attempt. Significance unknown. [Selecting Diverse SFT Traces §§3–4](https://arxiv.org/abs/2609.33780v1) tests route diversity before RL on **written** traces. | Revisit Weiguo's multi-trajectory idea if a specific aggregation rule predicts transfer to later RL better than diversity selection, one good trace repeated, and RDD-style distributional supervision. Match teacher generation and filtering cost. |
| “A switching head and mode markers are known.” | [SWITCH §3.2](https://arxiv.org/html/2606.13106v2#S3.SS2) first labels high-entropy spans, then replaces text inside trained boundaries. [TARPO §3.2](https://arxiv.org/html/2606.05859v1#S3.SS2) samples a two-outcome routing head and uses top-k mixtures on latent steps. [SLPO §4](https://arxiv.org/abs/2607.19691v3) scores possible stopping lengths before RL. | Fix length and boundaries first. A better stop policy could otherwise pass the test while learning nothing new about the content of a silent step. |
| “You can already combine a token prediction with a hidden state.” | [LT-Tuning §4.3 Eq. 7](https://arxiv.org/html/2602.10229v2#S4.SS3) fuses a top-p mixture with a layer state in a supervised curriculum. [Soft Concept Mixing §2](https://arxiv.org/html/2511.16885v1#S2) mixes soft concepts into the hidden computation. [Residual Thinking Injection](https://arxiv.org/abs/2612.14564v2) adds the soft-minus-hard difference inside the next step. | Simple normalized fusion is mandatory. If it wins, use it. A geometric identity by itself is weak motivation for extra work. |
| “It may be a sparsity or training problem.” | [SofT-GRPO](https://arxiv.org/abs/2511.06411v2) scores Gumbel-perturbed soft choices. [SpaRLax §§3–4.4](https://arxiv.org/html/2610.27220v1#S3) uses a proxy gradient across reasoning steps and sparse entmax. Its support sweep gives different trends with different normalizers. [J-Comm §3](https://arxiv.org/html/2610.32871v1#S3) reweights candidates using geometric agreement. | Compare changing how mass is distributed **inside** the shortlist and widening it. A win over fixed top-10 alone cannot establish the need for a new channel. |
| “Gaussian continuous actions already exist.” | [Soft Tokens, Hard Truths §§3–4](https://arxiv.org/html/2509.19170v2#S3) adds Gaussian noise to a full embedding mixture for RL. [NF-CoT §3.5](https://arxiv.org/pdf/2606.06447v1) scores Gaussian thoughts and text. [ReLAR §§3.3–3.5](https://arxiv.org/html/2606.17524v3#S3.SS3) samples direction and scale parameters and scores pre-projection actions. [LTPO](https://arxiv.org/abs/2510.04182v4) refines vectors at test time using confidence. | Keep answer weights frozen and separate cheap answer labels from verifier-only rewards. Test a single deployable change without optimizing on the test question. |
| “You are just doing steering.” | [CLAS §3](https://arxiv.org/html/2604.24693v2#S3) learns a zero-initialized activation-dependent coefficient along a fixed direction. [Spherical Steering §3.2](https://arxiv.org/html/2602.08169v2#S3.SS2) rotates at fixed norm. [MISVO](https://arxiv.org/abs/2609.30218v2) prices local output-distribution shift. [TILR §4.1](https://arxiv.org/html/2606.29164v2#S4.SS1) projects contrastive signals onto a cross-checkpoint subspace. | A context-dependent sign or rotation is familiar. Our specific proposed control holds the next input's dot-product **differences** with the selected rows fixed while varying information available to the chooser. It guarantees no downstream invariance. |
| “Orthogonal exploration exists too.” | [Spectral Orthogonal Exploration §4](https://arxiv.org/html/2601.06160v2#S4) and [MRPO §4](https://arxiv.org/html/2602.02545v1#S4) rank or stitch text probes using trajectory geometry. MRPO adds spectral regularization to GRPO. | Their reference is a trajectory subspace. Ours is the selected token rows at one actual write. Include a dimension-matched random direction and test whether this very local constraint earns its cost. |
| “You are reusing counterfactual action credit.” | [LatentHarness §2.2](https://arxiv.org/html/2609.39740v1#S2.SS2) branches think, recall and exit, distilling changes in the emitted token's log probability alongside cost and advantage. [SubLAT Eqs. 6–8](https://arxiv.org/abs/2610.40283v1) contrasts another question's state. [Latent Thought Credit Eq. 5](https://arxiv.org/pdf/2608.01593v1#page=6) samples several answers per latent context. [Parallel Test-Time Scaling](https://arxiv.org/abs/2510.07745v4) trains a latent reward model to rank candidates. | Branching and choosing are established. In our screen all choices take the same number of silent steps. The chooser must act *before* the branches run. We can exactly evaluate a restricted answer distribution. |
| “A better initialization for RL is known.” | Alongside ATP-Latent, [PEAR §3](https://arxiv.org/abs/2602.01058v2) reweights supervised token losses for later RL, [Quagmires §3](https://arxiv.org/abs/2510.01624v1) compares criteria for picking starts, and [GradAlign §§3–5](https://arxiv.org/abs/2602.21492v2) uses validation gradients to select data. | Keep the start fixed. Reopen selection only after identifying a failure specific to a trained interface. |
| “Paired search is a standard estimator.” | [Evolution Strategies](https://arxiv.org/pdf/1703.03864) uses opposite perturbations, [contextual optimization with two-point feedback](https://arxiv.org/abs/2611.18965v1) formalizes paired evaluations, and [CA-ZODPO](https://arxiv.org/abs/2611.20635v1) uses activation-informed parameter perturbations for preferences. | Claim no new estimator. Distinguish feedback actions from parameter noise. A later reward-only recipe should beat a differentiable answer-label baseline where labels exist. |

### Who already learns to intervene?

These are the most important objections to novelty at the system level. Each paper gives us a concrete design choice or control.

| Precedent | Mechanism worth using | Remaining distinction to earn |
|---|---|---|
| [ATLAS §§3.1–3.4](https://arxiv.org/html/2601.03093v4#S3.SS4) | A small verifier scores four candidate interventions, including doing nothing, before continuing a written solution. A process reward model supplies the training labels. | Choosing before rollout is already known. Here the proposed targets are **observed changes in the final answer probability** under three writes from the same prefix. No process grader or generated solution is needed, but exact answers are. |
| [Unlocking the Black Box §§4.3–4.4](https://arxiv.org/html/2606.01243v1#S4.SS3) | Eqs. 13–15 edit an early continuous thought, use an answer-directed gradient, and mix a hidden state with an expected embedding. | A gradient-based correction to a latent step already exists. We use derivatives only on separate training problems. The held-out question has no answer-derived input. |
| [Policy Gradient Steering §3](https://arxiv.org/html/2607.27574v1#S3.SS2), [Amortized Latent Steering §3](https://arxiv.org/html/2509.18116v2#S3.SS1) and [state-conditioned direction banks §2](https://arxiv.org/html/2609.24066v2#S2.SS3) | Reuse an offline direction built from behavioral gradients, successful versus unsuccessful generations, or progress-making continuations. | Use the same fitted axis for all choosers. Include a globally chosen action. The comparative question concerns access to the omitted state component. |
| [ReFT §3](https://arxiv.org/html/2404.03592#S3.SS2), [LoRA-GA §3](https://arxiv.org/html/2407.05000#S3.SS2), [LoRA-One §5](https://arxiv.org/html/2502.01235v3#S5), [Steering Vectors as a Training Signal §§4–5](https://arxiv.org/html/2610.40998v2#S5) | Train low-dimensional interventions on a frozen model, exploit leading gradient directions or add steering to post-training. | The singular-vector fit is ordinary linear algebra. Its use on a projected **input derivative** at a known silent write must beat an ordinary learned adapter on cost or outcomes. |
| [Steering Vector Fields §3](https://arxiv.org/html/2602.01654v2#S3.SS1), [FishBack §4](https://arxiv.org/html/2605.17231v3#S4.SS1) and [signed FFN writes §3.3](https://arxiv.org/html/2607.16254v1#S3.SS3) | State-specific directions, output sensitivity and downstream directional derivatives can matter more than raw activation length. | Preserving a few logit contrasts in **input coordinates** may be useless. We need the actual task effect and a matched ordinary edit. |
| [ALUS §§3.3–3.4](https://arxiv.org/html/2612.42266v1#S3.SS3) and [LoRi §§3.1–3.2](https://arxiv.org/html/2606.05315v2#S3.SS1) | ALUS uses centered training-answer vocabulary rows to pick directions for matching the teacher’s local changes. LoRi aligns statistics of teacher and student trajectories in a low-dimensional space. | Both support taking subspace choice seriously. Our constraint uses a different ten-row space at each question, and the direction is learned from answer derivatives on separate problems. No teacher trace is supplied. Test an answer-row axis at equal rank. |
| [Tyler §3.3](https://arxiv.org/html/2606.16360v1#S3.SS3) and [PLRM §3.3](https://arxiv.org/html/2610.29385v2#S3.SS3) | Route to typed latent operators or draw a latent strategy for a trajectory. | A conditional operator is familiar. We fix the available actions and count only the result from the single action selected on a new problem. |

**An especially relevant negative test.** In [The Weight of Silence §4.6](https://arxiv.org/html/2607.20952v2#S4.SS6), switching a chess model from raw feedback to sampled token embeddings changed legal moves from 48% to 44% even before more training. After 150 update steps this variant reached 50% versus 61% for the original RL path. Significance of the difference is unknown. Sampling, gradient estimation and representation changed together. Measure any damage from changing the interface at step zero.

These precedents rule out calling the selector, gradient, low rank, latent edit or switch an independent discovery. A combination is only compelling if it changes what a deployed model can do or how cheaply it can learn. The first result that might justify a larger investment is a **reproducible one-answer gain attributable to the extra information**, after charging for the observations used to learn it. Evidence that the underlying ten-token restriction hinders *learning* additionally requires the later training comparison.

### Industry and production relevance

[Full-bandwidth Transformer, Microsoft and academic collaborators, §3](https://arxiv.org/html/2608.08888v2#S3) sends a hidden-state value through a gate conditioned on the sampled token. [ByteDance Seed's Recycler §§2.3 and 3.3](https://seed.bytedance.com/en/public_papers/recycler-cost-free-latent-reasoning-via-hidden-state-recycling) carries state across text positions. Its math GSPO runs used an internal corpus and ended manually before convergence. [The Temporal Residual §§1–3](https://arxiv.org/html/2611.29843v3#S2) studies a lightweight, initially identity-preserving retrofit and parallel training. These make late introduction and zero initialization weak novelty claims. Continuous feedback alongside a visible token, a silent step, and a recurrent network that iterates layers have different inference and training costs. Public experiments do not identify the deployed architecture of any closed assistant.

### What our earlier plan can establish

This project also has an older, separate experiment. The [deferred Qwen plan](../recipe-settings.md#stage-2-implementation-plan) uses normalized raw feedback. It has **no top-ten constraint to remove**. The [gate code](../platform/rl_plan.py#L142-L182) scores a sampled decision and digits. Without dropout or latent noise, taking the two positions on the same question at fixed weights gives the same two vectors in all eight attempts. Later stochastic answers can still provide gradients through a differentiable recurrence. This does not explore two different equal-length silent paths. [62 of 64 proposed RL practice questions](../platform/rl-plan.json#L149-L153) share at least one arithmetic fact with supervised practice. The prior [text-only screening result](../platform/screen-results.md) cannot decide this issue.

Keep the Qwen setup for the question of curriculum readiness. Adapting it to a different interface would add a second explanation for any change in score.

## Reproduce the static checks

**What ran.** The [three-number example](worked_example.py) with invented training rows, small array operations, table arithmetic, public configuration and tokenizer inspection, release question matching and selection of development IDs. No transformer forward pass, fit to real scores, optimizer step, accelerator rental or model benchmark. Agent usage was not metered here. Structural checks are deterministic observations under specified inputs. Statistical significance does not apply to the identities or file counts.

| Embedding check | Outcome |
|---|---|
| Source | First 1,024 rows, 2,048 dimensions, read as bfloat16 then cast to float64. Exactly 4 MiB from the supervised checkpoint. |
| Inputs | 128 synthetic Gaussian states. Choose ten rows by dot product within this 1,024-row subset. Cycle temperatures 1, .2, .02, .002. For this stress test only, use eight fixed Gaussian anchor columns from NumPy PCG64 seed 20270101 with thin QR, then draw eight-coordinate actions. No answer gradients were available here. |
| Row-difference rank | 9 in each case. This is the rank for the tested rows, not the amount of semantic information. |
| Largest relative norm error and largest range of ten score shifts | Below 4 × 10⁻¹⁶ and 3 × 10⁻¹⁶ respectively in float64 on this CPU. |
| Round both original and edited writes to bfloat16 | Edits still differed from baseline in 128/128. Worst relative norm difference about 0.00058. Largest range of score shifts about 0.00106. Exact preservation is lost. |
| Against the plain matched edit | Median distance between outputs was about 21% of the intervention length. The simpler rival can be geometrically quite close. |
| Other checks | Repeated rows, zero room, degenerate directions, a counterexample where an outside token enters the shortlist, a quadratic reward identity, and a synthetic cross-fold label isolation test. |

With the **first random axis only** on the same 128 synthetic states, all edits also survived bfloat16 rounding. Median displacement was 15.19% of the original vector length. The median difference from the matched plain edit was 16.51% of that displacement. This verifies the arithmetic for a fixed action. It does not exercise the proposed direction fit on model gradients. These checks cannot tell us which edit would be more useful.

These are deliberately artificial hidden states. The token set is restricted to the beginning of the vocabulary. The checks establish arithmetic feasibility, without any inference about real state geometry, useful abbreviations, or model accuracy. Numeric roundoff depends on BLAS and software versions.

Start in `latent-training/review` in a complete checkout with Python 3.12 and NumPy 2.5.5. We used tokenizers 0.22.2 and PyArrow 19.0.1 for optional external-file checks. The first seven commands below work offline. The first reproduces the teaching example with invented inputs and outcomes.

```sh
python worked_example.py
python checks.py
python choice.py
python direction.py
python screen.py
python audit_numbers.py
python verify_weight.py
```

Optional checks use only public files under their respective terms. The range request must succeed as a **partial** response. The length cap prevents an unexpected download of the full checkpoint. The safetensors header length was 16,800 bytes after the eight-byte length word. The token table is first, in BF16. [checks.py](checks.py) rejects a mismatched slice. The same [tokenizer file](tokens.py) digest was verified for the supervised and post-RL snapshots. Do not publish raw model rows or benchmark text.

First run the [data download commands](audit.md#reproduce-the-checks) in the same shell to create `data_dir`. Then run the following.

```sh
work=$(mktemp -d)
base=https://huggingface.co/DJCheng/LLaMA3.2-1B-Instruct-Latent-SFT-Top10/resolve/58e69c152c3b404bd62057f848be20ed57e01fb0
curl --fail --location --range 16808-4211111 --max-filesize 4194304 \
  "$base/model.safetensors" --output "$work/rows.bin"
OPENBLAS_NUM_THREADS=1 python checks.py --rows "$work/rows.bin"
curl --fail --location "$base/tokenizer.json" --output "$work/tokenizer.json"
python tokens.py "$work/tokenizer.json"
curl --fail --location \
  https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl \
  --output "$work/train.jsonl"
test -n "$data_dir" || exit 1
sft=https://huggingface.co/datasets/DJCheng/Latent-Reasoning-Data/resolve/43a07b926711a65efa0a546e555166e99aeff545
for split in train test
do
  name=GSM8k-Aug-$split.jsonl
  curl --fail --location "$sft/$name" --output "$data_dir/$name"
done
python candidate_ids.py "$work/train.jsonl" --release-dir "$data_dir" > "$work/pilot.json"
diff -u pilot.json "$work/pilot.json"
```

The 4 MiB tensor slice, tokenizer, 7,473-row source, two supervised files and four RL files take about 220 MiB on disk together. All files used to select rows are digest-checked. The separate [audit](audit.md) covers the denominators, uncertainty and source versions for the published results.

## A useful shortcut for the deferred two-route plan

This applies to the [earlier Qwen experiment](#what-our-earlier-plan-can-establish). It has no role in the three-input test.

The previous recipe samples eight attempts with binary rewards. At 6% success per draw, all eight are wrong with probability $0.94^8=0.610$. If the answer grammar has a **unique** accepted path, the product of its conditional probabilities including any required stop gives exact success probability. Sum all accepted paths if multiple spellings are allowed. [VeriFree §2.2](https://arxiv.org/html/2505.21493v1#S2.SS2) already uses this observation.

For the old skip/take setup let $p$ be the total success probability. Average over both gate choices before differentiating. For a group of eight iid attempts with binary rewards, population standard deviation and the exact [mean loss](../platform/rl_plan.py#L165-L182), the expected **ascent direction before any optimizer step** is $c(p)\nabla p$, where

$$
c(p)=\frac{7}{8}\,\mathbb{E}_{H\sim\mathrm{Binomial}(6,p)}
\left[\frac{1}{\sqrt{(H+1)(7-H)}/8+10^{-8}}\right].
$$

Treat $c$ as constant for differentiation. This is the finite-group identity from [Which Way Does the Bias Go?, Proposition 1 and Appendix G.7](https://arxiv.org/abs/2612.14065v2), specialized to our group mean. [verify_weight.py](verify_weight.py) enumerates 165 count patterns in each of ten constructed cases. Maximum absolute error was $8.89\times10^{-16}$ or less. Clipping, reward filtering, reusing sampled actions and nonlinear optimizers invalidate an exact optimizer-equivalence claim. This shortcut is useful engineering for that older restricted task. It supplies neither a novel GRPO method nor a measure of latent strategy discovery.

## Search scope

**Window.** Lead search on 31 December 2026 and 1 January 2027 UTC. We used the arXiv export API, earlier project literature collections, references, public technical reports, paper appendices, GitHub source and Hugging Face releases. The W22 and W23 specialists also searched cached papers, public paper pages and adjacent written-reasoning research. We reviewed the methods and tables that could change this decision. This was a targeted prior-art review, with no systematic effect-size pooling. The two reports link 63 distinct arXiv papers. That count includes background and sources checked for a single method or table.

[94 exact search expressions](search.csv) produced 11,018 entries on 130 result pages and [7,271 distinct unversioned identifiers](identifiers.txt), including 30 old-format IDs outside the modern-ID index. The union of the modern IDs with two earlier metadata caches was 16,094. **These are retrieval counts.** Search expressions have false positives. A hit is not a paper read, validated or cited. Screening by title, abstract, mechanism terms and reference lists prioritized direct competitors, unconstrained latent actions, negative results and alternative explanations. The linked primary sections above are the evidence for decisions. Some works are preprints and some are very recent.

To replay, send each `arxiv_api_search_query` to `https://export.arxiv.org/api/query` with `sortBy=relevance`, `sortOrder=descending`, `max_results=150` and successive zero-based offsets 0, 150, etc. The SHA-256 column hashes lexicographically sorted **versioned** IDs within each query, retaining duplicates and one newline per ID. The index will change. Rate limits and timeouts required retries and narrower terms. Each final logged query returned its declared count. A reviewer received HTTP 429 from Semantic Scholar and another could only verify the [workshop abstract](https://openreview.net/forum?id=UQFTJPqJAc). We do not rely on that abstract for priority. Private company experiments, work under different terminology and unindexed manuscripts remain blind spots. Before a paper submission rerun the closest searches, check new citing papers and invite independent scrutiny of the strongest competing implementation.

## Ownership and open decisions

- **Weiguo** framed the distinction between learning compression and acquiring new capabilities, challenged the top-k interface, proposed multiple teaching trajectories, and required fair budgets, explicit uncertainty and a realistic downstream goal.
- **W22, Astra 6.3** investigated latent RL, identified scalar credit versus stochastic latent actions and proposed equal-length signed branches with exact answer marginalization. **W23, Astra 6.3** traced the Stage 1 and multi-path precedents, checked the group-weight identity and proposed selecting a supervised checkpoint by cross-question feedback-gradient transfer. **W24, Sol 6.2** audited the reported numbers and released code, including data overlap, and proposed a matched pause test. [Assignment records and review outcomes](../../research/delegation.md).
- **Codex, lead** cross-checked the results, derived and tested the local edit, proposed the common action menu and feature comparison, prepared the development IDs and integrated the decision. We keep W22's equal-length comparison and a controlled decoder. W23's selector remains parked because a gradient proxy adds another variable and cannot resolve the write question. W24's pauses remain necessary when comparing curriculum architectures. They change too much for this within-checkpoint test.
- **Owner decision still open.** Whether to budget a decoder check, direction fit and development screen on the existing Llama checkpoint. D08 is proposed only. If it goes forward, publish a separate run protocol with a frozen version, reviewer, timing guard and total cap. Stop on a failed port. No decision is needed to read or reproduce the arithmetic.

[Return to the teaching guide](README.md) · [Research desk](../../research/README.md)

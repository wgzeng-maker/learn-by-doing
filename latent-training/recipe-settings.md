# Training schedule and implementation plan

**Technical review**  |  [Start with the two-minute learning guide](recipe.md) · [Working example](platform/first-step.md) · [Source and reproduction steps](platform/reproduce.md)

> **Status · Deferred.** This Qwen plan tests how to teach a silent calculation. The [current guide](review/README.md) and [technical review](review/technical.md) consider what an already trained silent model could learn next.

**Step 1 is complete.** We have run inference, gradient checks and timing probes. No training updates have been made. The numbers marked proposed are starting choices for a small experiment. No result establishes that they are optimal. A run requires a separate reviewed protocol and budget.

[Stage 1 settings](#what-we-would-train) · [When to advance](#what-controls-the-pace) · [Stage 2 implementation plan](#stage-2-implementation-plan) · [References](#open-implementations-to-learn-from)

## Schedule at a glance

| Stage | Practice | Trigger for the next step | Total optimizer budget across versions |
|---|---|---|---:|
| Step 1 · Feasibility, complete | Inference, gradient checks and timings | Keep Qwen3-0.6B. Review the proposed Stage 1 protocol and budget before training | 0 |
| Stage 1A · Written | 128 problems per pass, one version | Pass two readiness checks in a row in at most three passes | 64 or 96 on success |
| Stage 1B · Mixed | Four versions. Change half of each batch in the three short versions | Check correctness and format in every version. At most one repeat | 128 or 256 |
| Stage 1C · Full transition | One pass in each version | Save once and score all four on the same fresh questions | 128 |
| Stage 2 · RL pilot | Three starts. Four questions per batch, eight samples each | First pass the no-update replay check. Evaluate saved checkpoints only after all runs | Up to 48 |

**Total for a complete proposed trial** is 320–480 supervised updates across the branches, then up to 48 RL updates. Each successful Stage 1 branch experiences 128–192 updates including shared practice. Stage 2 requires its own decision and budget.

[Learning guide to the cost](platform/cost-guide.md) · [Timing measurements and assumptions](platform/costs.md)

### What runs today?

| Task | Implementation | What is still missing |
|---|---|---|
| Select problems and check the starting model | [Results](platform/screen-results.md), [data selection](platform/transition_audit.py) and [four input paths](platform/transition_probe.py) | No trained comparison yet |
| Control the supervised schedule | [Settings](platform/recipe.json), [controller](platform/pace.py) and [tests](platform/test_pace.py) | Connect real readiness generations to the controller and implement optimizer updates, checkpoints and restart checks |
| Run reinforcement learning | [Split and loss](platform/rl_plan.py) and [synthetic tests](platform/test_rl_plan.py) | Build model sampling, gradient replay, optimization and evaluation |

To inspect the schedule without launching training, run `cd latent-training/platform` and then `python pace.py`. This exercises [simulated scores](platform/pace-examples.json). [Reproduction guide](platform/reproduce.md)

## What we would train

| Component | Starting choice | Reason and status |
|---|---|---|
| Checkpoint | Qwen3-0.6B, pinned revision, original tokenizer | **Checked.** Use one existing model. Its exposure to public arithmetic questions is unknown. |
| Frozen weights | Freeze the original network, token embeddings, normalizations and vocabulary head. | **Checked.** Gradients can pass through frozen operations to an earlier trainable layer. Freezing a weight and detaching its output have different effects. |
| Trainable weights | Rank 8 low-rank adapters on every attention query and value projection. Scaling 1, no bias, second factor starts at zero. | **Checked at initialization.** 1,146,880 trainable parameters. The first factor can have zero gradient at the first update. No silent projector in this arm. |
| Markers | Reuse the existing thinking markers. Mask externally inserted positions. | **Checked.** In the written version, supervise the closing marker because the model has to generate it. In all versions supply the two newlines after it. No new vocabulary or switching head. |
| Silent inputs | Feed back the final normalized hidden vector twice. Preserve the attention cache and gradient path. | **Checked on five examples.** Two fixed periods in separate token positions provide a pause control. The string `..` tokenizes differently. |
| Signature | Start with none. Later add a shared zero-initialized 1,024-number vector only to silent inputs. | **[Signal checked at zero](platform/signature.md).** Match the relative scale of each cue. Report added parameters, location, signature norm and learning speed. Test a matched offset for pauses. A signature can act as a bias without demonstrating mode awareness. |
| Precision and memory | Float32, one unpadded question per pass. No quantization, autocast or activation checkpointing. | **Checked on CPU.** Validate cached vs. uncached gradients again on any new device or precision. [Why six projected steps are on hold](platform/mechanics.md). |

## Proposed supervised updates

- **Objective.** Average shifted cross-entropy over supervised positions in each example, then average examples. In a written example score the first equation, its closing marker, the last equation and EOS. In a shortened example score the last equation and EOS. No loss for the question, scheduled markers or latent inputs. Log separate losses on the first operand, remaining arithmetic, result digits and stop token, with token counts. [Why the fixed phrase matters](platform/balance-results.md).
- **Regularization.** Begin with zero attention and adapter dropout, zero label smoothing and no extra noise. This makes recomputation and cache checks interpretable. Freeze the unused distillation projector. If practice loss falls while held-out answers deteriorate, test adapter dropout in a separate run, controlling random masks during recomputation.
- **Optimizer.** Use AdamW on the adapters alone, with betas 0.9 and 0.999, epsilon 10⁻⁸ and weight decay 0.01. First four optimizer updates ramp linearly from 0.000025 to 0.0001. Then keep 0.0001 fixed. These settings have not been tuned. Do not reset Adam moments or restart warmup at the switch.
- **Batch.** Accumulate four single-example losses divided by four. Check all gradients for finite values, measure the combined norm, clip once at 1.0 and then update. Log the fraction clipped. Check the norm of each adapter factor and actual change in its product. Abort on nonfinite loss, gradient or parameter. A zero gradient on one factor at initialization is expected.
- **Order.** Use the 128 practice IDs and reserve the other two splits. Seed the first run with 508. Shuffle once per pass. During a mixed pass, use two written examples and two switched examples in every batch of four. The same problem IDs change in each short branch. The written branch keeps writing all solutions.
- **Restore.** Save the base revision, tokenizer hash, configuration, split digest, adapters, optimizer, learning-rate counter, controller state, random generator states, example order and software versions. Fork each branch from the same saved state. Replay one batch after restore and check logits, gradients and values before relying on a restart.

## What controls the pace?

The **curriculum** chooses what the model is asked to do. The **learning-rate schedule** controls how much an update changes its weights. Only the former adapts in the proposed first trial. Loss histories across a target change are hard to compare. Track training losses at each update, then decide once per pass using free generation on the same 32 readiness cases.

| Decision | Observable rule | Reason |
|---|---|---|
| Begin the transition | Two successive written checks with at least 28 valid responses and 16 correct two-equation solutions, out of 32. Give it at most three passes. | Avoid treating inability to write the required format as a failed silent step. |
| Increase the switched fraction from 50% to 100% | Require at least 24 valid responses and 12 correct final equations from each version, out of 32. Repeat the mixed pass once for everyone if needed. Stop if any version still fails. | Keep budgets paired. The control cannot quietly get more updates. An answer can be perfectly formatted and still be wrong. |
| End supervised comparison | Exactly one pass at the final setting. Lock the checkpoint and score the comparison cases once. | Keep the 128 comparison questions out of all adaptive decisions. |

**Example with simulated scores.** The first written check gives 27 valid responses and 16 correct solutions. Repeat. The next two give 28 valid and 16 correct each. Start the 50% mix. One version now gives only 23 valid responses, so all four repeat that pass. If all reach 24 valid and 12 correct, complete the final transition. If any version misses the threshold again, stop. [Try the schedule](platform/pace.py) · [Four simulated histories](platform/pace-examples.json) · [Machine-readable settings](platform/recipe.json)

The [schedule review](platform/pace-review.md) found that the original rule would accept zero correct answers. We added a 12-answer floor, tested the counterexample and kept the same schedule across all versions. This makes the outcome conditional on the weakest version passing. Keep all stopped runs in the record.

The controller checks that all readiness rows are present and rejects practice or comparison IDs. It changes the fraction of examples with abbreviated work. It never changes the numbers of silent steps within a single solution. Its tests exercise the proposed decisions, with no model or optimizer.

Two to three written passes are shared. One to two mixed passes and one final pass run separately for four versions. At four examples per update, that is **320–480 updates across the whole successful pilot**. A failed run can consume up to 352 updates if it fails the second mixed check after three written passes. This design tests a recipe that includes a controller. To attribute a gain to adaptation, compare separately with a fixed schedule under the same budget.

**Decoding proposal.** Use greedy generation. Allow 32 generated tokens for the first equation including its closing marker and 32 for the final equation including EOS. Provide the separator only after a real close in the written path. Cap failures count as failures. The short branches have the same 32-token final budget. Count every position, including two continuous steps and forced markers, for compute reporting. Use identical stopping and parsing for the final equation in all versions. The written reference receives more compute and supervision.

**Decision rule under consideration.** Require correct arithmetic, expected first operand and final answer in the last equation. For written readiness require both reference calculations, including the first operation and result, with equivalent operand order allowed for addition and multiplication. Also report the weaker answer-only score, the reversed-order sensitivity, each error type, disagreements per pair, paired 95% intervals and exact tests with correction for two comparisons. One run cannot measure between-run uncertainty. [Sample-size limitations](platform/first-step.md#what-could-this-size-detect).

## Stage 2 implementation plan

**Question.** After the same amount of RL, does the checkpoint that practiced silent reasoning solve more new problems? The first test gives the model one choice before its answer. It can skip the silent block or take both steps. It cannot yet choose between different silent calculations of the same length. [Why sampling answers alone falls short](platform/rl-transfer-review.md).

**Implementation status.** We have [a proposed split, budget and group-relative loss function](platform/rl_plan.py) and [synthetic tests](platform/test_rl_plan.py). The Qwen sampling loop, replay engine and RL optimizer are future work. These are proposed settings. No RL results exist.

### From the supervised checkpoint to the final test

| When | What the software does | Bound |
|---|---|---|
| Initialize | Load each of three starting points with the same available actions. Reset optimizer state for RL. | Original checkpoint, continued written branch and feedback branch |
| Check first | Sample eight attempts on each of four separate questions per starting point. Test reward diversity, action logs and replay. | 96 attempts in total, zero updates |
| Collect | Freeze a snapshot of the current policy. For each of four questions sample eight independent attempts. | 32 attempts per update |
| Update | Compute relative rewards within each question. Recompute sampled action probabilities and their gradients at the same weights. Apply a single combined update. | 16 batches per starting point, each practice question used once |
| Save | Save the model before RL, halfway through and at the end. No tuning against the held-out scores. | Updates 0, 8 and 16 |
| Evaluate | After all runs finish, test both routes for each saved checkpoint. Compare expected scores for the learned choices. | 64 held-out problems, 1,152 answer decodes across nine checkpoints |

The training budget is **1,536 sampled attempts** across three starting points. Count 48 planned update opportunities. If a batch provides zero signal, skip the optimizer step and log the missed opportunity. Keep the same data budget. End a failed precheck without starting the comparison.

### One attempt, in order

1. Feed the question and a fixed instruction to answer with one positive integer. Append the same opening marker. The model sees no worked example, intermediate answer or operator.
2. A new linear head reads the last 1,024 numbers and returns two scores. Initialize its weights and biases to zero. Normalize with softmax and sample **skip** or **take two**, initially a fair coin. This head adds 2,050 trainable parameters. The controller owns the markers. It never samples an exit in this version.
3. For **take two**, reuse the last hidden vector as input twice in succession. For **skip**, directly supply the closing marker. In both cases close the block once and supply the two newlines. Do not clear the cache.
4. Sample the answer at temperature 1.0 with no top-k or top-p filter. The first token may be 1–9. After that allow digits 0–9 and EOS. Use the same renormalized distribution during replay. Stop after 12 answer tokens including EOS. A missing EOS counts as a failure. A hard limit has no sampled stop action.
5. Reward a stopped exact integer answer with 1 and every other outcome with 0. Record the sampled route, tokens, action masks, log probabilities, lengths, reward and latency. There is no bonus for using a silent step or for matching the reference solution.

The restricted decoder removes much of the formatting burden. It is also a strong hint about the task. This pilot only measures positive-integer questions.

### From eight attempts to one gradient

Compute each attempt's reward minus its group mean, divided by the population standard deviation plus 10⁻⁸. A group of equal rewards contributes zero. Multiply that relative reward by the sum of the log probabilities of the sampled gate and answer actions. Minimize the negative average over all 32 attempts. Treat the relative rewards as constants. Average the four question losses equally.

This is an on-policy, group-relative policy gradient. One pass per batch, no PPO ratio clipping, no reference-model penalty and no replay across updates. It is a minimal baseline inspired by GRPO. If clipping or a reference model is added, record it as a changed recipe and include its compute.

Rebuild both continuous steps with gradients during replay. A deterministic vector and a supplied marker have no policy log probability. A later sampled token can still depend on them. Backpropagate through that dependency. Each attempt must reproduce its original action log probabilities within 0.001 in float32 before any update. Abort on a nonfinite value, invalid mask or larger mismatch.

**Proposed optimizer.** Train the query/value adapters and gate. Keep the base frozen, dropout off and the mode signature absent. Use fresh AdamW for each starting point, betas 0.9 and 0.999, epsilon 10⁻⁸, zero weight decay, gradient norm limit 1 and a two-update ramp to 0.00001. Accumulate each attempt's contribution before clipping once. Use seed 1508 and preserve the question order and random streams across starts. Record saturation of the gate, policy entropy, clipped gradients, attempts with a completion, mixed-reward groups and emitted tokens.

### Reasons to stop before spending on RL

- The same input and fixed route should give the same vectors before sampling an answer. A sampled gate permits two routes, yet the vectors remain deterministic on the long route.
- If a starting point has no mixed-reward groups in the four-question check, stop for diagnosis. Four questions can easily miss a signal. Do not declare the starting point ineffective.
- On a mixed group that takes the silent route, detach the two feedback inputs and replay. The logits should stay fixed. Compare the full adapter gradient with and without that path. If the difference is within numerical repeat noise, investigate before crediting learning to the vectors.
- A failed gate check, invalid replay or training instability blocks the run. Keep failures and spent compute in the report.

### What the held-out score means

[Proposed indices](platform/rl-plan.json) use 4 precheck, 64 practice and 64 transfer questions from GSM8K training data. None is a Stage 1 example. In **62 of 64** RL practice questions, at least one arithmetic fact also appeared in supervised practice. Both trained branches get the same questions. The base checkpoint has no such practice. The new transfer set avoids all those facts, including inverses. A [separate verifier](platform/verify_rl_split.py) checks the rows and arithmetic.

In transfer, the source solution uses the first calculation as the **right** operand of the next expression. For addition and multiplication the operands can swap. For the 35 subtraction or division cases, order matters. The method of selection is exploratory, and the checkpoint may have seen the public dataset. No official test answers were used.

At evaluation, force each route once and generate greedy digits. If the model would choose the silent route with probability 0.7 and only that route is correct, score 0.7. Averaging these scores gives the expected accuracy of the sampled gate with greedy answers. This avoids a coin flip at evaluation. Report both forced-route accuracies too. If they tie, inspect whether the gate makes any useful choices.

The primary pilot comparison is feedback versus written initialization after batch 16. Report the paired mean difference and a 95% question bootstrap interval. Also report both starting scores and improvement from each start. The base comparison and halfway results are descriptive. This single-seed check can guide a larger trial. It cannot establish a reproducible gain across training runs. Report matched attempt counts, total wall time, answer tokens, silent passes and preparation costs. Equal sample counts need not cost the same.

## Open implementations to learn from

| Reference | What it actually provides | How we use it |
|---|---|---|
| [Coconut config](https://github.com/facebookresearch/coconut/blob/27273cb8cca4bb763c041a63b036d0c3b7cbbb48/args/gsm_coconut.yaml) and [loop](https://github.com/facebookresearch/coconut/blob/27273cb8cca4bb763c041a63b036d0c3b7cbbb48/run.py#L240-L320) | Fixed epochs per stage, two vectors per step and an optional optimizer reset. | Reference for removing written work. Our proposed schedule and optimizer treatment differ. |
| [SWITCH dataset](https://github.com/LARK-AI-Lab/SWITCH/blob/1262899af4a05c930104d1c737acc51a85b372b5/src/data/coconut_swi_dataset.py#L413-L475) and [training loop](https://github.com/LARK-AI-Lab/SWITCH/blob/1262899af4a05c930104d1c737acc51a85b372b5/train_phase2.py#L725-L779) | Supervises boundary tokens, masks the continuous positions and supports replacing spans in sequence or in parallel. | Closest example of teaching boundaries. Our first comparison supplies the boundaries for the short versions. |
| [SWITCH rollout](https://github.com/LARK-AI-Lab/SWITCH/blob/1262899af4a05c930104d1c737acc51a85b372b5/src/model/coconut_swi_model.py#L651-L749) and [segmented backward pass](https://github.com/LARK-AI-Lab/SWITCH/blob/1262899af4a05c930104d1c737acc51a85b372b5/src/model/coconut_swi_model.py#L1198-L1217) | Distinguishes sampled entry from forced exit. Its segmented backward path runs latent blocks without gradients. | Check masks carefully. We propose keeping gradients through short silent blocks in a separate implementation. |
| [Latent-GRPO](https://github.com/DJC-GO-SOLO/Latent-GRPO/blob/e70deb8ee1a9dc8908ee473f7cafb1e01fd0de93/README.md#L20-L34) and [DeepSeek-R1](https://github.com/deepseek-ai/DeepSeek-R1/blob/0cf78561f1d51c84a21b2190626b21116d5c68bb/README.md#L31-L55) | The former builds RL on latent supervised practice with vocabulary-space vectors. R1 describes cold-start training and an RL-only counterpart for text. | These are precedents for the two-stage idea and the direct-to-RL control. Neither decides which initialization wins for us. |
| [Open-R1 supervised config](https://github.com/huggingface/open-r1/blob/5b6ff22b3fb7aa069c54866e517f39dfc3160e09/recipes/OpenR1-Distill-7B/sft/config_distill.yaml#L15-L48) and [GRPO config](https://github.com/huggingface/open-r1/blob/5b6ff22b3fb7aa069c54866e517f39dfc3160e09/recipes/DeepSeek-R1-Distill-Qwen-1.5B/grpo/config_demo.yaml#L15-L55) | Examples of batch accumulation, learning-rate warmup, gradient clipping, sampling groups, rewards, logging and checkpoints. | Use as reporting checklists. These are different models and training scales. |
| [Transformers Qwen3](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3/modeling_qwen3.py#L362-L425), [PEFT LoRA](https://github.com/huggingface/peft/blob/v0.17.1/src/peft/tuners/lora/config.py#L207-L243), [PyTorch AdamW](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/optim/adamw.py#L21-L34) | Embedding-level inputs, low-rank updates and optimizer settings. | Our checks use Transformers and a small PyTorch adapter. PEFT is an alternative to validate before substitution. |
| [TRL GRPO](https://github.com/huggingface/trl/blob/v0.23.1/trl/trainer/grpo_trainer.py#L823-L843) | Recomputes probabilities using completion token IDs. | A standard text trainer needs a custom rollout and replay path to reproduce continuous inputs. |
| [legged_gym terrain curriculum](https://github.com/leggedrobotics/legged_gym/blob/8fa29acc6fd1910c3d9659eef6310bdd301cde0a/legged_gym/envs/base/legged_robot.py#L421-L441) and [PyTorch ReduceLROnPlateau](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/optim/lr_scheduler.py#L1232-L1255) | One changes the difficulty of the task after observing performance. The other changes the optimizer step size. | The first inspired the readiness checks. The second illustrates a different control knob. |

Weiguo set the two-stage goal and proposed explicit mode cues, feedback-driven pacing and multiple verified teacher trajectories. Codex selected the first controls, example filters and candidate hyperparameters. The linked papers and code supply precedents. No novelty claim follows from combining them.

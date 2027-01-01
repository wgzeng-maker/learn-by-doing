# Multi-agent work log

[Research desk](README.md) · [Source records](desk.json) · [Handoff checklist](../latent-training/handoff.md) · [History](https://github.com/wgzeng-maker/learn-by-doing/commits/main/research/desk.json)

Weiguo sets direction. Codex leads research and engineering and reviews the integrated recommendation.

## Model choice

Assess difficulty, promise, error cost and compute before delegating. Reassess if the stakes change. Preserve the earlier model and link any follow-up.

- **Astra 6.3** · Challenging or especially promising work, including reviews that could change the research direction.
- **Sol 6.2** · Bounded engineering, early exploration and routine checks with clear acceptance tests.

## Assignments

The retrospective entries reconstruct earlier work. Three Sol agents produced five component reports and two reviews before this policy. Their exact starting revisions, dates and agent costs were unrecorded. Codex edited the reports.

| Task | Agent and model | Status | Evidence and disposition |
|---|---|---|---|
| [W24 · D07](../latent-training/review/audit.md) | Evidence auditor · Sol 6.2 | Reviewed | Rechecked paper arithmetic, candidate budgets and released RL data. Four normalized Math500 overlaps. The matched pause test remains relevant to the deferred curriculum question. No model runs or compute purchases. Agent cost unrecorded. |
| [W23 · D07](../latent-training/review/technical.md) | Supervision reviewer · Astra 6.3 | Reviewed | ATP-Latent compares starts before and after RL. RDD already uses multiple correct solutions. Rechecked the expected group update. Deferred checkpoint selection by gradient transfer. No model runs or compute purchases. Agent cost unrecorded. |
| [W22 · D07](../latent-training/review/technical.md) | Latent RL reviewer · Astra 6.3 | Reviewed | Kept the equal-length alternatives and exact answer scoring. The earlier skip-or-take gate never explores two different silent paths at the same length. No model runs or compute purchases. Agent cost unrecorded. |
| [W20 · D05](../latent-training/platform/pace-review.md) | Curriculum reviewer · Sol 6.2 | Reviewed | Reproduced promotion on format alone even with zero correct. Added the proposed 12-of-32 floor to the shared rule, retained paired exposures and added a regression test. This cutoff is provisional. No models or spend. Agent cost unrecorded. |
| [W19 · D05](../latent-training/platform/rl-transfer-review.md) | RL methods reviewer · Astra 6.3 | Reviewed | Identical deterministic prefixes can vary the sampled answer while leaving all silent vectors fixed. Added a common skip-or-take choice, an explicit replay check and a synthetic gate-gradient test. No models or spend. Agent cost unrecorded. |
| [W17 · D05](../latent-training/platform/review.md) | Independent reviewer · Astra 6.3 | Reviewed | The review prompted separate first-token scores, a gradient breakdown by target type and a higher-precision check of the worst case. Keep matching and teacher supervision separate. No training or spend. Agent cost unrecorded. |
| [W15 · D05](../latent-training/platform/distillation.md) | Distillation specialist · Sol 6.2 | Reviewed | Check actual token boundaries and isolate the gradient from matching teacher representations before the answer. |
| [W14 · D05](../latent-training/platform/curriculum.md) | Curriculum specialist · Sol 6.2 | Reviewed | Fix the stage schedule in advance. The released optimizer reset differs from the paper. Compare direct feedback with a pause and a detached path. |
| [W13 · D05](../latent-training/platform/data.md) | Data specialist · Sol 6.2 | Reviewed | Reserve 100 rows and exclude three similar questions. All 7,473 targets parsed. Calculator checks do not prove the full rationale. |
| [W12 · D02](../research/reviews/W12.md) | Workflow reviewer · Sol 6.2 | Reviewed | Accepted. Keep eligible tasks unassigned, name the assigner and verify the reviewed protocol before a training run. |
| [W11 · D02](../latent-training/evidence.md) | Optimization · Sol 6.2 | Reviewed | The reviewer reproduced the pilot scores. Codex clarified which losses reached the model and added pause and deletion controls to the proposal. |
| [W10 · D02](../research/check.py) | Data · Sol 6.2 | Reviewed | The reviewer identified three risks. Codex added checks for scope, run authorization and evaluation grouping. Matching actual optimizer settings to the plan still requires a human or agent review. |
| [W09 · D01](../latent-training/evaluation.md) | Architecture · Sol 6.2 | Reviewed | Both main arms already used silent inputs. This pilot cannot tell us whether silent reasoning beats written reasoning. |
| [W08 · D02](../latent-training/schedule.md) | Data · Sol 6.2 | Reviewed | The paper and one released configuration differ on reset frequency. Record the actual optimizer reset rule. |
| [W07 · D01](../latent-training/optimizer.md) | Optimization · Sol 6.2 | Reviewed | Model gradients exceeded the cap on 512 of 512 updates. This observation cannot tell us whether clipping hurt learning. |
| [W06 · D01](../latent-training/feedback.md) | Architecture · Sol 6.2 | Reviewed | Attention allows access to the original rules. A correct answer alone cannot establish use of a particular vector. |
| [W05 · D01](../latent-training/data.md) | Data · Sol 6.2 | Reviewed | The median relationship output saw only five to seven labeled families per run. More targets per puzzle did not guarantee enough practice. |

## Assignment details

Codex assigned and reviewed the retrospective entries. The team used no training budget for these reviews.

### H24 · W24 · What do the reported comparisons measure?

2026-12-31 · Reviewed · [Input revision](https://github.com/wgzeng-maker/learn-by-doing/tree/873e5bb95df6d994eaa092eba159cf7ad9e75bf2)

Codex assigned Sol 6.2 (Evidence auditor). Checking arithmetic, reporting and code paths in named sources is bounded.

**Scope and cost** · One bounded evidence memo within 25 minutes for the paired lead report. No training, paid resources, public edits or further delegation.

**Reviewer** · Codex · Finished 2027-01-01

### H23 · W23 · Does the initialization question have a direct precedent?

2026-12-31 · Reviewed · [Input revision](https://github.com/wgzeng-maker/learn-by-doing/tree/873e5bb95df6d994eaa092eba159cf7ad9e75bf2)

Codex assigned Astra 6.3 (Supervision reviewer). Separating changes to supervision from changes to the learner or reward needs independent judgment.

**Scope and cost** · One bounded evidence memo within 25 minutes for the paired lead report. No training, paid resources, public edits or further delegation.

**Reviewer** · Codex · Finished 2027-01-01

### H22 · W22 · How can reinforcement improve the silent computation itself?

2026-12-31 · Reviewed · [Input revision](https://github.com/wgzeng-maker/learn-by-doing/tree/873e5bb95df6d994eaa092eba159cf7ad9e75bf2)

Codex assigned Astra 6.3 (Latent RL reviewer). Deciding what survives the nearest RL work affects the research direction.

**Scope and cost** · One bounded evidence memo within 25 minutes for the paired lead report. No training, paid resources, public edits or further delegation.

**Reviewer** · Codex · Finished 2027-01-01

### H20 · W20 · Can the schedule advance on formatting alone?

2026-12-31 · Reviewed · [Input revision](https://github.com/wgzeng-maker/learn-by-doing/tree/223160e37d1102ceb29fb98d2eb4b22a8ac2bca3)

Codex assigned Sol 6.2 (Curriculum reviewer). A bounded deterministic controller has explicit thresholds. Small synthetic inputs suffice to test its behavior.

**Scope and cost** · One note of up to 180 words, up to 15 minutes. No model runs, purchases or external writes.

**Reviewer** · Codex · Finished 2026-12-31

### H19 · W19 · What can actually vary during RL?

2026-12-31 · Reviewed · [Input revision](https://github.com/wgzeng-maker/learn-by-doing/tree/223160e37d1102ceb29fb98d2eb4b22a8ac2bca3)

Codex assigned Astra 6.3 (RL methods reviewer). A mistaken assumption about latent exploration could invalidate the objective for both stages. This needs independent research judgment.

**Scope and cost** · One note of up to 180 words, up to 15 minutes. No model runs, purchases or external writes.

**Reviewer** · Codex · Finished 2026-12-31

### H17 · W17 · Challenge the gradient checks and teacher comparison

2026-12-31 · Reviewed · [Input revision](https://github.com/wgzeng-maker/learn-by-doing/tree/f36af7a8fa74f3dec76b8a263b5c683d480a764f)

Codex assigned Astra 6.3 (Independent reviewer). A bad read of numerical or teacher evidence could steer the entire training plan. Independent analysis of the new checks requires cross-method judgment.

**Scope and cost** · One focused review, up to 15 minutes. No model runs, downloads or spending.

**Reviewer** · Codex · Finished 2026-12-31

### H15 · W15 · Audit the CODI implementation

2026-12-31 · Reviewed · [Input revision](https://github.com/wgzeng-maker/learn-by-doing/tree/c1648508772728d1a5cefcd6bb55470ef5aba1ce)

Codex assigned Sol 6.2 (Distillation specialist). Trace targets and gradient paths through a published implementation.

**Scope and cost** · One bounded report, up to 15 minutes. No model runs or purchases.

**Reviewer** · Codex · Finished 2026-12-31

### H14 · W14 · Audit the Coconut implementation

2026-12-31 · Reviewed · [Input revision](https://github.com/wgzeng-maker/learn-by-doing/tree/c1648508772728d1a5cefcd6bb55470ef5aba1ce)

Codex assigned Sol 6.2 (Curriculum specialist). Check one published implementation against its stated schedule.

**Scope and cost** · One bounded report, up to 15 minutes. No model runs or purchases.

**Reviewer** · Codex · Finished 2026-12-31

### H13 · W13 · Check GSM8K demonstrations

2026-12-31 · Reviewed · [Input revision](https://github.com/wgzeng-maker/learn-by-doing/tree/c1648508772728d1a5cefcd6bb55470ef5aba1ce)

Codex assigned Sol 6.2 (Data specialist). A bounded audit of the training split, step boundaries and duplicates.

**Scope and cost** · One bounded report, up to 15 minutes. No model runs or purchases.

**Reviewer** · Codex · Finished 2026-12-31

### H12 · W12 · Check the handoff from GitHub to the desk

2026-12-31 · Reviewed · [Input revision](https://github.com/wgzeng-maker/learn-by-doing/tree/2f2128bde3e44e8726fb3231bd26ad2f81bb3003)

Codex assigned Sol 6.2 (Workflow reviewer). Bounded record check with a clear answer in GitHub. No change to the research design.

**Scope and cost** · One read-only review. No training or paid infrastructure. Agent cost unrecorded.

**Reviewer** · Codex · Finished 2026-12-31

[How to update these records](README.md#updating-the-desk)

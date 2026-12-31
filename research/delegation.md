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

### H12 · W12 · Check the handoff from GitHub to the desk

2026-12-31 · Reviewed · [Input revision](https://github.com/wgzeng-maker/learn-by-doing/tree/2f2128bde3e44e8726fb3231bd26ad2f81bb3003)

Codex assigned Sol 6.2 (Workflow reviewer). Bounded record check with a clear answer in GitHub. No change to the research design.

**Scope and cost** · One read-only review. No training or paid infrastructure. Agent cost unrecorded.

**Reviewer** · Codex · Finished 2026-12-31

[How to update these records](README.md#updating-the-desk)

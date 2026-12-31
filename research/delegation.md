# Multi-agent work log

[Research desk](README.md) · [Decision records and task IDs](desk.json) · [Handoff checklist](../latent-training/handoff.md) · [Revision history](https://github.com/wgzeng-maker/learn-by-doing/commits/main/research/delegation.md)

Weiguo sets direction. Codex is the primary research lead and engineering lead. Codex chooses assignments, resolves disagreements and owns the integrated recommendation.

## How we choose a model

Before delegating, assess difficulty, scientific promise, consequences of an error and cost. Record the choice while the outcome is still unknown.

| Assignment | Current preference |
|---|---|
| Challenging **or** especially promising, including pivotal scientific reviews | Astra 6.3, the flagship |
| Bounded checks, routine engineering and early exploration with limited evidence of promise | Sol 6.2 |

Reassess when new evidence changes the stakes. Record the handoff and reason for any escalation or substitution. Preserve the actual model used on earlier entries when preferences change.

## Phase one · Retrospective through 2026-12-31

Weiguo explicitly requested Sol 6.2 for the original component audits. These assignments preceded the two-model policy. Three Sol agents produced five reports and two follow-up reviews. Codex edited the reports and reconciled their recommendations. The IDs below also appear on the work board.

| Task and decision | Agent · model | Evidence and disposition |
|---|---|---|
| W05 · D01 | Data · Sol 6.2 | [Label coverage](../latent-training/data.md) varied by output. Kept sparse supervision as a possible explanation. |
| W06 · D01 | Architecture · Sol 6.2 | [Gradient paths](../latent-training/feedback.md) allow the model to bypass a vector. Proposed a swap test. No causal claim yet. |
| W07 · D01 | Optimization · Sol 6.2 | [Clipping and adapter audit](../latent-training/optimizer.md) found clipping on every model step. Its effect on learning remains open. |
| W08 · D02 | Data · Sol 6.2 | [Curriculum review](../latent-training/schedule.md) found differing reset schedules. Specify optimizer state in the protocol. |
| W09 · D01 | Architecture · Sol 6.2 | [Evaluation review](../latent-training/evaluation.md) confirmed both arms used silent inputs. Test task competence before comparing speed. |
| Review of D01 and D02 | Optimization · Sol 6.2 | Recomputed [pilot statistics](../latent-training/evidence.md). Codex clarified reader gradients and added pause and deletion controls to the proposed comparison. |
| W10 · D02 | Data · Sol 6.2 | Reviewed the research desk. Codex added [checks](check.py) for task scope, dependencies, run authorization and pilot grouping. Checking actual optimizer settings against the protocol remains manual. |

**Lead decision.** Pause the tested auxiliary recipe. The written baseline remains a proposal. W01–W04 are planned work, with no model assignments committed. No training budget was spent on these reviews. Agent usage costs were not recorded.

## Next handoff

Append a dated entry when work starts. Update it after review, including stopped investigations.

| Task and decision | Agent and actual model | Why this model, budget and scope | Evidence, reviewer and outcome |
|---|---|---|---|
| Work ID and decision ID | Role and version | Difficulty, promise, risk and cost cap | Source link, challenge, decision and any escalation |

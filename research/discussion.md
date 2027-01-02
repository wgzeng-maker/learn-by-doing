# Where we left off

Latent reasoning work continues in [its own repository](https://github.com/wgzeng-maker/latent-reasoning). Resume that project from [its current discussion](https://github.com/wgzeng-maker/latent-reasoning/blob/main/research/discussion.md). This repository retains the earlier record.

[Research desk](README.md) · [Decision register](desk.json) · [Project origins and contributions](../research-decisions.md)

**1 January 2027 · Next discussion.** What can we teach a silent reasoning step to preserve if we have no example of the right hidden vector? Can we test whether the model uses it without forcing it to follow one written solution?

**Status.** This is a design discussion about Phase 1A. We have not chosen a training target. The separate [D08 proposal](../latent-training/review/technical.md) concerns information missing from a ten-token mixture. No new experiment has been authorized. The larger aim remains [expertise that grows through work](../README.md). A better reasoning method alone would not demonstrate lifelong learning.

## What led us here

- **Weiguo** wants to test whether silent reasoning can preserve richer information than a written trace. Shorter answers alone would leave that question open. He proposed learning from multiple valid reasoning paths and flagged the risk that a selector would abandon silent reasoning before it becomes useful.
- **Working agreement.** First practice silent and written reasoning separately, with fixed budgets and no adaptive cost penalty. Then practice switches in both directions under a supplied schedule. Later let the model learn when to switch. Pause, diagnose and redesign between trials. The ordering is a hypothesis. [Related methods already exist](../latent-training/lead/switching.md).
- **How to judge progress.** Weiguo asked for direct answers, written reasoning and trained pauses as comparisons. Record which questions each approach fixes or spoils. Check changes to decisive facts and irrelevant details. He also challenged the assumption that a named calculation occupies a known hidden step. [Tests and limits](../latent-training/lead/skill.md) · [Checked predictions](../latent-training/lead/skill-review.md).
- **Latest observation from Weiguo.** AVTR has an original image for reconstruction and a useful crop or frame for reflection. We lack an obvious equivalent for general reasoning. He also asked whether a simpler crop-and-zoom system would suffice and whether continuity between training prompts and deployment helps. [Diagrams](../latent-training/lead/avtr.md) · [What the paper actually tests](../latent-training/lead/avtr-review.md).
- **Codex suggestion, still open.** Screen a teacher’s hints by whether they help the same student on the same question. A useful hint is only a candidate training target. The student might copy a leaked answer, get lucky or never learn to produce the information unaided.

## Where to resume

Take one problem with two valid solutions. What information would help both? Compare a verified intermediate result, several teacher paths and answer-only supervision. Check the closest prior methods before recommending an experiment. Keep the first discussion short and surface the decision that changes the design.

This page records the working conversation. The decision register tracks project commitments. Update this page as the open question changes and keep earlier reasoning in the linked notes and [revision history](https://github.com/wgzeng-maker/learn-by-doing/commits/main/research/discussion.md).

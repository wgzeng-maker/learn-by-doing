# Research desk

[Multi-agent work log and model policy](delegation.md) · [Project vision](../README.md) · [Training notebook](../latent-training/README.md) · [Current records](desk.json) · [History](https://github.com/wgzeng-maker/learn-by-doing/commits/main/research/desk.json)

**The open question is whether the model can solve the puzzles in writing before we hide any step.** The pilot did not establish that latent feedback helps. It tested two extra lessons. [See the evidence](../latent-training/evidence.md).

## Who owns what?

| Role | Responsibility |
|---|---|
| Weiguo, project owner | Sets direction and constraints, proposes ideas and settles major changes in scope or spending. |
| Codex, primary research lead | Owns the research question, prior work, hypotheses, controls and interpretation. Separates an interesting idea from a supported claim. |
| Codex, engineering lead | Owns the implementation, instrumentation, budget estimates, reproducibility and integration. Decides what to build within scope. |
| Astra and Sol specialists | Investigate bounded questions, document interactions and challenge each other’s conclusions. A different reviewer checks the proposed experiment. |

## From question to decision

1. **Choose.** Put one question in focus. Record the originator, alternatives, evidence, what could change our minds and the next decision. Park interesting tangents with a reason to return.
2. **Design.** The research lead states the hypothesis, nearest published alternative, fair baseline and falsifying outcome. The engineering lead costs the test and identifies dependencies. Record each assignment and model choice in the [work log](delegation.md). Ask the affected specialists for [short reviews](../latent-training/handoff.md).
3. **Review.** A reviewer challenges the strongest claim. Document the answer, split, checkpoint, targets, actual schedule, optimizer state, uncertainty method, cap and stop rule in the linked protocol. Resolve disagreements before training. A preference alone never starts a run.
4. **Run and check.** Link the protocol revision, scripts and logs. Compare planned and actual settings. Record failures, compute used, paired results, significance and limits. A second calculation checks the headline.
5. **Close.** Update the record and source note together. State what changed, why and when to reopen. Give Weiguo a brief update covering the finding, the next decision and any blocker.

## Updating the desk

The dashboard reads [desk.json](desk.json) on load. This file owns the current status and dependencies. Source notes explain the reasoning. Git keeps earlier versions. Keep stable IDs and update the date on each handoff. No private notes, credentials or unpublished customer data belong here.

- At the start of a work session read the focus decision and its dependencies. Pick the first unblocked item. Owners on planned items are proposed assignments.
- Each task names a decision, owner, source and change it could trigger. Mark work active only when it starts. Only an approved decision with a reviewed protocol and budget can support running training.
- Before publishing, run `python research/check.py` from the repository root and `python latent-training/check.py` when updating scores. The first checks references, workflow and pilot values. The second requires NumPy. Neither test can judge scientific merit.
- Update after meaningful work or a change of course. There is no background agent or calendar commitment. The dashboard shows its last loaded revision and indicates when it falls back to the bundled record.

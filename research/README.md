# Research desk

**[Resume the research discussion](discussion.md)** · Current question, working agreements and unresolved ideas.

[Multi-agent work log and model policy](delegation.md) · [Why delegate?](multi-agent.md) · [Project vision](../README.md) · [Training notebook](../latent-training/README.md) · [Current records](desk.json) · [History](https://github.com/wgzeng-maker/learn-by-doing/commits/main/research/desk.json)

| Current report | Learning guide | Technical review |
|---|---|---|
| AVTR and GFNet | [Two training diagrams](../latent-training/lead/avtr.md) | [Objectives, gates and when to repeat](../latent-training/lead/avtr-review.md) |
| Evaluating a hidden skill | [One problem, three checks](../latent-training/lead/skill.md) | [Cross-field evidence and verified counts](../latent-training/lead/skill-review.md) |
| When to train the switch | [Follow one practice problem](../latent-training/lead/switching.md) | [Compare training sequences](../latent-training/lead/switching-review.md) |
| Leading a research review | [Make a decision on real results](../latent-training/lead/README.md) | [Review the evidence](../latent-training/lead/review.md) |
| Latent reasoning proposal | [Follow the proposed experiment](../latent-training/review/README.md) | [Prior art, proposed design and stop rules](../latent-training/review/technical.md) |
| Paper and code audit | [What four experiments actually tested](../latent-training/review/audit-guide.md) | [Four papers checked against their evidence](../latent-training/review/audit.md) |
| Earlier training schedule | [Follow one problem](../latent-training/recipe.md) | [Inspect the implementation](../latent-training/recipe-settings.md) |
| Model selection | [Why the score reversed](../latent-training/platform/screen-guide.md) | [Check the numbers](../latent-training/platform/screen-results.md) |
| Stage 1 cost | [Decide what to budget](../latent-training/platform/cost-guide.md) | [Recalculate the estimate](../latent-training/platform/costs.md) |

[All Step 1 checks](../latent-training/platform/README.md) · [Earlier puzzle pilot](../latent-training/evidence.md)

**Current question.** Can a model use what its ten-token shortlist leaves out? The [review](../latent-training/review/README.md) recommends testing one adjustment on a released 1B latent model. We checked the data and the math. The experiment is proposed. No accuracy gain has been measured. The older Qwen3-0.6B curriculum remains on hold.

## Owner briefing

The overview states what changed, why it matters, the lead’s recommendation and the next checkpoint. Weiguo can redirect, pause or ask for evidence. Routine implementation details belong in the linked reports. Update the briefing revision when the recommendation or owner decision changes. Label attention as None, Optional or Needed.

The private desk can hold directions until the next work session. They do not launch jobs. If the owner requests a change in scope or resources, confirm its meaning in the project conversation before treating it as authorization. Keep private directions off GitHub.

## Two versions of every report

Publish both pages together and put the learning guide first. Link them to each other at the top. Keep the decision, evidence, uncertainty and status consistent across versions. When a result changes, correct both pages in the same revision.

- **Learning guide.** Start with a short answer and the decision it informs. Then explain one idea at a time in plain language. Let the experiment determine the length. A reader should understand why we designed the test and how to interpret it without opening the technical review. Keep the setup and rationale on the page. Use links for verification and optional depth.
- **Technical review.** Give enough detail for a second engineer to challenge or reproduce the work. Include assumptions, design choices, alternatives, exact data and settings, control conditions, code, checks, failures, uncertainty, compute and remaining risks as applicable. Distinguish what ran, what was simulated and what remains proposed. Link primary evidence and name the next decision.

Before publishing, check whether a reader coming to the project for the first time can answer these questions.

1. What problem are we trying to solve? What does the ordinary system do today, and what might be missing?
2. What input does the model get? Follow one example through training, prediction and scoring. Explain who supplies the correct answer and when each part is allowed to see it.
3. What changes between the comparisons, what stays fixed, and which alternative explanation does each control address? Identify whether a comparison uses the same trained model or separately trained models.
4. What did we measure, what did another team report, and what did we invent for illustration? State the unit, denominator, budget, size of the difference and what is known about statistical significance.
5. What would a win, a loss or an inconclusive outcome mean? Which larger claim would remain open? Give the recommendation and the next decision.

For each major decision, let the reader practice it. Present the evidence, invite a recommendation and explain which assumptions would change the answer. The [leadership cases](../latent-training/lead/practice.md) give examples.

The lead checks both pages against the same evidence. For a new report add its paths to `reports` in [desk.json](desk.json) and link both versions in the relevant notebook. The desk checker verifies that the pair exists and links both ways. The work log, code and data files are supporting material.

## Who owns what?

| Role | Responsibility |
|---|---|
| Weiguo, project owner | Sets direction and constraints, proposes ideas and settles major changes in scope or spending. |
| Codex, primary research lead | Owns the research question, prior work, hypotheses, controls and interpretation. Separates an interesting idea from a supported claim. |
| Codex, engineering lead | Owns the implementation, instrumentation, budget estimates, reproducibility and integration. Decides what to build within scope. |
| Astra and Sol specialists | Investigate bounded questions, document interactions and challenge each other’s conclusions. A different reviewer checks the proposed experiment. |

## From question to decision

1. **Choose.** Put one question in focus. Record the originator, alternatives, evidence, what could change our minds and the next decision. Park interesting tangents with a reason to return.
2. **Design.** The research lead states the hypothesis, nearest published alternative, fair baseline and falsifying outcome. The engineering lead costs the test and identifies dependencies. Record each assignment and model choice in [desk.json](desk.json). Ask the affected specialists for [short reviews](../latent-training/handoff.md).
3. **Review.** A reviewer challenges the strongest claim. Document the answer, split, checkpoint, targets, actual schedule, optimizer state, uncertainty method, cap and stop rule in the linked protocol. Resolve disagreements before training. A preference alone never starts a run.
4. **Run and check.** Link the protocol revision, scripts and logs. Compare planned and actual settings. Record failures, compute used, paired results, significance and limits. A second calculation checks the headline.
5. **Close.** Update the record and source note together. State what changed, why and when to reopen. Give Weiguo a brief update covering the finding, the next decision and any blocker.

## Updating the desk

1. Read the focus decision and its prerequisites. A planned role is a suggestion. The lead chooses when to assign work. An active review gives no permission to run training.
2. Edit [desk.json](desk.json) and the relevant source note. Update the UTC date. Keep work IDs stable. For specialist assignments, add an entry to `handoffs` before starting. See [the field guide](records.md).
3. Run the following from the repository root. The first command regenerates the [work log](delegation.md) from the same records the dashboard reads. The others check consistency and exercise failure cases.

```sh
python research/check.py --write
python research/check.py
python -B research/test_desk.py
```

For score changes, run `python latent-training/check.py` with NumPy. Review the diff and publish the related files together. These checks validate records. They cannot approve spending, prevent external jobs or judge scientific merit.

The owner’s private dashboard reads the public record on load and manual refresh. It displays the loaded revision and warns if it has to use a saved copy. No background process runs. Keep all private notes, credentials and unpublished customer data out of the repository.

# Research desk

[Multi-agent work log and model policy](delegation.md) · [Why delegate?](multi-agent.md) · [Project vision](../README.md) · [Training notebook](../latent-training/README.md) · [Current records](desk.json) · [History](https://github.com/wgzeng-maker/learn-by-doing/commits/main/research/desk.json)

[Training recipe](../latent-training/recipe.md) · **[Step 1](../latent-training/platform/README.md) checks a pretrained math model before we invest in training a teacher.** The pilot did not establish that latent feedback helps. It tested two extra lessons. [See the evidence](../latent-training/evidence.md).

## Owner briefing

The overview states what changed, why it matters, the lead’s recommendation and the next checkpoint. Weiguo can redirect, pause or ask for evidence. Routine implementation details belong in the linked reports. Update the briefing revision when the recommendation or owner decision changes. Label attention as None, Optional or Needed.

The private desk can hold directions until the next work session. They do not launch jobs. If the owner requests a change in scope or resources, confirm its meaning in the project conversation before treating it as authorization. Keep private directions off GitHub.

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

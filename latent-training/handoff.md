# How to hand off a training decision

[Current question and decision log](README.md)

**Lead before work starts.** Write one question, the comparison that answers it, a budget and what would change the decision. Assess each task and record the chosen model [before delegation](../research/records.md). Give each a separate file and a neighboring component to check.

**Specialist report · two linked versions**

Write a teaching guide for the owner and a technical review for the team. Open the guide with the decision. Walk through the ordinary setup, why each change matters, what the model sees before and after the change, and how one answer earns its score. Keep the guide readable on its own. Include the exact data, controls, limitations and reproducible procedure in the technical review. Follow the [report checklist](../research/README.md#two-versions-of-every-report).

**Review questions**

- What did you verify? Link the code, measurements or original paper.
- What is still a hypothesis? Which other component could explain the result?
- What is the cheapest check that would change your advice? What should stay fixed?

**Lead before a run.** Have a second agent challenge the strongest claim. Reconcile conflicting recommendations. Record dataset groups, exact checkpoint, training targets, update count, optimizer state, controls, cost cap, primary measure, uncertainty method and stopping rule. Flag any substantial opportunity to save time with a GPU, with measurements or an explicitly labeled estimate.

**Lead after a run.** Check the scores independently. Close each handoff with the evidence, reviewer and outcome. Add one short entry to the decision log, link the evidence, preserve negative results and name the next decision. If a comparison changed multiple things, say which conclusions remain unresolved.

## Example handoff

If we double the training schedule, ask data to count new examples versus repeats. Ask optimization to check whether warmup, decay or resets also changed. Ask evaluation to distinguish gains per example from gains per hour. A longer run by itself cannot explain which change helped.

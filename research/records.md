# Recording an assignment

[Desk](README.md) · [Current data](desk.json) · [Generated log](delegation.md)

## Before delegating

The lead links a work ID to a decision, names a role and checks dependencies. Choose the flagship for a challenging **or** especially promising mission. Use the less costly model for routine checks and lower-priority exploration. Verify the available models before selecting. Record substitutions explicitly.

Copy the following example into `handoffs` only for a real assignment. This example uses placeholders. Set the linked work item to `execution: Specialist` and `state: Active`. Update the desk date. Save the exact revision the agent will inspect.

```json
{
  "id": "H<number>",
  "task": "W<number>",
  "agent": "<specialist role>",
  "model": "<actual model and version>",
  "basis": "Standard",
  "reason": "<difficulty, promise, error risk and why this model>",
  "budget": "<scope, time or compute cap>",
  "revision": "<40-character input commit>",
  "assignedBy": "Codex",
  "started": "YYYY-MM-DD",
  "reviewer": "<who checks the outcome>",
  "state": "Active"
}
```

Use `Flagship` or `Standard` for new records. Reserve `Retrospective` for the seven original entries with incomplete dates. If the chosen model is unavailable, record the fallback under `substitution` and keep the actual model in `model`.

## After review

Set the assignment and work item to `Reviewed` or `Stopped`. Record `finished` in UTC, a repository path in `result` and a concise `outcome`. Include the evidence, any disagreement, what the lead decided and actual cost if known. Preserve negative results. To escalate, close the first assignment, add a new ID with `follows` pointing to the previous ID and explain what changed. Never relabel a past assignment with a newer model.

## Training is a separate decision

A work item can become `Running` only when its focus decision is `Approved` and prerequisites have been reviewed. Record `approvedBy`, an independent `reviewer`, a specific `budget`, the repository path `protocol` and `protocolSha256` from `sha256sum path/to/protocol.md`. Revisit approval if the protocol changes. Record the source revision, actual settings, compute used and any deviations with the results. These fields document authorization already given.

[Run the checks and regenerate the log](README.md#updating-the-desk)

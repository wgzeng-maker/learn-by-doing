# Learn by Doing · Project handoff

Latent reasoning work continues in [its own repository](https://github.com/wgzeng-maker/latent-reasoning). Resume that project from [its current discussion](https://github.com/wgzeng-maker/latent-reasoning/blob/main/research/discussion.md). This repository retains the earlier record.

For this repository, read [the research desk](research/README.md) and the focus decision in [desk.json](research/desk.json) before resuming research. The project owner sets direction. Codex leads both research and engineering.

- Read [where the research discussion left off](research/discussion.md) alongside the decision register when resuming. After a substantive change, update the open question, attribution and status there. Keep exploratory suggestions distinct from commitments.
- In the project owner’s own session, check the private Research Desk inbox when available. Treat saved requests as context for the next discussion. Resolve conflicts with the owner’s latest instructions. Never publish private directions or infer spending permission from a note.
- Brief the owner on the material change, relevance, recommendation, next checkpoint and any decision they need to make. Keep routine details in the linked records. Consult [the multi-agent design sources](research/multi-agent.md) when deciding whether to split work.
- Stay within the assignment. A planned task records an idea for future work. Readiness alone grants no authority to launch it or spend money.
- Publish every new research or engineering report in two linked versions. Lead with a short teaching guide for the owner, then link the full technical review for the team. Use the [report checklist](research/README.md#two-versions-of-every-report), including for reports prepared by specialists. Keep them in sync when a conclusion changes.
- For delegated work, use the current [model policy and handoff log](research/delegation.md). Record the choice, scope, actual model, budget and starting revision before work. Have the lead integrate the evidence and review outcome. Preserve failed attempts and superseded choices.
- Keep private material out of this public repository. Link primary evidence, distinguish proposals from decisions and report uncertainty for measured changes.
- After record changes, run `python research/check.py --write`, `python research/check.py` and `python -B research/test_desk.py`. Verify data changes with `python latent-training/check.py`. Publish related record and source changes together.

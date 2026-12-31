# When should we use another agent?

**Default to one lead.** Delegate when work can proceed independently or a second judgment could change a consequential decision. A specialist returns evidence and a recommendation. Codex resolves conflicts and reports what matters to Weiguo.

## Apply it to the next decision

The written baseline is still proposed. Codex would first define a correct solution from the early rules. Once that definition is fixed, a data specialist can check answer leakage while an evaluation specialist estimates sample size and cost. If the latter needs the final eligible sample count, label the estimate provisional until the data report arrives.

One person owns each file. The lead reconciles both reports against the same input revision and budget. A separate reviewer tries to disprove the comparison before training. If the eligible sample is too small for the promised precision, revise the claim or stop. More agents cannot fix a missing control.

## What informed this design?

| Source | Finding or advice | How it changes our process |
|---|---|---|
| [Anthropic, How we built our multi-agent research system](https://www.anthropic.com/research/multi-agent-research-system) | Their search system assigns independent subtasks and spends substantial extra tokens on coordination. | Bound the question, sources, scope, expected artifact and cost before delegating. Keep tightly coupled design choices with the lead. |
| [OpenAI Agents SDK, Orchestrating multiple agents](https://openai.github.io/openai-agents-python/multi_agent/) | A manager can call specialists and stay responsible for synthesis. Transferring conversational control has different behavior. | Our work log uses “handoff” for a scoped assignment. Codex retains responsibility for the overall answer. |
| [OpenAI, Subagents](https://learn.chatgpt.com/docs/agent-configuration/subagents) | Parallel reviews and exploration can reduce context pressure. Concurrent edits can create conflicts. | Share immutable inputs and give each specialist a distinct output. The lead edits the shared records. |
| [Cemri et al., Why Do Multi-Agent LLM Systems Fail?](https://arxiv.org/abs/2503.13657v3), MAST categories 1–3 | The authors document task drift, missed information and incomplete or incorrect verification. | Reproduce one specific failure. W12 checks that a valid assignment cannot bypass an unfinished prerequisite. A reviewer must challenge the scientific interpretation separately. |
| [Kim et al., Towards a Science of Scaling Agent Systems](https://arxiv.org/abs/2512.08296v3), §§4–5 | Results varied with task structure. Some work divided well and sequential planning often suffered. The study covers a limited set of tasks and architectures. | Keep sequential stages under one lead. Measure whether specialist work changed the decision, caught an error or saved time at the recorded cost. |

The industry pieces describe practice. MAST classifies observed failures. The scaling results depend on the benchmarks, model families and prompts. None establishes an advantage for our Astra and Sol combination. That routing policy reflects Weiguo’s priorities. We have no measured productivity gain for this team.

## What reaches the project owner?

Report one material change, its consequence, the recommended action and the next checkpoint. Surface conflicting evidence, a costly commitment, a change in research direction or a blocker that needs a decision. Keep routine checks, model assignments and raw scores in the work log. A quiet update can say that no decision is needed.

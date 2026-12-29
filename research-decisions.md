# How Learn by Doing took shape

[Project vision](README.md) · [Walking experiment](experiment.md)

[@wgzeng-maker](https://github.com/wgzeng-maker) could spend hours with an AI agent figuring out why an idea failed. When the problem turned up in another form, the human was often the one who recognized it. **What would it take for the agent to catch the mistake first?**

The starting hypothesis was that fixed model weights limit what an agent can learn on the job, even with good notes and tools. The harder goal is to learn **a lesson and the conditions where it applies**, revise it when evidence changes and preserve unrelated skills.

## Who did what

| Contributor | Contribution |
| --- | --- |
| **@wgzeng-maker, project lead** | Framed the problem, proposed mechanisms, set cost constraints, chose applications and challenged what the experiments could actually show. |
| **ChatGPT and Codex** | Proposed mechanisms and controls, researched prior work, designed the specific experiments, wrote the code and tests, ran simulations, analyzed results and produced the maps and reports. |
| **Claude** | Proposed alternative animal experiments and offered a critique in a separate exchange. |

The lead delegated coding and reviewed demos, audits and analyses. ChatGPT and Codex performed the code checks and test runs. The project record contains no independent human replication.

The README also reflects that division of work. The lead asked for [a first-person account](https://github.com/wgzeng-maker/learn-by-doing/commit/b176ffc15f8fc14847d42b72a34c09946a41c988) and then asked to [open with the fixed-weight hypothesis](https://github.com/wgzeng-maker/learn-by-doing/commit/f3e1392c005538abe2fe1b09f151e9110e960f32). Codex drafted those revisions and wrote this page.

## Decisions that changed the design

### What earns a place in the weights?

@wgzeng-maker proposed letting lessons sit in memory for a while. An agent could distill a principle from several experiences, try it at work and flag it for training if it came up often. The lead then challenged that shortcut.

> The model might retrieve something that does not really help.

The assistant suggested running a task with and without the memory. The lead questioned the cost of doubling the work, the noise in the comparison and what a short-term score would miss. On a car project, a single insight could prevent years of wasted work without improving today’s score. That distinction eventually shaped the [case selection experiment](#did-helpful-memories-make-good-training-data).

### Why move from language to an animal?

Training a large model was expensive. @wgzeng-maker suggested studying muscle memory in a small simulated animal. The assistant proposed a spider choosing a direction from vibrations. The lead wanted an animal that could push off, land and adjust. Later, the lead questioned whether ordinary walking would need long-term memory at all. That made it important to test a skill after conditions changed.

### How does experience get back into memory?

@wgzeng-maker spotted a missing step in the assistant’s diagram.

> There is no edge going into the latent memory bank that updates what is in the bank

The incoming arrow only asked for a lookup. The lead also asked how an action changed the body and how the agent’s goal, sensations, recent history and beliefs about its surroundings shaped a query. Working memory had to carry information the bank and weights might not yet contain.

Codex implemented a loop that read before moving. After a stride it used speed, tilt and foot contact to decide whether to create or update an entry.

@wgzeng-maker proposed encoding experience as **one revisable memory that could guide a decision and later help train the agent**. The lead and the assistant explored using a second network to generate weights. In the walking controller, Codex used one stored vector to guide a movement and its updated version to propose a weight change. Codex added a check against recent examples. It could miss damage to an older skill absent from those examples.

## What the public experiment established

Codex gave a simulated eight-legged robot a gait and a target speed. After practice in six corridors, the wind reversed in one. The robot got 16 strides to adjust. Codex then cleared temporary memory and measured the first stride back in each corridor. Only the 32 adjustable weights carried experience into the test.

| [12 fresh courses](experiment.md#what-happened) · mean speed error | Changed corridor | Increase in the other five |
| --- | ---: | ---: |
| Full memory system | 8.33 mm/s | 0.86 mm/s |
| Simpler update checked against recent examples | 9.01 mm/s | 1.08 mm/s |

Lower is better. Both 95% intervals for the paired differences included zero. **The experiment couldn’t establish a winner or show equivalence.** The controller could measure how far it was from the target speed. An engineer waiting years to see whether a car design worked has a harder problem.

## How the collaboration worked

@wgzeng-maker gave the agents time to explore, then asked them to account for how they had spent it. When early proposals resembled established methods, the lead asked for stronger prior-work checks before another round of experiments. For design reviews, the lead requested one loop at a time, in plain English, and annotated the diagrams directly.

### Bringing in a second opinion

The project lead asked Codex for four prompts, took them to Claude and brought the replies back. Claude proposed a crab that learns what danger looks like, a rabbit that keeps temporary changes when they improve predictions, and a forager trying to work out which part of a trip caused an illness.

@wgzeng-maker cautioned against taking any reply on authority. Claude said it had seen only the title of the forager proposal during the final review. It also reported a rabbit simulation without supplying code or seeds. Codex built a separate test. The rabbit’s rule missed the proposed threshold for improvement over a simple learner that limited each correction. Codex recommended dropping that rule as the leading candidate.

## Did helpful memories make good training data?

@wgzeng-maker chose **engineering teams debugging failed builds and tests** as a first application. The lead requested two linked maps of the literature and the system, one for a language agent and one for a nonverbal animal. Codex built both and designed a test of the earlier idea that a helpful memory deserves a place in training.

A checkout test expects `100` and gets `90`. Did a previous test leave a discount active, or did a pricing setting change? The agent has to pick a check to run first.

In a separate notebook, Codex simulated 256 work histories. Within each history, Codex ranked 64 cases by how much removing each one hurt performance on 32 review cases. Each chosen set trained a small model with six weights. It then faced 256 fresh cases with lookup disabled.

| Cases kept for training | Useful first check, on average |
| --- | ---: |
| 16 highest individual scores | 54.0% |
| 16 at random | 56.9% |
| 16 chosen together to represent the full set | 61.7% |
| All 64 | 63.6% |

**Ranking cases by individual help did worse than random selection here.** Measuring the loss from removing one case among 64 answered a different question from choosing 16 that work well together.

These results are from the stable part of the simulation. Both checks’ outcomes were available during training. The language model’s role was scripted. There was no customer trial.

<details>
<summary><strong>More decisions on teaching, delayed feedback, evolution and silent reasoning</strong></summary>

### Turning a rare experience into lessons

@wgzeng-maker separated *how to generate practice* from *what to commit to weights*. A teacher with project history could prepare exercises. A student could explain a lesson in its own words, challenge it and ask for missing context. The lead then questioned how an inexperienced student could even know what to ask, how many model calls this would cost and whether training on the answers was closer to supervised fine-tuning.

In Codex’s numerical prototype, a programmed rule requested more examples where neighboring answers changed sharply. The lead pointed out that calling this a student “asking questions” overstated what the learner did.

### Learning before the answer arrives

For decisions with delayed outcomes, the lead suggested checking a design against engineering principles and the evidence available now. Codex explored how to revise earlier updates when a measurement arrived. Replaying a prediction a hundred times still leaves just one prediction.

### Can the agent run its own training?

@wgzeng-maker challenged an early idea of exposing training as a tool call. A system that needs an expert model to design, judge and debug every update would assume much of the capability the project was trying to build. The lead asked the agents to say which steps require model inference, which need training and which plain code can handle.

### What changes during a lifetime?

The lead proposed that evolution might tune how quickly temporary changes become lasting. Codex ran a population search in which simulated animals could inherit how strongly to retain different parts of a jump, while each animal learned its own correction. The simulator supplied the movement and the possible rules. The result concerns artificial selection in that simulation.

The lead also asked whether the model could change its weights while producing an answer. Codex tested a tiny character predictor. Reinforcing its own guesses changed its behavior and worsened prediction on unseen text in all three runs.

### What was the “model” in the demo?

When an early report described an AI improving, the lead pressed for the model’s name and which weights actually changed. The interactive tool picker used a small classifier. A separate experiment with verified feedback updated the last feedforward projection of SmolLM2-135M between jobs. It chose among 15 predefined tools. Neither experiment measured general reasoning gains.

### Can a model keep alternatives open before it commits to words?

@wgzeng-maker suggested that committing to a word might discard useful alternatives. Could a model alternate between words and continuous internal states? Would training on written answers bias it toward words anyway? Codex used a small network to test what it could still answer after the input disappeared. Alternating between words and hidden states in a language model remained untested here.

</details>

## What remains open

@wgzeng-maker set two tests for novelty. **Which components already exist? What does connecting them let the system do that a simpler method cannot?** The review found precedents in [continual learning with hypernetworks](https://arxiv.org/abs/1906.00695), [self-adapting language models](https://arxiv.org/abs/2506.10943) and [continuous reasoning](https://arxiv.org/abs/2412.06769). A new contribution at the system level remains to be demonstrated.

The [project vision](README.md) ends with a test that still lies ahead. Give two agents the same model, tools, work history and budget. Let one keep selected weight updates. Months later, on an unfamiliar problem, **which agent catches an old mistake without a reminder, and how much human supervision does each need?**

---

*Sources for this retrospective include the project conversation, Claude replies supplied by @wgzeng-maker and saved experiment records. This repository contains the [walking report](experiment.md) and [figure](results.svg). The other prototypes and notebook results are working materials outside this repository.*

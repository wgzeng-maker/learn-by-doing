# Learn by Doing

**After six months of working with an AI agent, what should you no longer have to explain?**

I started this project because I kept spending evenings auditing an agent’s work, debating its conclusions, and teaching it how to spot a mistake. We would fix the problem together. A week later, the same mistake would turn up in a different form.

I want the time we spend teaching an agent to pay off on problems we haven’t seen yet.

## The vision

Imagine an engineering team working with one agent across several generations of electric cars. On its first project, the agent recommends a battery design based on tests run at room temperature. An engineer asks what happens on a freezing morning. The team runs a cold-start test and changes the design.

Two years later, the agent is reviewing a new charging system. Before anyone asks, it notices that every test began with a warm battery. It proposes the missing experiment, explains which design decision depends on it, and identifies what result would change its recommendation.

That’s the kind of expertise I want an institution to accumulate over years of work. A lesson learned by one team should improve the questions the next team knows to ask.

## The research goal

**Build an agent that can decide which experiences should change how it works, learn when those lessons apply, and revise them when the evidence changes.**

An agent can already consult notes, tools, and past decisions. But what makes it think to look up a cold-start test while reviewing a charger? My hypothesis is that some experiences should also change the model’s weights, so they influence what the agent notices even when the original notes are absent.

I call this **selective internalization**. The hard part is deciding what deserves to last.

| Decision | What the agent needs to learn |
| --- | --- |
| What to keep | Which detail changed the outcome? Which details were incidental? |
| When to commit | Does the evidence justify a lasting update, or should the lesson remain tentative? |
| When to apply it | Which features of a new situation make the old lesson relevant? |
| When to revise it | Can the agent correct an obsolete belief while preserving skills that still work? |

## How we’ll know it works

Give two agents the same starting model, project history, and tools. Let one also make selective weight updates. Then give both unfamiliar work under the same resource budget.

The learning agent should need fewer repeated corrections, catch relevant risks earlier, and maintain performance on unrelated tasks. We should be able to trace a change back to the evidence behind it and undo it safely. We’ll also remove access to past notes in a separate test to see what the model can do on its own.

## Where the project stands

We started small enough to inspect every update. In a simulation, an eight-legged robot practiced walking through six corridors. We reversed the wind in one corridor and gave it 16 strides to adapt. Then we cleared its temporary memory and tested its first stride in all six.

**Could it fix one skill without damaging the other five?**

![First-stride speed error after the wind changed. Keeping recent examples helped the robot adjust while preserving other skills.](results.svg)

The full system and a simpler method that checked updates against recent examples performed similarly. Both did better than our attempts to replace the examples with a compact statistical summary. [Read the experiment and its limits](experiment.md).

The robot had a clear target speed. An engineer might wait years to learn whether a design decision was right. **How can an agent learn from a rare, consequential experience while the strongest evidence is still months or years away?** That question remains open.

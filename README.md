# Learn by Doing

## The bottleneck I keep running into

I can work with the same AI agent for six months, run hundreds of experiments with it, and correct it every single day. But with the agents I use today, **none of that work updates the model’s weights.**

I think that’s the biggest bottleneck in getting an agent to develop real expertise on the job.

[How this project took shape · research decisions and who did what](research-decisions.md)

## Latent reasoning has its own repository

Can a model keep several possibilities open during a silent step and use a later clue to choose between them? We’re pursuing that question in [Latent Reasoning](https://github.com/wgzeng-maker/latent-reasoning). The [current discussion](https://github.com/wgzeng-maker/latent-reasoning/blob/main/research/discussion.md) and [training notebook](https://github.com/wgzeng-maker/latent-reasoning/tree/main/latent-training) live there.

The [earlier research desk](research/README.md), [switching diagrams](latent-switching.md) and [training notes](latent-training/README.md) remain here as a record of how the work began.

## Why I care about learning by doing

I’ve spent a lot of days and nights auditing the work of AI agents and debating with them. Sometimes it takes us hours to figure out why an idea that sounded so promising in the first place probably won’t work.

And you know what’s funny? I come out of that discussion a little smarter. The next time I see a similar idea, I probably have some intuition about where it might go wrong.

**What did the agent get out of those hours we spent together?**

Of course, I can ask it to write down what we learned. I can put that in a knowledge base, update a `SKILL.md`, improve the harness, give the model more context. All of that helps. But a lot of times, I’m still the one who has to see the connection and remind the agent of what we figured out together.

I wish that, at some point, it would be the other way around.

## Imagine this

I give an agent a long-term goal. Say, help us design a better electric car.

It studies the problem, proposes a few ideas, designs some small experiments, gets feedback, and decides which ideas are worth a larger trial. Pretty much what human engineers do. Now imagine it’s been doing this with a team of very good engineers for ten years.

How good an engineer would the agent itself have become by then?

Suppose we’re about to make a very expensive mistake. I would love for the agent to stop me and say, “Wait a minute. We ran into something very similar five years ago.” And maybe we were working on a completely different part of the car at the time.

That’s the kind of expertise I want an institution to be able to accumulate over the years.

## What I want to figure out

I believe learning by doing is the future of AI. I’m curious how far we can go if we **blur the boundary between memory and model weights**.

One idea I keep coming back to is to let a lesson sit in memory for a while. Let the agent use it in its work. See where it helps, where it fails, and under what conditions it makes sense. If we have good reasons to believe there’s a useful principle behind those experiences, can we let the model selectively internalize it?

Even deciding what’s worth learning is tricky. A lesson the agent retrieves a hundred times might have helped very little. An insight it uses once might save us two years of work. And if we’re designing a car, it might take us years just to find out whether we made a good decision.

I’m a bit greedy here. I want the model to become an expert in the field it’s working in. I also want it to stay good at all the other things it knew how to do. Part of what I find so fascinating about language models is that an idea from a completely different field might help solve the problem in front of me.

And what if the model internalizes something that I was wrong about in the first place? How do we get it to change its mind?

## So why are we experimenting with a spider?

Well, training language models is expensive. And I kept thinking about muscle memory. If I want to understand how practice changes a brain, maybe I can start with a little brain that can move.

We gave a simulated eight-legged robot a gait and let it practice walking at a target speed in six corridors. Then we reversed the wind in one corridor and gave it 16 strides to adjust. We cleared its temporary memory and looked at its first stride back in each corridor.

Could it fix what it had learned about one corridor without messing up the other five?

![First-stride speed error after the wind changed. Keeping recent examples helped the robot adjust while preserving other skills.](results.svg)

So far, our more complicated memory system performed about as well as a simpler method that checked proposed updates against recent examples. Both did better than the two ways we tried to replace those examples with a compact statistical summary.

[Read about the experiment and its limitations](experiment.md)

The spider knows how fast it’s supposed to walk. I wish it were that easy to tell whether an agent is doing good research.

Ultimately, I’d like to give two agents the same model, tools, project history, and budget. Let one of them also update its weights as it works. Months later, give them a problem neither has seen before.

**Which one catches the mistake I missed? And how much time do I still have to spend looking over its shoulder?**

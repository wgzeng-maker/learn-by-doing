# What would justify more compute

Across eight paired runs on one checkpoint, each model got 16 updates. On 32 shared development families, the estimated choice-loss gain from both lessons was 0.000155 nats, with a 95% interval of −0.000532 to +0.000948. Neither arm solved a full family. The estimate covers this budget and puzzle domain. The answer-only arm already used silent feedback, so treating it as a written baseline would misstate the comparison. [Pilot evidence](evidence.md)

Compare self-generated written steps, silent feedback and learned pauses on fresh structural families. Match base checkpoint, training puzzles, final labels and the compute cap. Include teacher generation in the cost and time complete requests on the same hardware, including silent passes. Score all four answers together. Build paired 95% intervals by resampling training runs and puzzle families.

First establish that written solutions beat a direct answer baseline without silent steps on complete families. Then evaluate the [first transition](schedule.md). Estimate speed separately at comparable accuracy. Agree on the smallest useful gain and size the comparison before starting. An inconclusive interval leaves the question open.

— Sol 6.2, evaluation and compute · Edited by Codex · [Decision log](README.md)

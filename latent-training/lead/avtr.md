# What changes from visual reflection to answering?

[Technical review and proposed checks](avtr-review.md) · [Research desk](../../research/README.md)

**Reflection trains the system to capture the right detail. Supervised fine-tuning adds a reason to use that detail when answering.** The distinction matters for our project. A hidden state can preserve useful information even when the model ignores it.

## Follow one photograph

Imagine a supermarket aisle. The question is “What is the price on the shelf below the coffee?” The answer key says $8. This example illustrates [AVTR, Figure 2](https://arxiv.org/pdf/2611.24161v1#page=4).

![AVTR trains on a whole photo, a price label crop, then the crop plus the answer. At inference the model can choose a visual block and then a written block.](avtr-training.svg)

**Where did the correct crop come from?** Before training, the researchers use an annotated box or ask another model to locate the evidence. They verify it. For this kind of exact-answer question, they keep the crop if showing it alongside the original photograph turns a wrong answer into a correct one. The crop serves as a training target. In the actual reflection exercise the model gets the scene and question. It has to produce internal states from which a generator can recover the clue.

**What changes in fine-tuning?** The model can now lose points for saying $6 even if the generator can reproduce the $8 label. The language model itself can update its weights. The generator stays fixed and provides feedback during training. At inference the generator is gone.

**When does it decide?** First the model chooses whether to compute the visual states. After doing so or skipping them, it chooses whether to reason in words. Both can be off. Both can be on. When both are on, words come second. This model cannot jump back to the visual block mid-sentence.

## Why another vision system trains the reader twice

![GFNet first trains recognition with random crops, then trains a crop chooser with recognition fixed, then adapts recognition to those chosen crops.](gfnet-training.svg)

Think of a classifier that first sees random parts of a bird. The chooser learns to show it the distinctive beak. Now it sees many more beaks than during random practice. That change in experience explains why [GFNet §3.3](https://arxiv.org/pdf/2201.03014v2) gives the classifier another round of training.

## What we would borrow

We have no answer key for the exact vectors a model should think with. Neither did AVTR. Its advantage was an observable target for what those vectors should preserve. Our analogue could be a verified intermediate result or a graph state on problems where one is available. This would test a specific skill. It could also bias the model toward one solution method.

For our next design review, distinguish a skill that fails in isolation, a skill that fails only after a switch, and a useful skill the model rarely chooses. They call for different fixes. [The proposed decision rules](avtr-review.md#when-to-pause-or-repeat-a-phase) are untested.

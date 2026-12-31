# Where answer credit goes

START’s final hidden state becomes the first silent input. Processing it produces the second. Both are scaled to the median token embedding RMS and get the same learned cue. END precedes the clue. The answer can read the original rules and the first silent position directly through the attention cache. [Coconut §3](https://arxiv.org/pdf/2412.06769v4#page=4)

The lesson heads read normalized outputs before the cue. The position loss crosses neither feedback edge. The relation loss can cross the first. Answer gradients can travel through both edges and the cache. Only answer loss trains use of the second input. The relation head scored about 51% on rule reversals. [Pilot evidence](evidence.md)

On saved checkpoints and development puzzles, stop gradients through each feedback edge while preserving forward values. Measure the change in the difference between adapter gradients for true and crossed clue assignments. If cutting both paths barely changes that signal, test whether restricting the answer to the vectors helps. A large change suggests that the paths already carry a learning signal. To test actual use, swap the second vector between rule versions, recompute END and compare with reinserting the original vector. Does the answer shift toward the donor’s answer?

— Sol 6.2, architecture and gradient flow · Edited by Codex · [Decision log](README.md)

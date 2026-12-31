# Did the extra lessons help?

**We saw no clear benefit at 16 updates.** Both main models read rules, processed two silent vectors and then saw a final clue. One learned from the answers alone. The other also practiced identifying possible locations and which items moved together.

| Development result | Answers alone | Answers plus both lessons |
|---|---:|---:|
| Correct individual answers | 288 / 1,024 | 287 / 1,024 |
| Both rule versions correct for the same clue | 6 / 512 | 6 / 512 |
| All four answers correct | 0 / 256 | 0 / 256 |
| Correct direction of the relationship reader’s score on reversed pairs | 51.05% | 50.98% |

The extra lessons changed four predictions. One correct answer became wrong and three errors changed to other errors. The table is descriptive. Eight runs shared 32 development families with four questions each, giving only 128 distinct questions.

**Primary comparison.** The reduction in loss on the correct digit among digits 1–4 averaged 0.000155 nats. The paired 95% bootstrap interval was −0.000532 to +0.000948, resampling runs and families independently. Three of eight runs favored the lessons. The two-sided sign test gave p = 0.727, statistically inconclusive. The interval fell below our 0.02-nat threshold for expanding this pilot. Longer schedules remain untested.

## What we trained

- [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd) on CPU in FP32. The base stayed frozen. We trained rank-eight query and value adapters, two boundary inputs and a shared mode cue. No learned switch or RL.
- One puzzle family per update. Four variants per seed shared starting weights and training examples. The other variants used location lessons alone or learned pauses with both lessons. Eight disjoint training streams used 128 families total. No model evaluation on the final test set.
- Training used full-vocabulary answer loss. Two temporary readers predicted 64 location and 96 relationship labels. Their masked relationship loss excluded ineligible pairs. Both readers always trained with 0.05 times their average binary loss. Only enabled lessons could send gradients back to the model.
- AdamW used betas 0.90 and 0.95, weight decay 0.01 and separate norm caps of 1. The 5% warmup reached full rate on step one. All 512 model gradients exceeded the cap, with a median norm of 4.40. No reader gradient did. Training and scoring totaled 6.36 hours summed across 32 CPU runs.

## Check the evidence

Run `python check.py` here with NumPy installed. [The script](check.py) reproduces the comparison from [scores.csv](scores.csv) and [runs.csv](runs.csv). These are exports from saved logs and checkpoint diagnostics. They support rescoring the table and uncertainty estimates. Reproducing training or the tensor measurements requires the original data and checkpoints.

- Scores list four digits in order A1, A2, B1, B2 for rule versions A/B and clues 1/2. The reader metric averages the direction of score changes over reversed pairs, giving ties half credit.
- Run records report the median count of eligible families across relationship outputs and the number of outputs that saw no label reversal. The last column measures the relative size of the change in the fitted adapter update when restoring its first factor alone, using the Frobenius norm across layers. This is a weight measurement. Predictions under this intervention remain untested.

Puzzles adapted from the [generated subset of Emulated, Inc.’s Logic Grid Puzzles Training Pool](https://huggingface.co/datasets/Emulated-Inc/logic-grid-puzzles-training-pool/tree/3b41c7a71e85cfd2d2e781981bcce11ec426d6a0/sources/generated), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We removed a clue, paired rule edits, added questions and verified the answers. Adapted labels retain that license.

[Return to the decision log](README.md)

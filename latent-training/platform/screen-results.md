# Does the pretrained model solve enough math problems?

**Technical review**  |  [Start with the one-minute learning guide](screen-guide.md)

**Yes. Keep Qwen3-0.6B.** With its ordinary thinking block disabled, the model returned 97 usable answers and got 54 correct. That clears our minimum for trying this checkpoint. Enabling the block raised accuracy under the longer budget, but made it much harder to finish on time.

We tested the **same checkpoint** twice on each of 100 GSM8K training questions set aside for development. Only the chat template changed. The enabled mode can write a thinking block before the final answer. The disabled template supplies an empty block. Both can still generate explanations. Neither mode feeds continuous vectors back into the model.

## How many questions did it answer correctly?

| Maximum generated tokens, including stop | Thinking enabled, correct out of 100 | Thinking disabled, correct out of 100 | Enabled minus disabled, percentage points | Paired 95% interval | Exact two-sided paired p |
|---|---:|---:|---:|---:|---:|
| 2,048 · primary test | 74 | 54 | +20 | +9 to +31 | 0.00119 |
| 512 · shorter-budget check | 6 | 54 | −48 | −58 to −38 | 9.06 × 10⁻¹⁴ |

Both differences are statistically significant on these paired observations. The first comparison was primary. The shorter-budget calculation asks which of the **same responses** had already finished by token 512. It does not tell us whether the model could learn to answer more concisely if warned of the deadline.

At 2,048 tokens, both were correct on 46 questions. Enabling thinking fixed 28 and spoiled 8. Both failed on 18. At 512 tokens there was one gain and 49 losses. Requiring a numerical box without a fallback did not change any score. The interval resamples questions in pairs 20,000 times. Only one sample was drawn per question and mode. A new sample or a different decoding recipe can change these results.

## Why did the result reverse?

| Measurement across 100 questions | Thinking enabled | Thinking disabled |
|---|---:|---:|
| Finished by 512 tokens | 6 | 98 |
| Finished by 2,048 tokens | 84 | 99 |
| Finished with a readable number by 2,048 | 84 | 97 |
| Reached 2,048 without stopping | 16 | 1 |
| Median tokens generated | 1,048.5 | 162.5 |
| Total tokens generated | 118,634 | 20,502 |

All 100 enabled responses began a thinking block. Thirteen ran out of room before closing it and three after closing it. None of the disabled responses generated those markers. Two stopped without a readable number. Truncation and extraction failures always count against the score. Only six enabled responses finished in the short budget. All six were correct.

Enabling the block used **5.79 times as many generated tokens** for the same questions. If every unfinished disabled response became correct while the other scores stayed fixed, the primary advantage would still be 19 points. The opposite extreme is 36 points. These bounds cover only the 17 truncated answers. Results with longer generation are unknown.

## Decision and limits

Our [predeclared rules](https://github.com/wgzeng-maker/learn-by-doing/blob/6fe395e42408c4f925fd09ac968ecd8cac550eff/latent-training/platform/protocol.md) set separate requirements.

- **Can we use this model?** At least one mode had to produce 50 correct and 90 usable answers. The disabled mode passed. No larger checkpoint was needed.
- **Does enabling thinking improve accuracy at 2,048 tokens?** The gain cleared 10 points, the lower interval endpoint was positive and the paired p-value was below 0.05. The enabled mode still missed the 90-answer completion requirement.
- **Does this establish silent reasoning?** No. The next comparison needs actual feedback vectors and matched controls. A good final answer cannot certify a teacher’s intermediate representations either. [See the teacher diagnostic](equation-results.md).

The official test set remains unused. The base model’s prior exposure to these public problems is unknown. Both modes used the same sampling settings, which differ from the model card’s recommendation for the disabled mode. These results characterize this deployment choice on a development sample. They do not establish a general ranking.

## Audit trail

Generation took 4.68 hours across the 14 batches, including time shared with other diagnostics on a four-core CPU quota. Equal caps still allowed the modes to use different amounts of compute. Batch padding and other jobs affect elapsed time.

An initial string comparison treated `4E+1` and `40` as different answers. We detected the issue in the scoring code during generation. We normalized every stored prediction numerically and rebuilt the scores. That repaired **27 enabled and 24 disabled** preliminary flags. No response was regenerated or hand-corrected. Independent code checked every label against the source file and recomputed the counts and paired test. The raw text was not retained, so the extraction itself cannot be audited by rereading these generations.

[Predictions and lengths](answers.csv) · [Batch times](batches.json) · [Primary results](summary.json) · [Sensitivity checks](sensitivity.json) · [Independent check](crosscheck.py) · [Exact bootstrap cross-check](verify_screen_details.py) · [Reproduction guide](reproduce.md)

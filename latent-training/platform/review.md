# Independent methods review · W17

I would keep two projected steps for the next engineering check. The [probe](gradient_probe.py) verifies the answer boundary and gradient flow. The evidence supports neither a choice of training objective nor a claim that a student learns arithmetic.

## Before choosing a recipe

**Check which loss drives the update.** On the three [two-step examples](short.json), student cross-entropy produced gradients 199, 38 and 701 times as large as hidden-state matching at the first projector weight, before weighting. Six of the eight or nine supervised tokens form the fixed answer prefix. Counts alone cannot tell us how much gradient comes from formatting. Separate prefix, number and EOS contributions. If the decoder always supplies the prefix, consider masking its loss. Check weighted norms and directions on fresh rows with the intended teacher text, batch size and precision before fixing weights.

**Keep six steps on hold.** The [largest discrepancy](unscaled.json) was 23.96% on the projector gradient from student cross-entropy on row 1. The reported high cosines describe matching gradients at the slots. The [higher precision check](double.json) covered row 0. Before reconsidering six steps, repeat row 1 and compare both float32 implementations directly with the same higher precision reference. Agreement between implementations alone leaves shared errors undetected.

**Separate the effects of training.** A detached target still moves when shared adapters change. To isolate matching, compare identical projected students with and without that loss, retaining teacher text supervision in both. Keep the two-pause comparison for the separate question of whether feedback helps.

## Optional teacher diagnostic

Preserve the [planned primary comparison](teacher-plan.md). Also report first-answer-token loss and top-choice accuracy for Earlier and None on rows without a [detected numeric match](exposure.json). The matched state predicts that first token. Later predictions already see part of the correct answer. A gain confined to later digits would weaken the case for matching this state. Full contains the gold number on nearly every row in the training pool. Removing the last line changes both answer exposure and useful computation, so the gap cannot measure copying.

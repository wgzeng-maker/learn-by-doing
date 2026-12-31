# Where would a mode cue go?

Weiguo wants the model to know when it should work silently. There are two distinct moments we can tell it.

| Cue | Where the program adds it | Earliest thing it can change |
|---|---|---|
| Opening | On top of the existing `<think>` embedding, only when the program has selected silent work | How the model constructs its first silent vector |
| Shared | On top of each of the two silent input vectors, using the same learned offset twice | How the model processes the first silent vector after it has been constructed |

To give advance notice, the program has to choose the mode first. If a classifier is still deciding whether to enter silent mode, it cannot use that future decision as an input. It could first choose the mode, then apply the appropriate cue.

## An initialization check

We inserted both offsets at zero in a frozen Qwen3-0.6B model, leaving its predictions unchanged. On the [five development examples](first-step.md), we measured how the error on the first missing digit would change under a very small perturbation of each offset. We supplied no reference tokens as inputs. Both locations received a nonzero signal. All first-digit scores matched those from the original implementation exactly.

The first calculation looked compelling. The median ratio of the opening gradient norm to the shared gradient norm was **274**. But an ordinary token embedding and a vector from the last transformer layer have very different sizes. Adding 0.01 everywhere would nearly match the typical size of the opening embedding and barely change a silent vector.

| Measurement | Minimum | Median | Maximum |
|---|---:|---:|---:|
| Size of an opening embedding component, RMS | 0.01197 | 0.01197 | 0.01197 |
| Size of a silent input component, RMS across each vector | 4.08 | 4.15 | 4.36 |
| Opening / shared sensitivity, equal absolute scale | 210 | 274 | 415 |
| Opening / shared sensitivity, equal relative scale | 0.60 | 0.79 | 1.20 |

The size adjustment is an exploratory calculation after seeing the raw gradients. For a proposed input `x + rms(x) × cue`, hold the scale constant when differentiating. The opening gradient is multiplied by the opening embedding RMS. For the shared offset, scale the two input gradients by their respective RMS values and then add the vectors before taking their norm. The ratio is computed separately for each problem. The scale-adjusted result uses the original derivatives. No second model was fitted.

**Decision.** Keep boundaries alone for the first comparison. If we try a mode cue, compare each location against no cue and a matched pause control. Use the same parameter count, initialization and relative input scale. Track the size of the actual changes after the optimizer step. Initial sensitivity does not establish learning speed, understanding of a mode or task performance. These are five software checks. There is no statistical significance claim.

[Measurements](signature_check.json) · [Probe](signature_probe.py) · [Independent scalar recomputation](verify_signature.py) · [Training recipe](../recipe.md)

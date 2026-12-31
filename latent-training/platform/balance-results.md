# What would the model learn to predict first?

**Supplying a fixed phrase and scoring it as if the model had to invent it puts most of the initial gradient on formatting.** I would supply the answer prefix at both training and evaluation, mask those positions from the loss, and measure the answer and the stopping signal separately.

The [reviewer](review.md) noticed that the student had six fixed answer-prefix tokens and only one or two numeric tokens in the first diagnostic. Counting targets alone cannot tell us which ones matter. So we divided the actual gradient into three contributions before any weight update. We used eight new examples, a second random initialization, a teacher with the last line withheld, and two projected inputs.

## Which gradient was larger?

Each entry is a median of eight within-example norm ratios. The adapters are the small trainable matrices attached to the base model. The projector converts the previous hidden state into the next silent input.

| Comparison at initialization | Adapters | Projector |
|---|---:|---:|
| Fixed phrase divided by number and stop together | 4.98× | 6.33× |
| Stop alone divided by number alone | 6.89× | 8.21× |
| Matching loss divided by the answer and stop loss, after masking the phrase | 0.0083× | 0.0077× |
| Same comparison after multiplying matching by 20 | 0.167× | 0.153× |

The phrase outweighed the number and stop together on all eight examples for each parameter group. The stop token alone outweighed the number on all eight too. When we averaged the four question gradients in each of two groups, the phrase still dominated. For the projector, the gradient before and after masking the phrase had cosines of −0.04 and 0.46 in the two groups. Removing it can change direction as well as magnitude.

The matching gradient was small at unit weight. Applying the published Llama multiplier of 20 for illustration gave ratios of 0.46 and 0.09 for the projector in the two groups. Its cosine with the masked answer gradient was −0.41 and −0.15. We cannot infer a useful Qwen multiplier from two groups. These are gradients before clipping, averaging over more data or an optimizer update. A large formatting gradient could fade quickly. We made no significance test or training gain claim from this probe.

## Could it be a cache artifact?

We checked gradients on all 1,146,880 adapter parameters and 2,101,248 projector parameters. The cached and recomputed values agreed within 0.016% relative L2 error for both masked and matching losses on all eight examples and their two group means. The three contributions summed to the full gradient within 0.001%. This check applies at two steps in float32. [Six steps remain unresolved](mechanics.md).

## Consequence for the next comparison

Feed identical answer markers to all arms, supervise the digits and report digit loss separately. Teach a clear number boundary when the answer length is unknown. Evaluate decoded answers too. Omitting all end supervision could leave the model unable to stop. Keep teacher text supervision the same in both arms when testing the extra effect of matching.

[Plan](balance-plan.md) · [Code](balance.py) · [All measurements](balance.json) · [Reproduce](reproduce.md)

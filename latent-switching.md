# When the model switches back to words, what happens to its last thought?

**Engineering decision · proposed, untested.** We want to try B and keep A as the simpler baseline. Both use the same transformer and the same two-way classifier. The difference is one input position when the model returns to words.

## Leaving latent mode

The transformer has just produced a vector called **h**. The classifier reads **h** and chooses verbal mode. Follow one column downward. Each box after the decision represents one new position in the sequence.

```mermaid
flowchart TD
    D{"Classifier reads h<br/>Switch to words"}
    D -->|A · Symmetric| A1["Process END_LATENT"]
    D -->|B · Asymmetric| B1["Feed h back once<br/>as a latent input"]
    B1 --> B2["Process END_LATENT"]
    A1 --> A2["Process first verbal token"]
    B2 --> B3["Process first verbal token"]
    classDef extra fill:#fff0bf,stroke:#986009,color:#482900,stroke-width:2px
    classDef marker fill:#e0edff,stroke:#416797,color:#14365e
    class B1 extra
    class A1,B2 marker
```

In both versions, the **output from processing the end marker** predicts the first verbal token. The model can then read that token as its next input.

**Weiguo’s proposal in B** gives the exit-triggering vector its own input position. The end marker goes in the following position. We never add the marker embedding to **h** or replace **h** with the marker in that extra position.

## Entering latent mode

```mermaid
flowchart TD
    D{"Classifier reads h<br/>Switch to latent"}
    D -->|A · Symmetric| A["Process START_LATENT"]
    D -->|B · Asymmetric| B["Process START_LATENT"]
    A --> C["Feed back the marker output<br/>as the first latent input"]
    B --> E["Feed back the marker output<br/>as the first latent input"]
    classDef marker fill:#e0edff,stroke:#416797,color:#14365e
    class A,B marker
```

Both versions enter immediately. We avoid forcing one more word after the model decides to think silently. Another symmetric option we discussed would finish one more step in **both** directions, including sampling an extra word on entry. We are keeping that option separate from A so the first comparison changes only the exit.

## What the software does

- **Choose the next mode.** At each ordinary step, a small classifier reads the final hidden state before the vocabulary projection. Staying verbal means sampling a token and embedding it. Staying latent means feeding back a continuous vector and skipping the vocabulary projection.
- **Identify the current mode.** Start with ordinary token embeddings for text. For each latent input, use the previous hidden state plus a learned latent signature. Start the signature at zero. Test whether it helps separately.
- **Finish a switch once.** The program inserts the boundary marker. It suspends the classifier until the transition completes, including B’s extra input. It then follows the destination mode for the first step. Keep the attention cache throughout.
- **Bound the loop.** Set minimum and maximum latent lengths and a total position budget. Count markers and B’s extra position against the total. Reserve space for the exit. The exact limits and how to train the classifier remain open.

## Why spend an extra position?

Both versions retain the attention cache. That cache stores layer-specific keys and values. Feeding the final output **h** back through the bottom of the transformer gives the next position a different way to use it. We don't know whether that helps.

The [SWITCH implementation](https://github.com/LARK-AI-Lab/SWITCH/blob/main/src/model/coconut_swi_model.py#L432-L509) resembles A in how it places the markers. It uses vocabulary predictions to trigger them, with a forced exit at the limit. Our proposed classifier makes that decision separately.

**First test.** Train A and B under the same prescribed switch schedule. Give a third version a fixed pause embedding in B’s extra position. If B beats A but ties the pause version, the extra computation could explain the result. Compare held-out accuracy, uncertainty across runs, positions and elapsed time. Repeat under a fixed total budget before adopting B. Test learned timing separately.

[Back to the project](README.md) · [Research decisions and contributions](research-decisions.md)

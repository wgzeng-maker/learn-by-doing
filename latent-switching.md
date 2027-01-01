# Switching between words and latent reasoning

[When to train the switch](latent-training/lead/switching.md) · [Compare prior training recipes](latent-training/lead/switching-review.md)

**Open design decision.** Weiguo leans toward D, finishing the current mode in both directions. No variant has been selected or validated.

## Four ways to handle the same switch request

The classifier has just read the transformer’s latest output vector **h** and requested a change. Do we put the boundary marker next, or let the old mode produce one more input first? We can decide independently in each direction.

| Variant | Verbal → latent, before `<START_LATENT>` | Latent → verbal, before `<END_LATENT>` | Extra positions per round trip¹ |
|---|---|---|---:|
| **A · Neither** | Go straight to the marker | Go straight to the marker | 0 |
| **B · Vector only** | Go straight to the marker | Feed back **h** once | 1 |
| **C · Token only** | Sample and process one last text token | Go straight to the marker | 1 |
| **D · Both** | Sample and process one last text token | Feed back **h** once | 2 |

¹ Relative to A when the classifier requests switches at the same points. All four also process two markers. With learned timing, the classifier could request a switch earlier.

**A and D are both symmetric.** A always switches immediately. D always finishes one more step. B and C are asymmetric in opposite directions. Use the letter and description together.

## Entering latent mode

```mermaid
flowchart TD
    D{"Classifier reads h<br/>Switch to latent"}
    D -->|A and B| S["Process START_LATENT"]
    D -->|C and D| V["Sample one text token from h<br/>Emit it and process its embedding"]
    V --> S
    S --> L["Feed back the marker output<br/>as the first latent input"]
    classDef extra fill:#fff0bf,stroke:#986009,color:#482900,stroke-width:2px
    classDef marker fill:#e0edff,stroke:#416797,color:#14365e
    class V extra
    class S marker
```

## Returning to words

```mermaid
flowchart TD
    D{"Classifier reads h<br/>Switch to words"}
    D -->|A and C| E["Process END_LATENT"]
    D -->|B and D| V["Feed h back once<br/>as a latent input"]
    V --> E
    E --> W["Sample the first text token<br/>from the marker output"]
    classDef extra fill:#fff0bf,stroke:#986009,color:#482900,stroke-width:2px
    classDef marker fill:#e0edff,stroke:#416797,color:#14365e
    class V extra
    class E marker
```

In B and D, Weiguo’s final latent vector and the end marker occupy **separate positions**. The classifier makes one decision. The program finishes the selected sequence without asking again.

## What the software does

- **Choose the next mode.** At each ordinary step, a small classifier reads the final hidden state before the vocabulary projection. Staying verbal means sampling a token and embedding it. Staying latent means feeding back a continuous vector and skipping the vocabulary projection.
- **Identify the current mode.** Start with ordinary token embeddings for text. For each latent input, use the previous hidden state plus a learned latent signature. Start the signature at zero. Test whether it helps separately.
- **Finish a switch once.** The program inserts the boundary marker. It suspends the classifier until the transition completes, including any extra input. It then follows the destination mode for the first step. Keep the attention cache throughout.
- **Bound the loop.** Set minimum and maximum latent lengths and a total position budget. Count markers and any extra positions against the total. Reserve space for the exit. The exact limits and how to train the classifier remain open.

## Which would we try first?

**Start with A, then compare B and D.** A is the simplest reference. B tests the final latent vector. D adds the last text token to B. C completes the comparison and tells us whether that token helps when we skip the final vector.

D has a clean interpretation if the classifier learns to say “this is my last step.” If its training label means “I need to think before I say another word,” D forces a potentially premature token. Imagine the text ends with “The answer is” and the model needs to calculate. B lets it pause here. D works if it learns to signal the switch before emitting “is.”

**A timing trap.** If we move D’s decision one token earlier and it produces exactly the same sequence as B, the transformer sees the same inputs. The difference is what the classifier had to anticipate. Under a forced schedule, an extra latent feedback step can likewise amount to a longer latent block.

## How to test the trade-off

All four retain the attention cache. B and D also pass **h** through the bottom of the transformer. Compare that step with a fixed pause at equal cost. Compare learned timing separately, using the same task set and total position budget. Report accuracy with uncertainty across runs, elapsed time and how often an extra text token commits to a wrong answer.

The [SWITCH implementation](https://github.com/LARK-AI-Lab/SWITCH/blob/main/src/model/coconut_swi_model.py#L432-L509) resembles A in marker placement. It uses vocabulary predictions to trigger the markers, with a forced exit at the limit. Our proposed classifier makes that decision separately.

[Back to the project](README.md) · [Research decisions and contributions](research-decisions.md)

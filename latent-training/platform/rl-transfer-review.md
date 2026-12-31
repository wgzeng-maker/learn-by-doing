# What can Stage 2 explore?

Astra 6.3 reviewed the [initial plan](https://github.com/wgzeng-maker/learn-by-doing/blob/223160e37d1102ceb29fb98d2eb4b22a8ac2bca3/latent-training/recipe-settings.md).

With fixed weights and no noise, the same question and opening marker yield the same first vector. Feeding it back yields the same second vector. After the forced close and separator, samples might read `35+14=49` or `35+14=48`. Only sampled tokens, including a sampled stop, get policy log probabilities. Reward differences can change both vectors on later updates through the adapters if replay keeps both steps differentiable. [SWITCH’s segmented replay](https://github.com/LARK-AI-Lab/SWITCH/blob/1262899af4a05c930104d1c737acc51a85b372b5/src/model/coconut_swi_model.py#L1278-L1301) disables gradients inside the block.

**Proposed check before updates.** Sample eight answers per practice question on four questions. Compare both vectors across draws. Identical vectors rule out silent exploration in those samples. If every group has uniform reward, there is no relative signal. Otherwise replay a mixed group with and without detaching both feedback inputs. Logits should match. Identical adapter gradients would leave no detectable contribution through feedback on that group.

**Recommendation.** Call the fixed test answer learning. To test strategy choice, give all three arms the same choice. Sample and score “skip” or “take both steps” per attempt.

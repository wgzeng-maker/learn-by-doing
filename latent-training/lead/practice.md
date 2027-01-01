# Five decisions for a latent reasoning lead

[First lesson](README.md) · [Technical review](review.md) · [Project decisions](../../research/README.md)

Use one case per discussion. Make a call before opening the review. A different choice is defensible if you can explain what you are optimizing for and which observation would change your mind.

## 1 · What crosses a step?

**The question.** An engineer says a continuous vector can carry several possibilities forward, whereas choosing one word destroys all the others. Should we replace every word with a vector?

**Trace it.** A model is considering “red” and “blue” after reading about two switches on a control panel. A later clue tells it which switch matters. Imagine one intermediate position before the clue arrives.

| What the program supplies at that position | What depends on this problem? |
|---|---|
| A text token, say “red” | Which token was chosen. Earlier context also remains available. |
| A fixed pause token | The input token is constant. The activations the model computes from it can change with the problem. |
| A weighted blend of “red” and “blue” | The weights of those two embeddings can vary. |
| The previous hidden state | A full vector goes directly back as input. It could be difficult for the receiving layers to interpret. |

**Make the call.** A trained continuous model beats a separately trained direct-answer model. What is the cheapest rival you would insist on before crediting the vector?

<details>
<summary>Review the argument</summary>

Train a pause version with the same number of positions and a matched schedule. Pauses also buy computation. A direct-answer model has fewer chances to process the problem. The new comparison helps separate the value of feeding back a particular vector from the value of another step.

Even when a model chooses “red”, the next position can attend to earlier information about both switches. A richer feedback path has to add something useful beyond that existing access. [Coconut's two different pause conditions](review.md#the-pause-control)

</details>

## 2 · Did the model learn a better operation?

**The question.** The [first lesson](README.md#bring-that-skill-to-a-paper) showed a silent model scoring higher after reinforcement learning while using more steps on AIME 2024. One team member says the model learned to make better use of each step. Another says it learned when to continue working.

**Your constraint.** You have the saved versions from before and after reinforcement learning. You can test both without new training.

**Make the call.** Which two comparisons would help you tell those explanations apart? Which would matter more if the customer paid for every second?

<details>
<summary>Review the argument</summary>

First, let each version decide when to stop under the same cap. Measure accuracy, completion, latency and cost per request. That compares the systems a customer could use.

Second, give both versions the same number of silent steps before the answer. Repeat at several lengths chosen in advance. If the later model wins even at a common length, the difference in how long it runs cannot fully explain the gain. If it wins only when choosing its own length, investigate stopping and which problems receive extra effort.

Forced stopping can itself disrupt a calculation. Check that each model can finish normally near the tested lengths. The two tests together narrow the explanation. They cannot establish the discovery of a new reasoning algorithm.

</details>

## 3 · What can we teach without an ideal vector?

**The question.** A student must solve “seven packs of five pencils plus seven loose pencils.” We know the answer is 42. A teacher can write “35 + 7 = 42.” There is no label telling us what every number inside the student's first silent vector should be.

**Two ways to use the written solution.** In a Coconut-style curriculum the student first learns the written work. We gradually remove early written steps, let the student generate its own vectors and grade the remaining text and answer. In CODI the model also runs a teacher task with the written solution. A student that has reasoned silently learns to match selected teacher activations near the answer, alongside learning the answer itself.

**Make the call.** An engineer proposes choosing the method with the lowest total training loss. Would that tell us which model is ready for reinforcement learning?

<details>
<summary>Review the argument</summary>

Those objectives grade different things. Their raw totals have different scales. Even a good match to the teacher may be useless for getting the answer right.

Compare answer quality with the teacher removed. Then give both students the same opportunity to improve through reinforcement learning. Report where they started, where they finished and what each stage cost. A student starting far behind can improve the most and still finish behind. [See a published example](review.md#the-start-and-the-finish).

</details>

## 4 · What actually explored?

**The question.** A model takes six deterministic silent steps before it writes an answer. We run it eight times on the same question and get three different answers. The team says reinforcement learning now has three different silent strategies to compare.

**Make the call.** What would you log before launching a long run?

<details>
<summary>Review the argument</summary>

Log the input to each silent step and the first point where the runs diverge. If all six vectors are identical and only the written answer varies, the eight attempts explored written continuations from a shared state. A reward can still change the model that produced that state. These attempts cannot tell us which of several silent paths worked best because only one occurred.

If the training goal is to compare silent strategies, vary something before the answer, such as a decision to take an extra step. Record the probability of the action the program actually sampled and its consequence. If every attempt receives the same reward, the usual within-question GRPO comparison supplies no preference. [How one team introduced variation](../review/audit-guide.md#4-how-can-rl-learn-if-every-attempt-is-identical)

</details>

## 5 · Does a successful pilot serve the mission?

**The question.** Imagine that on unseen arithmetic questions, a small predictor improves a frozen language model's first silent step. It makes reliable choices with no answer key. The engineering team wants to claim that the agent is learning through experience.

**Make the call.** Where does the acquired skill live? What would you need to see before claiming that the language model itself acquired durable expertise?

<details>
<summary>Review the argument</summary>

The fitted predictor can carry a lesson from previous questions. The base language model's weights were frozen. We have learned a better way to use the model. That distinction matters because the goal concerns what persists after we remove the support.

For a stricter test, take two copies of the same model. Give one experience that teaches a rule and the other equally costly unrelated practice. Clear the history, tools and predictor. Give both novel problems requiring the rule, lookalike problems where it fails, and unrelated tasks. Repeat after further work. Restore the original weights to test where the difference lives. Then supply evidence that overturns the rule and see whether behavior changes appropriately. This is a future design, separate from the current pilot.

</details>

## Final exercise · Lead a review in four sentences

Your team asks for a week of GPU time to train a new silent model. It might be the right idea. Write a short decision.

1. Name the ability we want and how a user would notice it.
2. Name the strongest cheaper explanation for the current evidence.
3. Specify a comparison that gives the cheaper explanation a fair chance.
4. Say which result would make you fund, redirect or stop the work.

[Try it on our current proposal](../review/README.md) · [See the evaluation criteria](review.md#reviewing-a-recommendation)

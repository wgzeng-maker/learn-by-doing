# Is latent RL already working?

[Technical evidence and released code](audit.md) · [What we should test](README.md)

**There is evidence of better answers after reinforcement learning (RL). The open question is what caused the change.** Three examples show why that matters.

1. **Shorter than text can still mean longer than yesterday.** On AIME 2024, the model in [Latent-GRPO](https://arxiv.org/html/2604.27998v1#S4.T2) went from 6.67% to 26.56% correct after RL. Its mean output grew from 1,651 to 2,548 positions. The text model used 7,500. The latent model could have learned when to spend more effort. These averages cannot tell us whether it learned a new way to solve the problem.
2. **Many tries and one answer are different products.** On MATH500, [RDD](https://arxiv.org/html/2610.19871v1#S4.T1) found at least one correct answer on 43.4% of questions with **512** tries. One try scored 1.5%. A user needs a way to pick the good answer.
3. **Changing an answer can help or hurt.** In [SWITCH, Table 6](https://arxiv.org/html/2606.13106v2#S5.T6), skipping the silent computation changed 26% of answers. Total accuracy stayed at 70%. Ask how many problems were fixed and how many were broken.

None of those comparisons establishes a statistically significant advantage for continuous feedback itself. The [audit](audit.md) checks a fourth paper, the evaluation budgets, public code, and four question matches in the released Math500 files.

**Our recommendation** is to test whether the model can pick a better internal step **before** seeing the answer. Count one answer per question and keep the number of silent steps fixed. No model run or spending decision is required for this review.

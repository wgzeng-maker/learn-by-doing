# What can we teach from the written solution?

**I would hold off on using the teacher’s pre-answer state as a target.** The code can pass a gradient through it. The more basic question is whether that state already predicts the right number when we withhold the last part of the solution.

Take a made-up question. A shop has 3 boxes of 4 pens and sells 5 pens. We can supply “3 × 4 = 12” and ask for the answer. The teacher needs to finish the subtraction. If we supply “12 − 5 = 7” as well, a good prediction of 7 tells us much less about that ability.

## The data issue

Among 7,370 eligible training questions, 7,354 written solutions contain the final number somewhere. Withhold the last line and that falls to 862. Counting the question too leaves 903. These are numerical matches, and some are coincidences. They do not establish copying. The [CODI paper and release](distillation.md) already address this risk by removing a final step. [Our count](exposure.json) explains why we should take the precaution seriously.

## What happened with the last line withheld?

We ran three versions of the same 100 questions through a frozen Qwen3-0.6B. These are separate from the 100 questions in the free-generation screen. We supplied the answer prefix “The answer is: ” in every case. We then measured how much probability the model put on the correct number. Neither the teacher nor a student was updated.

| Written solution supplied | Questions containing the answer number in the question or supplied lines | First answer token ranked first | Average loss per answer token, lower is better | Exact digits and immediate end of message |
|---|---:|---:|---:|---:|
| None | 5/100 | 17/100 | 2.079 | 0/100 |
| All except the last line | 10/100 | 22/100 | 2.671 | 0/100 |
| Full solution | 99/100 | 99/100 | 0.053 | 7/100 |

**The primary result was a statistically significant increase in loss of 0.592 nats per answer token** when earlier lines were supplied, compared with no lines. The paired 95% bootstrap interval for the increase was 0.292 to 0.892. The two-sided paired sign-flip test gave p = 0.00023. Loss worsened on 65 of 100 questions. This result applies to the frozen model, supplied text and specific template. Each question counts once, regardless of answer length.

The first-token count moved the other way. Sixteen questions became correct and 11 became incorrect, a statistically inconclusive difference (exploratory two-sided exact paired p = 0.442). The model can place the correct token first a little more often and still be much more confident when wrong. Among the 90 questions with no detected answer number in the question or earlier lines, first-token hits were 16 and 18. Average answer-token loss was 2.083 and 2.760 respectively.

**The last column demands an immediate stop.** For each token we supplied the preceding correct tokens, so matching all top choices including the end token is equivalent to greedy decoding the exact expected sequence. A unit, punctuation or extra sentence fails this check. It is stricter than numeric accuracy. [See how the answer format changed the result](format-results.md).

## What this changes

The teacher is the same model reading a reference solution, with no gradient through the target. Its internal states can contain useful information that its answer head fails to use. A jointly trained teacher could also improve. This diagnostic gives us a reason to verify the teacher before relying on it. It cannot rule out distillation.

[Plan frozen before teacher evaluation](https://github.com/wgzeng-maker/learn-by-doing/blob/f36af7a8fa74f3dec76b8a263b5c683d480a764f/latent-training/platform/teacher-plan.md) · [Independent review](review.md) · [All measurements](teacher.json) · [Scoring code](teacher_check.py) · [Reproduce](reproduce.md)

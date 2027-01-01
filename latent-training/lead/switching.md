# Should the model practice both modes before it learns when to switch?

[Technical review and source sections](switching-review.md) · [Research desk](../../research/README.md)

**Yes, other teams have tried this idea.** We can borrow their recipes. I would drop the novelty claim and keep one question open. Does practicing one switch before two help more than mixing the same examples from day one?

## What counts as practice?

Imagine asking a model, “Four boxes hold six pens each. Five pens are missing. How many remain?” The answer key says 19.

In one practice exercise the trainer supplies “There were 24 pens,” makes the model work silently for a few steps, then asks it to finish in words. The model loses points if it assigns low probability to the correct continuation. Nobody hands it a correct vector for each silent step. In another exercise it starts silently and has to write the intermediate result itself. The trainer chooses the order in both exercises.

Later we let the model choose. If the first few attempts at silent reasoning are poor, choosing words every time might earn more correct answers immediately. That leaves little opportunity to improve at silent reasoning. Forced practice buys that opportunity. It also has a loophole. The model could ignore its silent work and solve the problem from the question alone.

## Who tried what?

[SWITCH](https://arxiv.org/html/2606.13106v2#S3.SS2) first teaches the model to mark **where** a silent passage should go while the solution is still written out. It then gradually replaces the marked words with silent steps. [TARPO](https://arxiv.org/html/2606.05859v1#S3.SS2) lets the model practice and choose together during reinforcement learning.

[ALAR](https://arxiv.org/html/2606.02871v1#S4.SS1) comes closest to our sequence. It trains silent reasoning first, randomly assigns either mode for practice, then lets the agent learn which mode earns a better outcome. The agent might think silently before searching, read the search result, then reason in words before its next action. The choice happens once per turn. Our pens example has no tool result between switches.

[LiteReason](https://arxiv.org/html/2512.02240v2#S3.SS1) comes closer inside one response. The authors temporarily replace sentences with silent work and train a small module to help the model resume writing. Later the model learns when to request silent work.

## What would change our plan?

Give two copies of the same model identical practice problems. One practices single switches before double switches. The other gets the same exercises shuffled. Then give both the same training to choose for themselves. Compare correct answers at the same cost on new questions. If the simpler schedule performs just as well within a useful margin, skip the extra stages.

This is a proposed comparison. The papers establish precedent. They leave the value of that particular ordering uncertain.

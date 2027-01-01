# Can we teach the model to do the first calculation silently?

**Learning guide · 2 minutes**  |  [Technical review and full schedule](recipe-settings.md#schedule-at-a-glance)

> **Status · Deferred.** This Qwen plan tests how to teach a silent calculation. The [current guide](review/README.md) and [technical review](review/technical.md) consider what an already trained silent model could learn next.

**Where we are.** We checked that a small model can tackle the math and receive a learning signal. Training hasn’t started.

## Stage 1 · Teach by example

Seven boxes hold five apples each. There are fourteen loose apples. How many apples are there?

| Example | First calculation | What the model must write next |
|---|---|---|
| Written | Write `7 × 5 = 35` | `35 + 14 = 49` |
| Silent | Take two silent steps | `35 + 14 = 49` |

A **silent step** feeds the model’s internal numbers back in so it can keep calculating without writing a word. The program marks the boundaries. We’ll test a separate signal that says “this step is silent” later.

**How can we teach something we can’t see?** The next line must start with **3**. If the model favors **4**, that error can travel back through both silent steps and adjust a small set of weights. We never need an example of what “35” looks like inside the model.

## When do we make it harder?

One **pass** means practicing on all 128 problems once. The program checks a separate set of 32 problems to decide when to advance.

1. **Write both calculations.** Require two checks in a row with at least 16 correct and 28 in the right format. Stop after three passes if we miss that goal.
2. **Hide the first calculation on half the problems.** Allow one repeat.
3. **Hide it on every problem** for one pass. Test on 128 fresh problems.

**What to watch as a supervisor.** At halfway, 30 answers look like equations but only four are correct. Training error has fallen. Advance?

**Repeat.** Removing a difficult line can lower training error by itself. We require 12 correct equations and 24 in the right format at halfway. [See all stopping rules](recipe-settings.md#what-controls-the-pace).

## How will we know if it works?

Compare four copies after shared written practice. One uses silent steps, one gets two fixed pauses, one skips the first line, and one keeps writing. If pauses work just as well, extra time to compute could explain the gain. A small difference with large uncertainty leaves the question open.

**Stage 2 is the bigger test.** The model chooses whether to use silent steps and earns a reward for correct answers. After equal attempts at this reinforcement learning, which starting point works best — silent practice, written practice or no extra practice?

[What we learned so far](platform/screen-guide.md) · [What Stage 1 could cost](platform/cost-guide.md) · [Review the full plan](recipe-settings.md)

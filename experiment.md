# Can a robot fix one skill without damaging five others?

[← Back to the project vision](README.md)

Imagine a robot walking the same six routes every day. One morning the wind reverses on route A. The correction that worked yesterday now makes the robot walk at the wrong speed. It gets a short practice session on A before returning to the other five routes.

We chose this problem because we can observe what changed, measure the cost of a mistake, and clear the robot’s working memory before testing it.

## What the robot learned

We gave an eight-legged robot in [MuJoCo](https://mujoco.org/) a walking gait and a target speed. It could adjust how far its legs swung. It saw a marker on entering a corridor, sensed its body, and measured the speed it achieved. The simulator kept the wind hidden.

The robot practiced for 120 strides across six corridors. Each time it moved, the difference between its actual and desired speed supplied an approximate correction. A small neural network converted its observations into 32 numbers. The robot could change 32 weights that turned those numbers into a movement adjustment.

We reversed the wind in corridor A and allowed 16 more practice strides there. We then tested each corridor with a fresh robot body and only the learned weights plus the fixed network. No controller received feedback during testing.

## What we compared

- **Full system.** The robot could retrieve similar recent experiences while walking. When recall had helped, it could propose a weight change and check whether that change would have hurt performance on other recent examples.
- **Recent examples.** A simpler controller proposed a change after every observation. It checked the proposal against up to 96 past examples, without the full system’s retrieval and selection process.
- **Bounded summary.** The controller kept a running summary of which sensor features tended to occur together. It used that summary to limit how much an update could disturb familiar situations. It kept no individual examples or past targets.
- **Original summary.** An earlier version gave older observations less influence. Its initial performance looked promising, but it struggled after the wind reversed. We designed the bounded version after seeing that failure and tested all four methods on fresh courses.

## What happened

Each number below is a mean over 12 simulated courses. The same courses, goals, and noise schedules were used for each method. All errors are in millimetres per second. Lower is better.

| Method | Error on A after practice in the new wind | Error on B–F before | Error on B–F after | Increase on B–F |
| --- | ---: | ---: | ---: | ---: |
| Full system | 8.33 | 3.66 | 4.52 | 0.86 |
| Recent examples | 9.01 | 4.25 | 5.34 | 1.08 |
| Bounded summary | 12.32 | 3.93 | 6.32 | 2.39 |
| Original summary | 38.68 | 3.80 | 14.82 | 11.02 |

We calculated the increases before rounding. They measure how much worse the other five skills became while the robot practiced on A.

The full system had the lowest average errors. The difference from the simpler recent-example method was small enough that we could not confidently rank them. Resampling whole courses gave paired 95% intervals of −2.09 to +0.72 mm/s for the difference on A and −1.06 to +0.60 mm/s for the difference in damage elsewhere. Both intervals include zero.

## What this leaves open

Keeping examples helped in this simulation. The summary methods also used different update rules, so this experiment cannot isolate the value of storing examples alone. A better summary might do just as well.

The larger challenge is still ahead. We gave the robot a goal, a useful error signal, and a way to turn that signal into a correction. We have yet to show that an agent can discover an important lesson in open-ended work, decide when to trust it, and apply it independently months later.

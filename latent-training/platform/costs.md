# Stage 1 time and cost estimates

**Technical review**  |  [Start with the one-minute learning guide](cost-guide.md)

**Estimate for one seed on this CPU.** A successful four-way comparison would spend about 1.69–2.33 hours in the measured parts of training and evaluation. These estimates vary the number of passes. They are neither a statistical interval nor an upper bound on runtime. No optimizer updates, GPU rental or Stage 2 training took place.

## How the schedule determines the bill

The [curriculum controller](pace.py) starts with one shared written model. Four branches then each see 128 examples per pass. During mixed practice, the three abbreviated branches still write out half the solutions. We charge for the shared start only once.

| Successful path | Shared written passes | Mixed passes per branch | Final passes per branch | Practice examples processed | Proposed updates | Answers checked | Practice hours | Checking hours | Total hours |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Earliest advance | 2 | 1 | 1 | 1,280 | 320 | 704 | 0.94 | 0.75 | 1.69 |
| All repeats | 3 | 2 | 1 | 1,920 | 480 | 864 | 1.40 | 0.93 | 2.33 |

For the first row we count 704 written training examples and 192 each for feedback, pause and omission. For checking, count 224 written and 160 each for the others. In the second row the counts are 1,152 and 256 for training, 288 and 192 for checking. We include the final 128 questions for each version. Stopped runs skip the final comparison. The cost of a stopped run depends on when it stops. [Full schedule and stopping rules](../recipe-settings.md#what-controls-the-pace)

## Measured cost of compact equations

We measured the four formats on five reserved examples. The first warmed up the process. The four timed examples had 62–136 input tokens, 7–11 first-equation positions and 8–11 final positions, including the respective stop markers. Each format was first in the timing order once. The full probe took 125.79 seconds after setup. Peak process memory was 4.64 GiB.

| Format | Practice seconds per example, mean | Practice median | Checking seconds per answer, mean | Checking median |
|---|---:|---:|---:|---:|
| Written | 2.50 | 2.47 | 5.00 | 5.04 |
| Two feedback vectors | 3.71 | 3.69 | 3.21 | 3.27 |
| Two fixed pauses | 2.43 | 2.32 | 3.03 | 3.16 |
| Omit first calculation | 2.28 | 2.15 | 3.67 | 3.54 |

For each format we multiply its mean seconds by the number of calls of that kind. We sum all eight products and divide by 3,600. As a sensitivity check, using one timed example at a time gives 1.38–1.88 hours for the earliest advance and 1.89–2.57 for all repeats. These ranges describe four examples on one host. We cannot infer a reliable ranking of the methods by speed.

**Practice** includes forward computation, the supervised loss, a backward pass and adapter gradient checks. We reset gradients for timing each example. We exclude the actual optimizer step, gradient accumulation across examples, checkpoint I/O, setup, recovery and logging. **Checking** follows reference tokens one at a time, computing and discarding the highest-scoring choice. That gives us a known length. Real outputs could be shorter or longer and might reach the 32-token limit on either equation. This timing procedure measures no accuracy.

## When to consider a GPU

The estimates below assume a **hypothetical fivefold speedup of both practice and checking**. They cover active compute only. Adding provisioning, downloads, system checks, persistent storage and idle time would change the bill. No GPU was benchmarked or rented.

| Example hourly price | Earliest advance, 20.3 minutes | All repeats, 27.9 minutes |
|---|---:|---:|
| RTX 4090 at $0.89 per hour | $0.30 | $0.41 |
| A100 SXM at $2.19 per hour | $0.74 | $1.02 |

Prices are examples from [Runpod’s pricing page](https://www.runpod.io/pricing) checked 31 December 2026. Actual availability and prices vary. Before budgeting repeated runs, time a real training batch and a realistic free-generation check on the target device. Recheck cached gradients at the chosen precision. Small unbatched workloads can underuse a GPU.

## Earlier check on longer examples

This is a separate timing experiment on original GSM8K solution lines. It compares the costs of candidate objectives. It does not supply the compact schedule estimate. The seven paths ran on the same ten reserved examples with their order rotated. We excluded the first example as a warmup, leaving nine paired measurements. All paths differentiate at least one loss. We checked finite gradients, positive gradient norm by active parameter group and unchanged parameter version counters.

| What was timed | Median seconds per example | Mean seconds per example |
|---|---:|---:|
| Answer digits and stop | 1.71 | 1.97 |
| Full written demonstration | 5.10 | 6.21 |
| Two raw feedback vectors in place of the first line | 6.26 | 7.78 |
| Two fixed pauses in place of that line | 4.94 | 4.44 |
| Omit the line | 3.77 | 5.41 |
| Student with projected feedback and a detached teacher target | 5.09 | 5.125 |
| Additional supervised teacher pass | 3.78 | 4.28 |
| Student and supervised teacher together | 8.93 | 9.41 |

The last row sums the student and teacher times **within each example** before aggregation. The student time already includes obtaining a teacher target with gradients disabled. Only add the separate teacher pass for a recipe that also trains the teacher. The probe omits the last source line when building that teacher prefix. It is a local distillation variant. Differences in text length, cache use, target positions and implementation prohibit interpreting these measurements as a comparison of the published Coconut and CODI recipes. Running the whole timing check took 347.61 seconds after setup. Peak process memory was 5.09 GiB.

## Time already spent on inference

The [100-question screen](screen-results.md) took 4.68 hours across 14 batches, 3.91 with thinking on and 0.77 with it off. The two modes generated 118,634 and 20,502 tokens respectively. Padding and overlapping diagnostics affected timing. Some other checks ran concurrently, so adding their durations would overstate elapsed time.

## Reproduction and limits

All per-example times are wall-clock seconds with a four-core CPU quota, float32 and Qwen3-0.6B. Training probes process one example at a time. Timing trials on a shared host are descriptive. There was no significance test for speed. The learning benefit of any method, Stage 2 runtime, GPU memory use and GPU speed remain unmeasured.

[Compact measurements](recipe-costs.json) · [Timing program](recipe_cost.py) · [Longer measurements](costs.json) · [Longer timing program](cost_probe.py) · [Independent arithmetic check](verify_costs.py) · [Reproduce](reproduce.md#cpu-timing-and-cost-projections)

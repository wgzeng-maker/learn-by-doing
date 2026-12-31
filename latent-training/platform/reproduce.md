# Reproducing the feasibility checks

Run from this directory in a clean Python 3.12 Linux environment. The reference machine is CPU-only with four CPU cores worth of quota and a 16 GiB memory limit. Allow several hours for generation. Run checks sequentially on a small machine. The double-precision probe needs about 9 GiB on its own. No code here updates model weights.

```sh
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
python -m unittest test_platform
python sources.py local --fetch
python data_audit.py local/train.jsonl > local/audit.json
diff audit.json local/audit.json
python exposure.py local/train.jsonl > local/exposure.json
diff exposure.json local/exposure.json
python verify_decode.py local local/decode_check.json
```

[sources.py](sources.py) checks SHA-256 hashes of the original GSM8K training file and Qwen3-0.6B checkpoint, tokenization and generation files. The [frozen protocol](https://github.com/wgzeng-maker/learn-by-doing/blob/6fe395e42408c4f925fd09ac968ecd8cac550eff/latent-training/platform/protocol.md) defines the split and decision rules. Different CPUs, library versions or batch sizes can change the sampled sequence even at a fixed seed.

## Text generation

```sh
python -u screen.py local local/paired --batch 16
python results.py --batches local/paired --results local
python results.py --results local
```

Use a fresh output folder. If interrupted with exactly the same settings, the program skips completed batches after checking their question IDs. Alternating which mode is run first reduces systematic order effects. The generator retains only numbers, lengths, stop reasons, tag counts and timings. The CPU optimization changes the memory layout of the same float32 weights, uses preallocated key/value buffers and groups attention heads for incremental decoding. [Verification](decode_check.json) compares the stock unpadded model at 24 positions, across two modes, three lengths and four fixed continuations including the first prediction. All 24 top choices agreed. This small check cannot guarantee identical long sampled paths.

The initial running process formatted whole numbers ending in zero in scientific notation. Its preliminary string equality flag could mark 4E+1 different from 40. Unit tests caught this during generation. The saved numeric values support rescoring without changing any sampling. [results.py](results.py) recomputes every score from the numeric columns and ignores the preliminary flag. The checked-in generator uses the corrected formatter as well.

## Training mechanics

```sh
python gradient_probe.py local local/unscaled.json
python gradient_probe.py local local/double.json --double --distill-only --count 1
python gradient_probe.py local local/short.json --slots 2 --distill-only
python gradient_probe.py local local/matched.json --match-scale --distill-only
```

Run each command separately. The first and fourth **exit with an error after recording the results** on the reference machine. This is intentional. They failed the 0.5% engineering check. The data in [mechanics.md](mechanics.md) include every row. Numeric tolerances and time measurements may vary on another machine. Use the two-step reference for the initial backward check. Use the same thread count and seed when reproducing.

The probes use the ordinary, differentiable Qwen cache, separate from generation optimizations. They never sample a token between the silent inputs. They verify tensor version counters to guard against in-place updates. Each pass uses a single unpadded example. No loss from a diagnostic is an accuracy estimate.

## Teacher inputs

```sh
python teacher_check.py --root local --file local/teacher.json
python teacher_check.py
python crosscheck.py --only teacher
python crosscheck.py --only gradients
```

The first command collects three predictions per diagnostic question and calculates the planned comparison. The second checks the published summary using the recorded predictions. The last two use independent Python code to recompute the observed loss difference, counts and gradient pass flags. Sign conventions differ in the JSON and the prose. A negative reduction in loss is a positive increase of the same size.

## Follow-ups after independent review

```sh
python format_check.py --root local --out local/formats.json
python format_check.py
python precision.py local local/precision.json
python balance.py local local/balance.json
```

The formatting check reruns the original predictions plus alternative prefixes. It checks the original first-token hits, exact completions and loss against the original teacher measurements. The precision check asks how the two float32 computations compare with one shared higher-precision calculation. The balance check uses a different initialization and new questions. The [plan](balance-plan.md) specifies how to interpret the output.

## Withholding the result of the last calculation

```sh
python equation_check.py --root local --file local/equations.json
python equation_check.py
python verify_diagnostics.py
```

The generation sample, the 100 teacher diagnostics, the eight new gradient checks, the ten timing rows and the 100 equation cases have distinct roles. Keep them out of future efficacy testing. The alternative format check deliberately reuses the teacher examples. The equation test requires 50 eligible additions and 50 eligible subtractions from 938 candidates. The program stops if the candidate counts change. [verify_diagnostics.py](verify_diagnostics.py) independently recomputes the relevant counts, observed paired differences and gradient ratios from the result files, without a model.

## First use of a missing result

```sh
python -m unittest test_platform test_followup
python transition_audit.py local/train.jsonl > local/transition.json
diff transition.json local/transition.json
python transition_probe.py local local/transition_check.json --threads 2
python verify_transition.py local/train.jsonl
python sizing.py
```

The probe runs only on the five designated wiring examples. It checks the first prediction against a cache-free, solution-free forward pass and takes gradients without stepping an optimizer. The independent check reads the published results beside the script. To check a new measurement, put it in a separate copy of this directory in place of `transition_check.json`. The sizing calculation uses hypothetical response probabilities. It makes no measurement of a trained model.

## Proposed curriculum controller

```sh
python pace.py
python -m unittest test_pace
```

This runs the four synthetic readiness histories and verifies the rules against [the configuration](recipe.json). The controller reads question IDs and simulated readiness results. It performs no inference, optimization or sampling. The number of updates in an example is a projection.

## Mode cues at two different positions

```sh
python signature_probe.py local local/signature_check.json --threads 2
python verify_signature.py
```

The probe reuses the five wiring examples, stores only numerical checks, and verifies that zero offsets leave the scores unchanged. The verification script reconstructs the magnitudes of the combined gradients from the recorded lengths and angles beside the script. To verify a fresh run, substitute the new JSON in a separate copy of the directory. [Interpretation and limits](signature.md).

## Proposed RL pilot

```sh
python rl_plan.py local/train.jsonl
python verify_rl_split.py local/train.jsonl
python -m unittest test_rl_plan
```

The first two commands reconstruct the proposed rows and check the stage boundary without loading any model weights. The unit tests use synthetic actions, rewards and a single scalar logit to check the group loss and route probabilities. See [the full schedule](../recipe-settings.md) for unimplemented steps. No RL training or model deployment follows from these checks.

## Published screen and secondary checks

```sh
python results.py
python sensitivity.py
python verify_screen_details.py
python crosscheck.py --data local/train.jsonl
```

For a fresh run, after reconstructing results in `local`, use `python sensitivity.py --results local --write`. Primary and secondary comparisons reuse identical question pairs. The code counts a response under a shorter budget only when the model actually stopped by that point. The shorter budget and boxed-only checks were in the protocol. The separate p-values for the secondary checks, the marker breakdown and the bounds on truncated outcomes are descriptive follow-ups.

## CPU timing and cost projections

Use the same four CPU threads for both measurements. Run the commands one at a time after generation has finished.

```sh
python cost_probe.py local local/costs.json
python recipe_cost.py --root local --out local/recipe-costs.json
python recipe_cost.py
python verify_costs.py
python -m unittest test_platform test_followup test_pace test_rl_plan
```

The first two commands time fresh examples without updating weights. The last three check the published files and software. To verify your own numbers separately, copy the platform directory and replace its two timing files with the new ones. The second command already checks its own output. [Cost assumptions](costs.md)

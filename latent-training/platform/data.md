# GSM8K data audit

The pinned GSM8K training file supports both the curriculum and hidden-state distillation feasibility checks. All 100 proposed development rows have separable written steps and final answers. Reserve those 100 for development and exclude three additional training candidates flagged by the wording scan. This leaves 7,370 eligible training rows under the audit rules.

## Steps and targets

The parser separates a terminal `####` integer answer in all 7,473 rows, including comma-separated and negative values. It uses nonblank rationale lines as steps, yielding 26,720 steps and two to nine steps per row, with a median of three. It skips four blank lines. There are 3,004 prose-only steps, and 95 rows have no calculator annotation. Every annotated line has one annotation.

All 23,716 calculator annotations agree with exact arithmetic, including two using floor division. The last annotation agrees with the final answer in 7,001 of the 7,378 annotated rows. A calculation may be intermediate, so use the delimiter for the target. The parser retains the source and cleaned text for each step. Removing tags also removes a numeric value in 80 annotations whose reported value has no literal numeric match elsewhere on the same line. Inspect these cases before choosing a prose-only representation. Calculator agreement verifies the tagged expressions. It leaves the word problem setup, unannotated prose and final-answer correctness unverified.

- **Curriculum.** Use the line boundaries for replacing a prefix of written steps. Preserve prose-only steps and keep the final answer separate at every stage. A line is a segmentation rule, and the number of reasoning operations per line can vary.
- **Distillation.** The full written rationale supplies teacher context, with the answer serialized separately as required by the implementation. Use identical split and answer conventions across the teacher, student and direct-answer control. Apply numeric answer checks and separate rationale checks to any generated teacher trace before admitting it to training.

## Overlap and split

The proposed development sample uses `random.Random(1729).sample(range(7473), 100)` on zero-based source row indices. Exact question and full-row duplicate counts are zero. Unicode normalization, case folding and tokenization also find zero question duplicates. Masking digit strings finds one two-row template wholly outside development. Masked word trigram Jaccard finds zero crossing pairs at 0.30 and three at 0.20, each involving a different development row and candidate training row. It finds zero pairs within development at 0.20. The three are wording matches for conservative exclusion. The heuristic can miss rewritten versions of the same problem.

Freeze the 100 before using the screen, and exclude the three candidates through the audit's training-index filter. Keep these exclusions in every training arm and in prompt demonstrations, teacher generation, distillation caches and curriculum preprocessing. Generate derived material after splitting and inherit the source row's assignment for every variant. If drawing a new split, group known variants and review the nearest candidates before assigning whole families. Keep the official GSM8K test set untouched during development, including prompt and model selection. Review train and test overlap separately when a final protocol is authorized. This audit covers the supplied training file. Possible exposure in the pretrained checkpoint remains unknown.

## Reproduce

The [audit script](data_audit.py) uses only the Python standard library and reports aggregate counts plus input and split fingerprints. The source file is [GSM8K train.jsonl at the pinned upstream revision](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl).

```sh
python -B latent-training/platform/data_audit.py /workspace/phase1-screen/train.jsonl
```

Input SHA-256 is `17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465`. The sorted development indices serialized as compact JSON hash to `48c106b7d2a6b3c337fd6ae8f0b3cf4b5f77ab651a1b4c901dc4d9faaaf10de3`.

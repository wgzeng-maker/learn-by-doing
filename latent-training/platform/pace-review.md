# Mixed-pass readiness review

Sol 6.2 reviewed [the original controller](https://github.com/wgzeng-maker/learn-by-doing/blob/223160e37d1102ceb29fb98d2eb4b22a8ac2bca3/latent-training/platform/pace.py). The [current version](pace.py) includes the proposed correction.

After two written checks at 28 valid and 16 correct out of 32, replay a mixed report with valid/correct counts of written 30/18, feedback 23/4, pause 26/13 and omit 25/12. All four retry. Change a single feedback row from invalid to wrong. The controller promotes all four at 24/4 for feedback, with zero additional correct answers. I reproduced this on CPU. The existing tests even permit zero correct in every arm.

Keep the format floor of 24 and preregister a shared correctness floor, for example 12 of 32 using identical final-equation scoring in every arm. Retain the joint retry and stop, shared example order and untouched comparison split. The format gate favors easier output formats, and the weakest arm sets everyone’s exposure. Report stopped runs because results from completed runs are conditional on all arms passing.

Regression test with a floor of 12. The replay above must retry then stop at 320 aggregate updates. Replacing only the second feedback report with 24/12 must promote all arms to the matched final pass.

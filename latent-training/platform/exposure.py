"""Measure exact numeric overlap with the answer before choosing teacher input text."""

import argparse
import json
import re
from decimal import Decimal
from pathlib import Path
from random import Random

from data_audit import (
    DATA_SHA256,
    SCREEN_SEED,
    SCREEN_SIZE,
    near_template_pairs,
    parse_solution,
    question_words,
    training_indices,
)
from sources import verify

# Treat an arithmetic minus after a digit as a binary operator. A number inside
# a fraction or expression can match, even when the expression's value does not.
NUMBER = re.compile(
    r"(?<![0-9])-?(?:[0-9]{1,3}(?:,[0-9]{3})+(?![0-9])|[0-9]+)(?:\.[0-9]+)?"
)


def visible(answer, text):
    return any(Decimal(m[0].replace(",", "")) == answer for m in NUMBER.finditer(text))


def audit(rows):
    screen = set(Random(SCREEN_SEED).sample(range(len(rows)), SCREEN_SIZE))
    templates = [question_words(r["question"], mask_numbers=True) for r in rows]
    pool = training_indices(templates, screen, near_template_pairs(templates, screen))
    keep = []
    for i in pool:
        row = rows[i]
        s = parse_solution(row["answer"])
        a = s.final_answer
        full = "\n".join(line.source for line in s.steps)
        early = "\n".join(line.source for line in s.steps[:-1])
        question = visible(a, row["question"])
        prior = visible(a, early)
        contains = visible(a, full)
        keep.append(
            dict(
                question=question,
                full=contains,
                prior=prior,
                with_question=question or contains,
                prior_with_question=question or prior,
                new_in_last_line=contains and not (question or prior),
                last_line_calc=any(
                    c.reported_value == a for c in s.steps[-1].calculations
                ),
                prior_calc=any(
                    c.reported_value == a
                    for line in s.steps[:-1]
                    for c in line.calculations
                ),
                prior_nonempty=bool(early),
                prior_one_line=len(s.steps) == 2,
            )
        )
    return dict(n=len(pool), **{k: sum(int(r[k]) for r in keep) for k in keep[0]})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    args = p.parse_args()
    verify(args.path, DATA_SHA256)
    rows = [json.loads(line) for line in args.path.read_bytes().splitlines()]
    print(json.dumps(audit(rows), indent=2))

"""Inventory the first missing step and a measurable point where its result reappears."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

from data_audit import (
    ANNOTATION,
    DATA_SHA256,
    SCREEN_SEED,
    SCREEN_SIZE,
    near_template_pairs,
    parse_solution,
    question_words,
    training_indices,
)
from exposure import visible
from sources import verify


def remaining(rows, path):
    dev = set(Random(SCREEN_SEED).sample(range(len(rows)), SCREEN_SIZE))
    templates = [question_words(r["question"], mask_numbers=True) for r in rows]
    pool = training_indices(templates, dev, near_template_pairs(templates, dev))
    teacher = {
        r["index"] for r in json.loads((path / "teacher.json").read_text())["rows"]
    }
    balance = {
        r["index"] for r in json.loads((path / "balance.json").read_text())["rows"]
    }
    equations = {
        r["index"] for r in json.loads((path / "equations.json").read_text())["rows"]
    }
    costs = set(
        Random(811).sample([i for i in pool[50:] if i not in teacher | balance], 10)
    )
    reserved = set(pool[:50]) | teacher | balance | equations | costs
    assert len(reserved) == 268 and reserved <= set(pool)
    left = [i for i in pool if i not in reserved]
    assert set(left).isdisjoint(dev)
    return left


def first_target(row, s):
    # No wording after the omitted line is allowed to precede the prediction.
    # Require the missing value to be the first operand of the next calculation.
    if len(s.steps) < 2:
        return None
    a, b = s.steps[:2]
    if len(a.calculations) != 1 or len(b.calculations) != 1:
        return None
    c, d = a.calculations[0], b.calculations[0]
    if not c.exact or not d.exact or c.reported_value.denominator != 1:
        return None
    v = int(c.reported_value)
    m = re.fullmatch(r"([1-9]\d*)\s*([+*/-])\s*([1-9]\d*)", d.expression)
    if not m or int(m[1]) != v or v < 2 or v == s.final_answer:
        return None
    if visible(v, row["question"]) or visible(s.final_answer, row["question"]):
        return None
    # The first operand of line two must reuse the first answer without the
    # second expression trivially repeating the operand on both sides.
    if int(m[3]) == v or d.reported_value == v:
        return None
    return str(v), m[2], m[3]


def classify(row):
    """Numbers in the second calculator expression are operands, before its result."""
    s = parse_solution(row["answer"])
    if len(s.steps) < 2:
        return {}
    a, b = s.steps[:2]
    flags = {}
    if not a.calculations or len(a.calculations) != 1 or not a.calculations[0].exact:
        return flags
    flags["first_calculation"] = True
    val = a.calculations[0].reported_value
    if val.denominator != 1 or val <= 1 or val == s.final_answer:
        return flags
    flags["distinct_integer_gt_one"] = True
    n = int(val)
    flags["already_in_question"] = visible(n, row["question"])
    if flags["already_in_question"]:
        return flags
    flags["absent_from_question"] = True
    tail = "\n".join(line.source for line in s.steps[1:])
    flags["any_later_mention"] = visible(n, tail)
    flags["next_line_mention"] = visible(n, b.source)
    if len(b.calculations) != 1 or not b.calculations[0].exact:
        return flags
    # Restrict the direct dependency test to a positive, two-integer expression.
    # This excludes ambiguous minus signs, hidden operations and rounding.
    m = re.fullmatch(
        r"([1-9]\d*)\s*([+*/-])\s*([1-9]\d*)", b.calculations[0].expression
    )
    if not m or n not in (int(m[1]), int(m[3])):
        return flags
    flags["next_simple_operand"] = True
    tag = ANNOTATION.search(b.source)
    before = b.source[: tag.start()]
    flags["also_before_expression"] = visible(n, before)
    flags["at_start_of_expression"] = int(m[1]) == n
    flags["final_already_in_question"] = visible(s.final_answer, row["question"])
    info = first_target(row, s)
    flags["clear_first_reuse"] = info is not None
    return flags


def pair(row):
    """Isolate two arithmetic operations with a direct numeric dependency."""
    sol = parse_solution(row["answer"])
    if len(sol.steps) != 2 or sol.final_answer <= 0:
        return None
    t = first_target(row, sol)
    if not t:
        return None
    if sol.steps[1].calculations[0].reported_value != sol.final_answer:
        return None
    m = re.fullmatch(
        r"([1-9]\d*)\s*([+*/-])\s*([1-9]\d*)", sol.steps[0].calculations[0].expression
    )
    if not m:
        return None
    a, op, b = m.groups()
    v, op2, c = t
    return (a, op, b, v, op2, c, str(sol.final_answer))


def candidate_pairs(rows, left):
    return {i: t for i in left if (t := pair(rows[i])) is not None}


def fact(x, op, y, result):
    """7*5=35, 5*7=35, 35/5=7 and 35/7=5 share one key."""
    if op not in ("+", "*", "-", "/"):
        raise ValueError(op)
    if op in ("-", "/"):
        x = result
    return ("+" if op in "+-" else "*", *sorted((int(x), int(y))))


def keys(t):
    return {fact(*t[:4]), fact(*t[3:])}


def propose(rows, pairs):
    """Select a small diagnostic, a common practice set, and two held-out sets.

    This is an exploratory design chosen after looking at pool counts. Only
    indices are saved. The first five inspected examples are for wiring tests.
    """
    wiring = sorted(pairs)[:5]
    ids = sorted(set(pairs) - set(wiring))
    rng = Random(1982)
    rng.shuffle(ids)
    templates = [question_words(rows[i]["question"], mask_numbers=True) for i in ids]
    conflicts = defaultdict(set)
    for a, b in near_template_pairs(templates, set(range(len(ids)))):
        conflicts[b].add(a)
    used_facts, used_templates, accepted = set(), set(), set()
    kept = []
    for pos, i in enumerate(ids):
        facts = keys(pairs[i])
        if (
            len(facts) < 2
            or facts & used_facts
            or templates[pos] in used_templates
            or accepted & conflicts[pos]
        ):
            continue
        kept.append(i)
        used_facts.update(facts)
        used_templates.add(templates[pos])
        accepted.add(pos)
    # A second shuffle prevents the greedy filter from assigning common
    # arithmetic systematically to the first split.
    Random(1983).shuffle(kept)
    if len(kept) < 288:
        raise ValueError(f"Only {len(kept)} unique candidates")
    sets = dict(practice=kept[:128], readiness=kept[128:160], comparison=kept[160:288])
    return dict(
        wiring=wiring,
        unique_pool=len(kept),
        proposed=sets,
        second_operators={
            k: dict(sorted(Counter(pairs[i][4] for i in part).items()))
            for k, part in sets.items()
        },
    )


def audit(rows, path):
    left = remaining(rows, path)
    ctr = Counter()
    for i in left:
        for k, v in classify(rows[i]).items():
            if v:
                ctr[k] += 1
    filtered = candidate_pairs(rows, left)
    return dict(
        remaining=len(left),
        simple_pairs=len(filtered),
        ops=dict(sorted(Counter(t[4] for t in filtered.values()).items())),
        pair_index_sha256=hashlib.sha256(
            json.dumps(list(filtered), separators=(",", ":")).encode()
        ).hexdigest(),
        index_sha256=hashlib.sha256(
            json.dumps(left, separators=(",", ":")).encode()
        ).hexdigest(),
        counts=dict(sorted(ctr.items())),
        split=propose(rows, filtered),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_file", type=Path)
    a = parser.parse_args()
    verify(a.train_file, DATA_SHA256)
    data = [json.loads(line) for line in a.train_file.read_bytes().splitlines()]
    print(json.dumps(audit(data, Path(__file__).parent), indent=2))

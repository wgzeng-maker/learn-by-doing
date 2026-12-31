"""Build disjoint question IDs and a bounded Stage 2 dry run. No model code."""

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from random import Random

from data_audit import DATA_SHA256, near_template_pairs, parse_solution, question_words
from exposure import visible
from sources import verify
from transition_audit import candidate_pairs, fact, keys, remaining

HERE = Path(__file__).parent
PLAN = json.loads((HERE / "recipe.json").read_text())["rl"]


def transfer(row):
    """A real change in the task. Source line two uses the inferred value on the right."""
    s = parse_solution(row["answer"])
    if (
        len(s.steps) != 2
        or s.final_answer <= 0
        or any(len(line.calculations) != 1 for line in s.steps)
    ):
        return None
    a, b = [line.calculations[0] for line in s.steps]
    if (
        not a.exact
        or not b.exact
        or a.reported_value.denominator != 1
        or b.reported_value != s.final_answer
    ):
        return None
    v = int(a.reported_value)
    if (
        v <= 1
        or v == s.final_answer
        or visible(v, row["question"])
        or visible(s.final_answer, row["question"])
    ):
        return None
    pat = r"([1-9]\d*)\s*([+*/-])\s*([1-9]\d*)"
    first = re.fullmatch(pat, a.expression)
    second = re.fullmatch(pat, b.expression)
    if not first or not second or int(second[3]) != v or int(second[1]) == v:
        return None
    return second[2], {fact(*first.groups(), v), fact(*second.groups(), s.final_answer)}


def construct(file):
    verify(file, DATA_SHA256)
    rows = [json.loads(line) for line in file.read_bytes().splitlines()]
    s = json.loads((HERE / "transition.json").read_text())["split"]
    used = set(s["wiring"]).union(*s["proposed"].values())
    left = remaining(rows, HERE)
    p = candidate_pairs(rows, left)
    templates = [question_words(r["question"], mask_numbers=True) for r in rows]
    near = {i for ij in near_template_pairs(templates, set(left)) for i in ij}
    rhs = {i: t for i in left if i not in p and (t := transfer(rows[i]))}
    options = sorted((set(p) | set(rhs)) - used - near)
    Random(PLAN["split_seed"]).shuffle(options)

    # Exclude even inverse arithmetic facts from the new transfer evaluation.
    def facts(ids):
        return set().union(*(keys(p[i]) for i in ids))

    blocked = facts(used)
    transfer_ids = []
    additional = set()
    for i in options:
        if i not in rhs:
            continue
        k = rhs[i][1]
        if len(k) != 2 or k & (blocked | additional):
            continue
        transfer_ids.append(i)
        additional.update(k)
        if len(transfer_ids) == PLAN["transfer_examples"]:
            break
    assert len(transfer_ids) == PLAN["transfer_examples"]
    # Repeating a practice fact is allowed. Reusing a readiness or evaluation fact is not.
    protected = facts(used - set(s["proposed"]["practice"])) | additional
    eligible = [
        i
        for i in options
        if i in p and len(keys(p[i])) == 2 and not keys(p[i]) & protected
    ]
    n0, n1 = PLAN["precheck_examples"], PLAN["training_examples"]
    assert len(eligible) >= n0 + n1
    pre = eligible[:n0]
    rl = eligible[n0 : n0 + n1]
    all_ids = pre + rl + transfer_ids
    assert len(all_ids) == len(set(all_ids)) and set(all_ids).isdisjoint(used)
    assert not facts(pre + rl) & additional
    assert len(additional) == 2 * len(transfer_ids)
    assert len({templates[i] for i in used.union(all_ids)}) == len(used) + len(all_ids)
    practice = facts(s["proposed"]["practice"])
    return dict(
        eligible_count=len(eligible),
        precheck=pre,
        practice=rl,
        transfer=transfer_ids,
        transfer_second_ops=dict(
            sorted(Counter(rhs[i][0] for i in transfer_ids).items())
        ),
        practice_facts_in_common_with_stage1=dict(
            sorted(Counter(str(len(keys(p[i]) & practice)) for i in rl).items())
        ),
    )


def budget():
    k, c, n0, n1, n2 = (
        PLAN[key]
        for key in (
            "attempts",
            "questions_per_update",
            "precheck_examples",
            "training_examples",
            "transfer_examples",
        )
    )
    starts = len(PLAN["starts"])
    assert n1 % c == 0 and n1 // c == PLAN["updates_per_start"]
    assert PLAN["evaluation_updates"][-1] == n1 // c
    assert PLAN["evaluation_updates"][0] == 0
    checks = n0 * k * starts
    sampled = n1 * k * starts
    return dict(
        precheck_attempts=checks,
        planned_training_attempts=sampled,
        optimizer_updates=starts * (n1 // c),
        max_sampled_actions_per_attempt=1 + PLAN["max_answer_tokens"],
        locked_transfer_scores=n2 * starts * len(PLAN["evaluation_updates"]),
        forced_route_decodes=2 * n2 * starts * len(PLAN["evaluation_updates"]),
    )


def advantages(rewards):
    """Relative reward at a question, with population SD. Flat groups contribute zero."""
    if len(rewards) != PLAN["attempts"] or any(r not in (0, 1) for r in rewards):
        raise ValueError("Bad outcome group")
    p = sum(rewards) / len(rewards)
    if p in (0, 1):
        return [0.0] * len(rewards)
    return [(r - p) / (math.sqrt(p * (1 - p)) + 1e-8) for r in rewards]


def validate_actions(actions):
    """Score sampled modes and tokens only, including an actual sampled stop."""
    if not actions or actions[0] not in ("take", "skip") or len(actions) < 2:
        raise ValueError("One gate decision and an answer are required")
    answer = actions[1:]
    if (
        len(answer) > PLAN["max_answer_tokens"]
        or any(k not in ("digit", "stop") for k in answer)
        or "stop" in answer[:-1]
        or answer[0] == "stop"
        or (answer[-1] != "stop" and len(answer) < PLAN["max_answer_tokens"])
    ):
        raise ValueError("Invalid sampled action sequence")
    return len(actions)


def step_loss(action_logs, actions, rewards):
    """One on-policy group-relative gradient, using only genuinely sampled actions.

    Exactly one backward pass per group. No clipping of importance ratios,
    replay across policy updates, or use of a token for the continuous vector.
    """
    adv = advantages(rewards)
    if len(actions) != len(adv) or len(action_logs) != len(adv):
        raise ValueError("One action log per attempt required")
    for sequence, row in zip(actions, action_logs, strict=True):
        if len(row) != validate_actions(sequence):
            raise ValueError("Unexpected log probability for action")
    return -sum(v * sum(row) for v, row in zip(adv, action_logs, strict=True)) / len(
        adv
    )


def expected_score(p_take, skip_correct, take_correct):
    """Exact mean correctness under the gate and greedy answer conditional on the route."""
    if not 0 <= p_take <= 1 or skip_correct not in (0, 1) or take_correct not in (0, 1):
        raise ValueError("Invalid policy outcome")
    return p_take * take_correct + (1 - p_take) * skip_correct


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    data = dict(
        status="Proposed, no model runs", split=construct(args.source), budget=budget()
    )
    if args.out:
        args.out.write_text(json.dumps(data, indent=2) + "\n")
    else:
        assert data == json.loads((HERE / "rl-plan.json").read_text())
    print(data["budget"])
    print(
        data["split"]["practice_facts_in_common_with_stage1"],
        data["split"]["transfer_second_ops"],
    )

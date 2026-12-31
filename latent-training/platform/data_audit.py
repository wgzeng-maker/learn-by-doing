#!/usr/bin/env python3
"""Audit local GSM8K JSONL and expose deterministic line-level parsing."""

import argparse
import ast
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import operator
from pathlib import Path
import random
import re
import unicodedata


DATA_SHA256 = "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465"
SCREEN_SEED = 1729
SCREEN_SIZE = 100
FINAL_INTEGER = re.compile(r"-?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)")
ANNOTATION = re.compile(r"<<([^<>]+)>>")
CALCULATION = re.compile(r"[0-9+*/().\s-]+")
BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
}
UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
NUMBER = re.compile(r"\d+(?:[,.]\d+)*")
VISIBLE_NUMBER = re.compile(r"-?[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?")
WORDS = re.compile(r"[^\W_]+", re.UNICODE)
NEAR_THRESHOLD = Fraction(1, 5)


@dataclass(frozen=True)
class Calculation:
    expression: str
    reported_value: Fraction
    exact: bool


@dataclass(frozen=True)
class Step:
    # Every nonempty source line is a boundary, including prose-only lines.
    source: str
    text: str
    calculations: tuple[Calculation, ...]


@dataclass(frozen=True)
class Solution:
    steps: tuple[Step, ...]
    final_answer: int


def expression_value(expression):
    """Interpret basic arithmetic exactly, without evaluating Python source."""
    if not CALCULATION.fullmatch(expression):
        raise ValueError("Unknown calculator syntax")

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return Fraction(ast.get_source_segment(expression, node))
        if isinstance(node, ast.BinOp) and type(node.op) in BINARY_OPERATORS:
            return BINARY_OPERATORS[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY_OPERATORS:
            return UNARY_OPERATORS[type(node.op)](visit(node.operand))
        raise ValueError("Unknown calculator syntax")

    return visit(ast.parse(expression, mode="eval").body)


def parse_solution(answer):
    """Keep prose steps and target separate, flagging annotated discrepancies."""
    lines = answer.strip().splitlines()
    if len(lines) < 2 or not lines[-1].startswith("#### "):
        raise ValueError("Expected rationale and terminal GSM8K answer")
    final = lines[-1][5:].strip()
    if not FINAL_INTEGER.fullmatch(final) or any("####" in line for line in lines[:-1]):
        raise ValueError("Expected a unique integer final answer")

    steps = []
    for line in lines[:-1]:
        if not line.strip():
            continue
        clean = ANNOTATION.sub("", line).strip()
        if not clean or "<<" in clean or ">>" in clean:
            raise ValueError("Empty step or malformed calculator annotation")
        calculations = []
        for tag in ANNOTATION.findall(line):
            expression, reported = (part.strip() for part in tag.split("="))
            value = Fraction(reported)
            calculations.append(Calculation(expression, value, expression_value(expression) == value))
        steps.append(Step(line, clean, tuple(calculations)))
    if not steps:
        raise ValueError("Expected at least one rationale step")
    return Solution(tuple(steps), int(final.replace(",", "")))


def question_words(question, *, mask_numbers=False):
    question = unicodedata.normalize("NFKC", question).casefold()
    if mask_numbers:
        question = NUMBER.sub(" <num> ", question)
    return tuple(WORDS.findall(question))


def duplicate_counts(keys, heldout):
    groups = defaultdict(set)
    for index, key in enumerate(keys):
        groups[key].add(index)
    collisions = [group for group in groups.values() if len(group) > 1]
    crossing = [group for group in collisions if group & heldout and group - heldout]
    return {
        "groups": len(collisions),
        "rows_in_groups": sum(map(len, collisions)),
        "crossing_groups": len(crossing),
        "crossing_eval_rows": sum(len(group & heldout) for group in crossing),
        "crossing_train_rows": sum(len(group - heldout) for group in crossing),
        "eval_eval_pairs": sum(len(group & heldout) * (len(group & heldout) - 1) // 2
                               for group in collisions),
    }


def question_shingles(words):
    return set(zip(words, words[1:], words[2:]))


def near_template_pairs(templates, heldout, threshold=NEAR_THRESHOLD):
    """Find masked trigram overlap candidates touching the held-out set."""
    shingles = [question_shingles(words) for words in templates]
    postings = defaultdict(list)
    for index, entries in enumerate(shingles):
        for entry in entries:
            postings[entry].append(index)
    for index in sorted(heldout):
        shared = Counter(candidate for entry in shingles[index] for candidate in postings[entry])
        for candidate in sorted(shared):
            if index == candidate or (candidate in heldout and candidate < index):
                continue
            intersection = shared[candidate]
            union = len(shingles[index]) + len(shingles[candidate]) - intersection
            if intersection * threshold.denominator >= union * threshold.numerator:
                yield index, candidate


def training_indices(templates, heldout, near_pairs):
    """Exclude evaluation rows and their direct matches under the audit rules."""
    heldout_templates = {templates[index] for index in heldout}
    excluded = heldout | {candidate for _, candidate in near_pairs}
    return tuple(index for index, template in enumerate(templates)
                 if index not in excluded and template not in heldout_templates)


def audit(rows, heldout):
    questions = [row["question"] for row in rows]
    answers = [row["answer"] for row in rows]
    templates = [question_words(question, mask_numbers=True) for question in questions]
    pairs = list(near_template_pairs(templates, heldout))
    cross = [(index, candidate) for index, candidate in pairs if candidate not in heldout]
    counts = Counter()
    train = training_indices(templates, heldout, pairs)
    step_counts = Counter()
    for index, answer in enumerate(answers):
        try:
            solution = parse_solution(answer)
        except (ValueError, SyntaxError, ZeroDivisionError):
            counts["parse_failures"] += 1
            continue
        steps = solution.steps
        counts["parsed_rows"] += 1
        counts["blank_rationale_lines"] += sum(not line.strip() for line in answer.splitlines()[:-1])
        step_counts[len(steps)] += 1
        counts["steps"] += len(steps)
        counts["unannotated_steps"] += sum(not step.calculations for step in steps)
        counts["multi_annotation_steps"] += sum(len(step.calculations) > 1 for step in steps)
        for step in steps:
            if step.calculations:
                visible_values = {Fraction(token.replace(",", ""))
                                  for token in VISIBLE_NUMBER.findall(step.text)}
                counts["annotation_values_missing_from_prose_line"] += sum(
                    calculation.reported_value not in visible_values for calculation in step.calculations
                )
        calculations = [calculation for step in steps for calculation in step.calculations]
        counts["calculator_annotations"] += len(calculations)
        counts["nonexact_annotations"] += sum(not calculation.exact for calculation in calculations)
        counts["rows_with_nonexact_annotations"] += any(not calculation.exact for calculation in calculations)
        counts["terminal_steps_with_annotations"] += bool(steps[-1].calculations)
        if calculations:
            counts["rows_with_annotations"] += 1
            counts["last_annotation_matches_final"] += calculations[-1].reported_value == solution.final_answer
        if index in heldout:
            counts["parsed_eval_rows"] += 1
            counts["eval_rows_with_nonexact_annotations"] += any(not calculation.exact for calculation in calculations)
    counts.setdefault("parse_failures", 0)
    return {
        "rows": len(rows),
        "eval_rows": len(heldout),
        "training_pool_rows_after_exclusions": len(train),
        "parsing": dict(counts),
        "step_counts": dict(sorted(step_counts.items())),
        "duplicates": {
            "exact_rows": duplicate_counts(zip(questions, answers), heldout),
            "exact_questions": duplicate_counts(questions, heldout),
            "format_normalized_questions": duplicate_counts(map(question_words, questions), heldout),
            "numeric_templates": duplicate_counts(templates, heldout),
            "near_templates": {
                "crossing_pairs_at_0.30": sum(
                    candidate not in heldout
                    for _, candidate in near_template_pairs(templates, heldout, Fraction(3, 10))
                ),
                "minimum_jaccard": str(NEAR_THRESHOLD),
                "crossing_pairs": len(cross),
                "crossing_eval_rows": len({index for index, _ in cross}),
                "crossing_train_rows": len({candidate for _, candidate in cross}),
                "eval_eval_pairs": len(pairs) - len(cross),
            },
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_jsonl", type=Path, help="Pinned local GSM8K train.jsonl")
    args = parser.parse_args()
    raw = args.train_jsonl.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != DATA_SHA256:
        parser.error(f"Unexpected SHA-256 {digest}. The screen requires the pinned training file.")
    rows = [json.loads(line) for line in raw.splitlines()]
    heldout = frozenset(random.Random(SCREEN_SEED).sample(range(len(rows)), SCREEN_SIZE))
    report = audit(rows, heldout)
    report["input_sha256"] = digest
    index_bytes = json.dumps(sorted(heldout), separators=(",", ":")).encode()
    report["sorted_eval_indices_sha256"] = hashlib.sha256(index_bytes).hexdigest()
    print(json.dumps(report, indent=2))
    return int(bool(report["parsing"]["parse_failures"]))


if __name__ == "__main__":
    raise SystemExit(main())

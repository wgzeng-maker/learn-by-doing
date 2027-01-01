"""Reproduce rejection of a draft and build grouped development IDs. No model."""

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import pyarrow.parquet as pq

from check_release import HASHES

HERE = Path(__file__).resolve().parent
PLATFORM = HERE.parent / "platform"
sys.path.insert(0, str(PLATFORM))

from data_audit import DATA_SHA256, parse_solution, question_shingles, question_words
from sources import verify
from transition_audit import candidate_pairs, fact, keys, remaining, visible

SFT = {
    "GSM8k-Aug-train.jsonl": "a4fc0ec1ad26c4cacb8126ee27a5f8e208a8892b87fba23fc6fe41bac7ca3746",
    "GSM8k-Aug-test.jsonl": "193b9fc71ba5b055534f57a5fbd7889334259bd226d9dfd03be214bcfcec6fb6",
}
RL = {
    name + ".parquet": sha for name, sha in HASHES.items() if name.startswith("GSM8k-")
}


def key(tag, x):
    return hashlib.sha256(f"{tag}:{x}".encode()).digest()


def norm(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def shingles(text):
    return question_shingles(question_words(text, mask_numbers=True))


def release(path):
    if path.suffix == ".jsonl":
        with path.open() as f:
            for line in f:
                yield json.loads(line)["problem"]
    else:
        for batch in pq.ParquetFile(path).iter_batches(
            columns=["extra_info.question"], batch_size=4096
        ):
            yield from batch.column(0).field("question").to_pylist()


def draft(rows, rest):
    pairs = candidate_pairs(rows, rest)
    pool = [i for i, t in pairs.items() if int(t[-1]) <= 999 and len(keys(t)) == 2]
    seen, facts, selected = set(), set(), []
    for i in sorted(pool, key=lambda x: key("pilot1", x)):
        template = question_words(rows[i]["question"], mask_numbers=True)
        if template not in seen and facts.isdisjoint(keys(pairs[i])):
            selected.append(i)
            seen.add(template)
            facts.update(keys(pairs[i]))
    assert len(selected) == 100 == len(seen) == len(facts) // 2
    return selected


def linked(row):
    s = parse_solution(row["answer"])
    if not (
        2 <= len(s.steps) <= 3
        and 1 <= s.final_answer <= 999
        and all(len(u.calculations) == 1 for u in s.steps)
    ):
        return None
    chain = [u.calculations[0] for u in s.steps]
    if not all(
        c.exact and c.reported_value.denominator == 1 and c.reported_value > 0
        for c in chain
    ):
        return None
    values = [int(c.reported_value) for c in chain]
    if values[-1] != s.final_answer or len(set(values)) != len(chain):
        return None
    if any(visible(v, row["question"]) for v in values):
        return None
    if not all(visible(v, c.expression) for v, c in zip(values, chain[1:])):
        return None
    return chain


def facts(chain):
    # A whole-expression match is a weaker check for multi-operand expressions.
    out = set()
    for c in chain:
        m = re.fullmatch(r"([1-9]\d*)\s*([+*/-])\s*([1-9]\d*)", c.expression)
        if m:
            out.add(fact(*m.groups(), int(c.reported_value)))
        else:
            out.add(("expr", "".join(c.expression.split())))
    return out


def compare_releases(root, rows, old):
    exact = defaultdict(list)
    normal = defaultdict(list)
    masked = defaultdict(list)
    for i, row in enumerate(rows):
        q = row["question"]
        exact[q].append(i)
        normal[norm(q)].append(i)
        masked[re.sub(r"\d+", "#", norm(q))].append(i)
    excluded = set()
    report = {}
    fit_only = set()
    for name, sha in {**SFT, **RL}.items():
        verify(root / name, sha)
        same, close, numberless = set(), set(), set()
        for count, q in enumerate(release(root / name), 1):
            n = norm(q)
            same.update(exact.get(q, ()))
            close.update(normal.get(n, ()))
            numberless.update(masked.get(re.sub(r"\d+", "#", n), ()))
        excluded.update(close | numberless)
        if name == "GSM8k-Aug-train.jsonl":
            fit_only.update(same)
        else:
            fit_only.difference_update(close | numberless)
        report[name] = {
            "release_rows": count,
            "exact": len(same),
            "normalized": len(close),
            "number_masked": len(numberless),
            "draft_exact": len(same.intersection(old)),
            "draft_normalized": len(close.intersection(old)),
        }
    return excluded, report, fit_only


def too_close(root, groups):
    lookup = defaultdict(list)
    for i, terms in groups.items():
        for trigram in terms:
            lookup[trigram].append(i)
    matched = set()
    for name in (*SFT, *RL):
        for q in release(root / name):
            words = shingles(q)
            counts = Counter(i for w in words for i in lookup.get(w, ()))
            for i, n in counts.items():
                if 5 * n >= len(words) + len(groups[i]) - n:
                    matched.add(i)
    return matched


def split(neighbors):
    # Drop high-degree rows first. Keep connected cases on one side of each split.
    chosen = set(neighbors)
    if len(chosen) < 100:
        raise ValueError("too few rows")
    while len(chosen) > 100:
        chosen.remove(
            min(chosen, key=lambda i: (-len(neighbors[i] & chosen), key("drop", i)))
        )
    todo = set(chosen)
    groups = []
    while todo:
        todo.remove(i := min(todo))
        group = {i}
        queue = [i]
        while queue:
            new = neighbors[queue.pop()] & todo
            todo -= new
            group.update(new)
            queue.extend(new)
        groups.append(sorted(group))
    groups.sort(key=lambda g: (len(g), key("groups", g)))
    assert all(len(g) == 1 for g in groups[:8])
    folds = [[] for _ in range(4)]
    for g in reversed(groups[8:]):
        min(folds, key=len).extend(g)
    cal = [g[0] for g in groups[:8]]
    assert list(map(len, folds)) == [23] * 4
    assert set(cal + [row for fold in folds for row in fold]) == chosen
    parts = [cal, *folds]
    for a, b in combinations(parts, 2):
        assert all(neighbors[i].isdisjoint(b) for i in a)
    return cal, folds, dict(sorted(Counter(map(len, groups)).items()))


def training_ids(rows, allowed, keep):
    """Use a separate SFT-exposed pool for the direction. Never score these IDs."""
    chosen = []
    taken = set()
    templates = []
    for i in keep:
        taken.update(facts(linked(rows[i])))
        templates.append(shingles(rows[i]["question"]))
    for i in sorted(allowed, key=lambda j: key("fit-only", j)):
        sequence = linked(rows[i])
        if not sequence or not taken.isdisjoint(facts(sequence)):
            continue
        terms = shingles(rows[i]["question"])
        if any(5 * len(terms & w) >= len(terms | w) for w in templates):
            continue
        chosen.append(i)
        templates.append(terms)
        taken.update(facts(sequence))
        if len(chosen) == 32:
            return chosen
    raise ValueError("insufficient training-only cases")


def proposed(training, root):
    verify(training, DATA_SHA256)
    rows = [json.loads(line) for line in training.read_text().splitlines()]
    sp = json.loads((PLATFORM / "transition.json").read_text())["split"]
    rl = json.loads((PLATFORM / "rl-plan.json").read_text())["split"]
    reserved = set(sp["wiring"]).union(
        *sp["proposed"].values(), rl["practice"], rl["precheck"], rl["transfer"]
    )
    rest = [i for i in remaining(rows, PLATFORM) if i not in reserved]
    old = draft(rows, rest)
    excluded, report, fit_only = compare_releases(root, rows, old)
    allowed = [i for i in rest if i not in excluded]
    chains = {i: chain for i in allowed if (chain := linked(rows[i]))}
    templates = {i: shingles(rows[i]["question"]) for i in chains}
    close = too_close(root, templates)
    pool = sorted(set(chains) - close)
    neighbors = {i: set() for i in pool}
    for i, j in combinations(pool, 2):
        a, b = templates[i], templates[j]
        if 5 * len(a & b) >= len(a | b) or facts(chains[i]) & facts(chains[j]):
            neighbors[i].add(j)
            neighbors[j].add(i)
    cal, folds, sizes = split(neighbors)
    keep = cal + [row for fold in folds for row in fold]
    assert not (reserved | excluded | close).intersection(keep)
    direction = training_ids(rows, (fit_only & set(rest)) - set(old), keep)
    assert set(direction).isdisjoint(set(keep) | reserved | set(old))
    return {
        "status": "Development only. Zero-based indices in pinned GSM8K train. The first draft was rejected.",
        "source_sha256": DATA_SHA256,
        "source_rows": len(rows),
        "remaining": len(rest),
        "draft_size": len(old),
        "release_matches": report,
        "after_text_and_number_mask": len(allowed),
        "linked_candidates": len(chains),
        "near_template_excluded": len(close),
        "before_grouping": len(pool),
        "component_sizes": sizes,
        "chain_lengths": dict(sorted(Counter(len(chains[i]) for i in keep).items())),
        "direction_fit_only_sft_exposed": direction,
        "calibration": cal,
        "pilot_folds": folds,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("--release-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(proposed(args.train, args.release_dir), indent=2))

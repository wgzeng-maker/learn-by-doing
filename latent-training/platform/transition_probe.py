"""No-optimizer check of a proposed first transition on five development examples.

The deployment prefix is built from the question alone. This script checks
information flow and target positions. It never scores the proposed comparison set.
"""

import argparse
import json
import re
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from balance import groups
from data_audit import expression_value
from gradient_probe import Probe, norm, relative
from sources import load, prepare
from transition_audit import pair

ARMS = ("feedback", "pause", "omit", "written")
INSTRUCTION = (
    "Give the last calculation as one equation using numbers and a single "
    "operation. Put no other text in the final answer."
)


def prefix(tok, question):
    """No access to intermediate values, answer, operation or solution length."""
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": question + "\n\n" + INSTRUCTION}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    return prompt + [tok.convert_tokens_to_ids("<think>")]


def equations(t):
    a, op, b, v, op2, c, y = t
    return f"{a}{op}{b}={v}", f"{v}{op2}{c}={y}"


def evaluate(text, t, stopped):
    """Separate failure to follow the format from valid but incorrect values."""
    m = re.fullmatch(r"([1-9][0-9]*)([-+*/])([1-9][0-9]*)=([1-9][0-9]*)", text.strip())
    valid = bool(m and stopped)
    middle = bool(valid and m[1] == t[3])
    final = bool(valid and m[4] == t[-1])
    arithmetic = bool(
        valid and expression_value(text.strip().split("=")[0]) == int(m[4])
    )
    present = bool(valid and t[3] in (m[1], m[3]))
    return dict(
        valid=valid,
        arithmetic=arithmetic,
        intermediate=middle,
        operand=present,
        answer=final,
        both=middle and final and arithmetic,
        either_order=present and final and arithmetic,
        exact=bool(valid and text.strip() == equations(t)[1]),
    )


def targets(probe, t):
    first, last = equations(t)
    a = probe.encode(first) + [probe.end]
    b = probe.encode(last) + [probe.eos]
    sep = probe.encode("\n\n")
    assert len(sep) == 1
    assert b[: len(t[3])] == probe.encode(t[3])
    assert len(probe.encode(t[3])) == len(t[3])  # Qwen splits integer digits
    assert probe.tok.decode(a[:-1]) == first and probe.tok.decode(b[:-1]) == last
    return a, sep, b


def forward(probe, arm, a, sep, b, *, cached=True):
    """Predict the entire written target or only the shared last equation."""
    if arm == "feedback":
        states, _, slots = probe.rollout(2, [probe.end] + sep + b, cached, "raw")
        _, logits = probe.ce(states, b)
        return logits[0], b, slots
    mid = {"pause": probe.pause * 2 + [probe.end], "omit": [probe.end], "written": a}[
        arm
    ]
    ids = probe.prefix + mid + sep + b
    hid = probe.model.model(
        input_ids=torch.tensor([ids]), use_cache=False
    ).last_hidden_state
    second = len(ids) - len(b)
    # Shift by one. The two newlines and any externally supplied markers are masked.
    idx = list(range(second - 1, len(ids) - 1))
    labels = b
    if arm == "written":
        idx = list(range(len(probe.prefix) - 1, len(probe.prefix) + len(a) - 1)) + idx
        labels = a + b
    assert [ids[i + 1] for i in idx] == labels
    return probe.model.lm_head(hid[0, idx]), labels, []


@torch.no_grad()
def first_without_solution(probe, question, arm):
    """Independent, cache-free replay up to the first freely decoded token."""
    emb = probe.embed(prefix(probe.tok, question))
    for _ in range(2 if arm in ("feedback", "pause") else 0):
        if arm == "feedback":
            out = probe.model.model(inputs_embeds=emb, use_cache=False)
            v = out.last_hidden_state[:, -1:]
        else:
            v = probe.embed(probe.pause)
        emb = torch.cat([emb, v], dim=1)
    if arm != "written":
        emb = torch.cat([emb, probe.embed([probe.end] + probe.encode("\n\n"))], dim=1)
    return probe.model.model(inputs_embeds=emb, use_cache=False).last_hidden_state[
        0, -1
    ]


def probe_row(probe, row):
    t = pair(row)
    probe.prefix = prefix(probe.tok, row["question"])
    a, sep, b = targets(probe, t)
    params = groups(probe)["adapters"]
    report = {}
    for arm in ARMS:
        # Run without the reference first. This read has no label input.
        start = first_without_solution(probe, row["question"], arm)
        with torch.no_grad():
            expected = probe.model.lm_head(start)
        logits, labels, slots = forward(probe, arm, a, sep, b)
        diff = (expected - logits[0].detach()).abs().max().item()
        assert diff < 0.01 and expected.argmax() == logits[0].argmax()
        xe = F.cross_entropy(logits, torch.tensor(labels), reduction="none")
        stats = dict(
            targets=len(labels), first_max_logit_delta=diff, top_choice_agrees=True
        )
        if arm == "feedback":
            # The first number is the only target here. No gradient from a later
            # operator, answer or EOS can satisfy the test.
            g = torch.autograd.grad(xe[: len(t[3])].sum(), slots, retain_graph=True)
            stats["first_operand_slot_norms"] = [norm(x) for x in g]
            u = torch.autograd.grad(xe[0], slots, retain_graph=True)
            stats["first_digit_slot_norms"] = [norm(x) for x in u]
        full = torch.autograd.grad(xe.mean(), params)
        stats["adapter_norm"] = norm(torch.cat([x.flatten() for x in full]))
        if arm == "feedback":
            ref, _, _ = forward(probe, arm, a, sep, b, cached=False)
            refg = torch.autograd.grad(F.cross_entropy(ref, torch.tensor(b)), params)
            err = relative(
                torch.cat([x.flatten() for x in full]),
                torch.cat([x.flatten() for x in refg]),
            )
            assert err < 0.005
            stats["adapter_relative_error"] = err
        report[arm] = stats
    assert all(report[k]["targets"] == len(b) for k in ARMS[:3])
    return report


def main(root, destination, threads):
    torch.manual_seed(508)
    rows, dev = prepare(root)
    split = json.loads(Path(__file__).with_name("transition.json").read_text())["split"]
    blocked = set(dev).union(*split["proposed"].values())
    assert set(split["wiring"]).isdisjoint(blocked)
    model, tok = load(root, threads)
    probe = Probe(model, tok, count=2)
    versions = [(p, p._version) for p in model.parameters()]
    reports = []
    start = time.perf_counter()
    for i in split["wiring"]:
        result = probe_row(probe, rows[i])
        assert all(p._version == v for p, v in versions)
        reports.append(dict(index=i, arms=result))
        print(
            "checked",
            i,
            "after",
            round(time.perf_counter() - start, 2),
            "seconds",
            flush=True,
        )
    dest = dict(
        threads=threads, rows=reports, seconds=round(time.perf_counter() - start, 2)
    )
    destination.write_text(json.dumps(dest, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    a = parser.parse_args()
    main(a.root, a.destination, a.threads)

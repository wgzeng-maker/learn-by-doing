"""Does the first digit reach either proposed mode cue? No training or sampling."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from gradient_probe import Probe, relative
from sources import load, prepare
from transition_audit import pair
from transition_probe import prefix, targets


def check_row(probe, row, original):
    # One cue before the first silent vector is formed and one shared by both
    # slots. Zero initialization isolates their partial derivatives at baseline.
    ids = prefix(probe.tok, row["question"])
    x = probe.embed(ids)
    opening = torch.zeros_like(x[:, -1:], requires_grad=True)
    signature = torch.zeros_like(opening, requires_grad=True)
    marker_rms = x[:, -1:].detach().square().mean().sqrt()
    x = torch.cat([x[:, :-1], x[:, -1:] + opening], dim=1)
    dec = probe.model.model
    out = dec(inputs_embeds=x, use_cache=True)
    slots = []
    for _ in range(2):
        slot = out.last_hidden_state[:, -1:] + signature
        slots.append(slot)
        out = dec(
            inputs_embeds=slot, use_cache=True, past_key_values=out.past_key_values
        )
    end = probe.embed([probe.end] + probe.encode("\n\n"))
    out = dec(inputs_embeds=end, use_cache=True, past_key_values=out.past_key_values)
    logits = probe.model.lm_head(out.last_hidden_state[:, -1])
    # The only target is the next digit. The model has seen no solution tokens.
    _, _, b = targets(probe, pair(row))
    loss = F.cross_entropy(logits, torch.tensor(b[:1]))
    before, shared, s1, s2 = torch.autograd.grad(loss, [opening, signature, *slots])
    for g in [before, shared, s1, s2]:
        assert torch.isfinite(g).all() and g.norm() > 0
    # Compare the derivative if one unit of a cue means one local input RMS.
    # Scale factors are constants evaluated at the unperturbed forward pass.
    r1, r2 = [v.detach().square().mean().sqrt() for v in slots]
    scaled_before = before * marker_rms
    scaled_shared = s1 * r1 + s2 * r2
    assert scaled_shared.norm() > 0 and scaled_before.norm() > 0
    baseline = torch.tensor(original["arms"]["feedback"]["first_digit_slot_norms"])
    observed = torch.stack([s1.norm(), s2.norm()])
    slot_change = relative(observed, baseline)
    sum_error = relative(shared, s1 + s2)
    agreement = F.cosine_similarity(s1.flatten(), s2.flatten(), dim=0).item()
    with torch.no_grad():
        baseline_states, _, _ = probe.rollout(
            2, [probe.end] + probe.encode("\n\n"), True, "raw"
        )
        scores = probe.model.lm_head(baseline_states[-1][:, -1])
        score_error = (logits.detach() - scores).abs().max().item()
    return dict(
        opening_norm=before.norm().item(),
        shared_norm=shared.norm().item(),
        marker_rms=marker_rms.item(),
        slot_rms=[r1.item(), r2.item()],
        slot_norms=[s1.norm().item(), s2.norm().item()],
        scaled_opening_norm=scaled_before.norm().item(),
        scaled_shared_norm=scaled_shared.norm().item(),
        slot_cosine=agreement,
        summed_relative_error=sum_error,
        baseline_norm_error=slot_change,
        max_score_delta=score_error,
        passed=bool(slot_change < 0.005 and sum_error < 1e-5 and score_error < 0.01),
    )


def run(root, out, threads):
    torch.manual_seed(508)
    here = Path(__file__).parent
    rows, dev = prepare(root)
    split = json.loads((here / "transition.json").read_text())["split"]
    original = json.loads((here / "transition_check.json").read_text())["rows"]
    assert [r["index"] for r in original] == split["wiring"]
    assert not set(split["wiring"]).intersection(
        set(dev).union(*split["proposed"].values())
    )
    model, tok = load(root, threads)
    probe = Probe(model, tok, count=2)
    versions = [(p, p._version) for p in model.parameters()]
    start = perf_counter()
    records = []
    for r in original:
        row = rows[r["index"]]
        probe.prefix = prefix(tok, row["question"])
        stats = check_row(probe, row, r)
        records.append(dict(index=r["index"], **stats))
        print(
            r["index"],
            stats["passed"],
            "elapsed",
            round(perf_counter() - start, 2),
            flush=True,
        )
        assert all(p._version == v for p, v in versions)
    result = dict(
        threads=threads, rows=records, seconds=round(perf_counter() - start, 2)
    )
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if not all(r["passed"] for r in records):
        raise AssertionError("Signature check failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    run(args.root, args.output, args.threads)

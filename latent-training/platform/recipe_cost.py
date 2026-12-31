"""Time no-update passes for the compact format. Use only wiring examples.

Evaluation times follow reference lengths, not the unknown outputs of a trained
checkpoint. Each call computes logits at every emitted position, including EOS.
"""

import argparse
import json
import resource
from collections import Counter
from math import isclose
from pathlib import Path
from statistics import fmean, median
from time import perf_counter

import torch
from torch.nn import functional as F

from balance import groups
from gradient_probe import Probe
from pace import CONFIG, SPLIT, N, State, batches, scenarios, validate
from sources import MODEL, load, prepare
from transition_audit import pair
from transition_probe import ARMS, forward, prefix, targets

HERE = Path(__file__).parent


def plans():
    """Exact example counts from the controller's successful schedules."""
    for name in ("shortest", "repeat"):
        h = scenarios()[name]["final"]
        assert h["phase"] == "complete"
        calls = Counter()
        scored = Counter()
        for w in range(h["written"]):
            state = State("warmup", w)
            calls.update(arm for batch in batches(state, "written") for _, arm in batch)
            scored["written"] += N
        for m in range(h["mixed"] + 1):
            phase = "mixed" if m < h["mixed"] else "full"
            state = State(phase, h["written"], h["consecutive"], m)
            for a in ARMS:
                calls.update(arm for batch in batches(state, a) for _, arm in batch)
                scored[a] += N if phase == "mixed" else len(SPLIT["comparison"])
        assert (
            sum(calls.values())
            == State(**h).aggregate_updates * CONFIG["optimizer"]["accumulate"]
        )
        yield name, dict(training=dict(calls), evaluation=dict(scored))


def loaded_config(probe):
    """Check that settings in the published proposal apply to this timing code."""
    validate()
    model = probe.model
    adapter = CONFIG["adapter"]
    interface = CONFIG["interface"]
    assert MODEL == CONFIG["revision"]
    assert model.dtype == torch.float32 and CONFIG["precision"] == "float32"
    assert model.config.attention_dropout == adapter["dropout"] == 0
    assert adapter["rank"] == 8 and adapter["scaling"] == 1
    assert set(adapter["layers"]) == {"q_proj", "v_proj"}
    assert sum(p.numel() for p in groups(probe)["adapters"]) == 1146880
    assert not interface["signature"] and not interface["learned_switch"]
    assert interface["feedback_positions"] == 2
    assert probe.encode(interface["start"]) == [probe.start]
    assert probe.encode(interface["end"]) == [probe.end]
    assert probe.encode(interface["pause_token"]) == probe.pause
    assert adapter["freeze_base"]
    for name, p in model.named_parameters():
        assert p.requires_grad == any(
            f"self_attn.{proj}.{factor}.weight" in name
            for proj in adapter["layers"]
            for factor in ("a", "b")
        )


@torch.no_grad()
def decode_cost(probe, arm, a, sep, b):
    """Step through a reference of known length. Greedy choices are discarded."""
    dec = probe.model.model
    state = dec(input_ids=torch.tensor([probe.prefix]), use_cache=True)

    def step(input_ids):
        return dec(
            input_ids=torch.tensor([input_ids]),
            past_key_values=state.past_key_values,
            use_cache=True,
        )

    def project():
        scores = probe.model.lm_head(state.last_hidden_state[0, -1])
        return scores.argmax().item()

    if arm == "written":
        for tok in a:
            project()
            state = step([tok])
    elif arm == "feedback":
        for _ in range(2):
            state = dec(
                inputs_embeds=state.last_hidden_state[:, -1:],
                past_key_values=state.past_key_values,
                use_cache=True,
            )
        state = step([probe.end])
    elif arm in ("pause", "omit"):
        state = step((probe.pause * 2 if arm == "pause" else []) + [probe.end])
    else:
        raise ValueError(arm)
    state = step(sep)
    for t in b[:-1]:
        project()
        state = step([t])
    project()  # EOS prediction


def update_cost(probe, arm, a, sep, b):
    """Simulate a supervised training example. No optimizer or parameter update."""
    probe.model.zero_grad(set_to_none=True)
    logits, labels, _ = forward(probe, arm, a, sep, b)
    loss = F.cross_entropy(logits, torch.tensor(labels))
    loss.backward()
    grad = torch.cat([p.grad.flatten() for p in groups(probe)["adapters"]])
    assert torch.isfinite(grad).all() and 0 < float(grad.norm()) < float("inf")
    return len(labels)


def totals(records):
    kept = records[1:]
    means = {
        mode: {arm: fmean(r[mode][arm] for r in kept) for arm in ARMS}
        for mode in ("training", "evaluation")
    }
    medians = {
        mode: {arm: median(r[mode][arm] for r in kept) for arm in ARMS}
        for mode in ("training", "evaluation")
    }
    plans_out = {}
    for name, counts in plans():
        seconds = {
            mode: sum(means[mode][a] * ct[a] for a in ARMS)
            for mode, ct in counts.items()
        }
        plans_out[name] = dict(
            counts=counts, seconds=seconds, total_h=sum(seconds.values()) / 3600
        )
    return dict(
        seconds_per_example=means, median_seconds=medians, projections=plans_out
    )


def verify(records):
    ids = json.loads((HERE / "transition.json").read_text())["split"]["wiring"]
    assert [x["index"] for x in records] == ids
    for j, x in enumerate(records):
        assert x["warmup"] == (j == 0)
        assert 1 <= x["first"] <= CONFIG["interface"]["max_first_tokens"]
        assert 1 <= x["last"] <= CONFIG["interface"]["max_last_tokens"]
        for a in ARMS:
            assert x["targets"][a] == x["last"] + (x["first"] if a == "written" else 0)
            assert 0 < x["training"][a] < float("inf") and 0 < x["evaluation"][
                a
            ] < float("inf")


def run(root, out):
    torch.manual_seed(CONFIG["seed"])
    rows, dev = prepare(root)
    ids = json.loads((HERE / "transition.json").read_text())["split"]["wiring"]
    assert set(ids).isdisjoint(set(dev).union(*SPLIT.values()))
    model, tok = load(root, 4)
    probe = Probe(model, tok, count=2)
    probe.projector.requires_grad_(False)
    loaded_config(probe)
    versions = [(p, p._version) for p in model.parameters()]
    records = []
    start = perf_counter()
    for j, i in enumerate(ids):
        probe.prefix = prefix(tok, rows[i]["question"])
        a, sep, b = targets(probe, pair(rows[i]))
        r = dict(
            index=i,
            warmup=j == 0,
            first=len(a),
            last=len(b),
            prefix=len(probe.prefix),
            training={},
            evaluation={},
            targets={},
        )
        shift = (j - 1) % len(ARMS)
        for arm in ARMS[shift:] + ARMS[:shift]:
            start_t = perf_counter()
            r["targets"][arm] = update_cost(probe, arm, a, sep, b)
            r["training"][arm] = round(perf_counter() - start_t, 5)
            probe.model.zero_grad(set_to_none=True)
            start_e = perf_counter()
            decode_cost(probe, arm, a, sep, b)
            r["evaluation"][arm] = round(perf_counter() - start_e, 5)
            assert all(p._version == v for p, v in versions)
        records.append(r)
        print(i, round(perf_counter() - start, 2), "seconds", flush=True)
    verify(records)
    result = dict(
        records=records,
        **totals(records),
        seconds=round(perf_counter() - start, 3),
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        threads=4,
    )
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def check(out):
    result = json.loads(out.read_text())
    records = result["records"]
    verify(records)
    for k, v in totals(records).items():
        assert result[k] == v
    for name, info in result["projections"].items():
        # Independent closed-form example counts without the scheduler.
        w, m = {"shortest": (2, 1), "repeat": (3, 2)}[name]
        t = {
            "written": 128 * (w + 1) + 320 * m,
            **{a: 64 * m + 128 for a in ("feedback", "pause", "omit")},
        }
        e = {
            "written": 32 * (w + m) + 128,
            **{a: 32 * m + 128 for a in ("feedback", "pause", "omit")},
        }
        assert info["counts"] == dict(training=t, evaluation=e)
        seconds = sum(
            (r["training"][a] * t[a] + r["evaluation"][a] * e[a]) / 4
            for r in records[1:]
            for a in ARMS
        )
        assert isclose(seconds / 3600, info["total_h"])
        print(name, info["seconds"], round(seconds / 3600, 3), "h")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--out", type=Path, default=HERE / "recipe-costs.json")
    args = parser.parse_args()
    if args.root:
        run(args.root, args.out)
    check(args.out)

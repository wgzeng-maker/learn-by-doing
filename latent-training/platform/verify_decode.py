"""Compare optimized generation with the stock decoder on unpadded training examples."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

import screen
from data_audit import near_template_pairs, question_words, training_indices
from sources import load, prepare


def examples(rows, ids):
    contexts = [question_words(r["question"], mask_numbers=True) for r in rows]
    held = set(ids)
    return training_indices(contexts, held, near_template_pairs(contexts, held))


@torch.inference_mode()
def check(root):
    rows, ids = prepare(root)
    candidates = examples(rows, ids)[:50]
    selected = sorted(candidates, key=lambda j: len(rows[j]["question"]))
    group = [selected[0], selected[23], selected[-1]]
    model, tok = load(root, 2)
    outcomes = []
    stock = {}
    for mode in ["off", "on"]:
        fixed = tok.encode("Here are three numbers", add_special_tokens=False)[:3]
        assert len(fixed) == 3
        for i in group:
            ids_in = screen.prompt(tok, rows[i]["question"], mode)
            seq = torch.tensor([ids_in + fixed])
            baseline = model(seq, use_cache=False, logits_to_keep=4).logits[0]
            stock[i, mode] = baseline.clone()
    screen.column_major(model)
    for mode in ["off", "on"]:
        observed = []

        def draw(logits, streams):
            j = len(observed)
            observed.append(logits.clone())
            return [fixed[j] if j < 3 else tok.eos_token_id] * len(streams)

        with patch.object(screen, "draw", draw):
            list(screen.decode(model, tok, rows, group, mode, cap=4))
        for k, i in enumerate(group):
            a = torch.stack(observed, 1)[k]
            b = stock[i, mode]
            top = a.argmax(-1).eq(b.argmax(-1))
            diff = (a - b).abs().max().item()
            tv = (a.softmax(-1) - b.softmax(-1)).abs().sum(-1).max().item() / 2
            print("checking", mode, i, diff, tv, top.tolist(), flush=True)
            assert top.all() and diff < 0.01 and tv < 0.001
            outcomes.append(
                dict(
                    index=i,
                    mode=mode,
                    positions=len(top),
                    max_logit_error=diff,
                    max_probability_tv=tv,
                    argmax_matches=int(top.sum()),
                )
            )
    return outcomes


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(check(args.root), indent=2) + "\n")

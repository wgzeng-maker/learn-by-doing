"""CPU-only paired screen. Writes numeric answers and lengths, never generated traces."""

import argparse
import csv
import json
import random
import re
import time
from decimal import Decimal
from pathlib import Path

from data_audit import parse_solution
from sources import load, prepare

LIMIT = 2048
INSTRUCTION = (
    r"Put only the final numerical answer in your response, in the form \boxed{number}."
)
NUMBER = re.compile(r"[-+]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?")
FIELDS = [
    "index",
    "mode",
    "gold",
    "prediction",
    "correct",
    "format",
    "stop",
    "prompt_tokens",
    "generated",
    "open",
    "close",
    "thought_tokens",
    "batch",
]


def canonical(x):
    if x == "":
        return ""
    value = Decimal(str(x).replace(",", ""))
    if not value.is_finite():
        raise ValueError("Non-finite prediction")
    return str(int(value)) if value == value.to_integral_value() else format(value, "f")


def numeric(text):
    x = text.strip().removeprefix(r"\$").removeprefix("$").strip()
    if NUMBER.fullmatch(x):
        return canonical(x)
    return ""


def extract(text):
    boxes = re.findall(r"\\boxed\s*\{([^{}]*)\}", text)
    for box in reversed(boxes):
        n = numeric(box)
        if n:
            return n, "box"
    n = numeric(text.strip().removesuffix("."))
    return (n, "bare") if n else ("", "missing")


def prompt(tok, question, mode):
    return tok.apply_chat_template(
        [{"role": "user", "content": question + "\n\n" + INSTRUCTION}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=mode == "on",
    )


def parse_tokens(tok, seq, eos):
    opening, closing = (tok.convert_tokens_to_ids(x) for x in ("<think>", "</think>"))
    opens, closes = seq.count(opening), seq.count(closing)
    stop = "eos" if seq[-1] in eos else "cap"
    boundary = len(seq) - seq[::-1].index(closing) if closes else 0
    incomplete = opening in seq[boundary:]
    trace = len(seq) if incomplete else boundary
    if stop == "cap" or incomplete:
        number, fmt = "", "cut" if stop == "cap" else "open"
    else:
        number, fmt = extract(tok.decode(seq[boundary:-1], skip_special_tokens=False))
    return dict(
        prediction=number,
        format=fmt,
        stop=stop,
        generated=len(seq),
        open=opens,
        close=closes,
        thought_tokens=trace,
    )


def draw(logits, streams):
    import torch

    values, indices = logits.topk(20, dim=-1)
    p = (values.double() / 0.6).softmax(-1)
    p = p.masked_fill(p.cumsum(-1) - p >= 0.95, 0)
    cdf = (p / p.sum(-1, keepdim=True)).cumsum(-1)
    u = torch.tensor([s.random() for s in streams], dtype=cdf.dtype).unsqueeze(1)
    if not torch.isfinite(cdf).all():
        raise ValueError("Non-finite distribution")
    pos = (cdf < u).sum(-1, keepdim=True).clamp_max(19)
    return indices.gather(-1, pos).squeeze(1).tolist()


def column_major(model):
    # Same float32 values, arranged for small CPU matrix products. Preserve weight tying.
    import torch

    for m in model.modules():
        if isinstance(m, torch.nn.Linear):
            m.weight.data = m.weight.data.T.contiguous().T


class InferenceCache:
    """In-place KV storage for the pinned full-attention Qwen3 decoder only."""

    def __init__(self, cfg, size, length, dtype):
        import torch

        self.n = 0
        self.layers = [
            torch.empty(
                (2, size, cfg.num_key_value_heads, length, cfg.head_dim), dtype=dtype
            )
            for _ in range(cfg.num_hidden_layers)
        ]

    def get_seq_length(self, *args):
        return self.n

    def update(self, key, value, layer_idx, cache_kwargs):
        if key.requires_grad or value.requires_grad:
            raise ValueError("Generation only")
        end = self.n + key.size(2)
        k, v = self.layers[layer_idx].unbind(0)
        k[:, :, self.n : end].copy_(key)
        v[:, :, self.n : end].copy_(value)
        return k[:, :, :end], v[:, :, :end]


def decode(model, tok, rows, ids, mode, cap=LIMIT, progress=False):
    import torch
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    prompts = [prompt(tok, rows[i]["question"], mode) for i in ids]
    eos = set(model.generation_config.eos_token_id)
    streams = [random.Random(41000 + i) for i in ids]
    cfg = model.config
    width = max(map(len, prompts))
    batch = len(ids)
    tokens = torch.full((batch, width), tok.pad_token_id, dtype=torch.long)
    valid = torch.zeros((batch, width + cap), dtype=torch.bool)
    for j, x in enumerate(prompts):
        tokens[j, -len(x) :] = torch.tensor(x)
        valid[j, width - len(x) :] = True
    pos = (valid[:, :width].long().cumsum(-1) - 1).clamp_min(0)
    valid[:, width:] = True
    mask = (
        torch.ones(width, width, dtype=torch.bool).tril()[None, None]
        & valid[:, None, None, :width]
    )
    cache = InferenceCache(cfg, batch, width + cap, torch.float32)
    seq = [[] for _ in ids]
    finished = [False] * batch
    # Use grouped heads for single queries to avoid copying the entire prefix for each query.
    sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]

    def grouped(module, q, k, v, attention_mask, scaling=None, **kwargs):
        if q.size(2) != 1:
            return sdpa(module, q, k, v, attention_mask, scaling=scaling, **kwargs)
        b, h, _, d = q.shape
        grouped_q = q.reshape(b, k.size(1), h // k.size(1), d)
        out = torch.nn.functional.scaled_dot_product_attention(
            grouped_q, k, v, attn_mask=attention_mask, scale=scaling
        )
        return out.reshape(b, 1, h, d), None

    name = "screen_cpu_grouped"
    ALL_ATTENTION_FUNCTIONS.register(name, grouped)
    old = cfg._attn_implementation
    cfg._attn_implementation = name
    try:
        with torch.inference_mode():
            for step in range(cap):
                z = model(
                    input_ids=tokens,
                    position_ids=pos,
                    past_key_values=cache,
                    attention_mask={"full_attention": mask},
                    use_cache=True,
                    logits_to_keep=1,
                )
                cache.n += tokens.size(1)
                nxt = draw(z.logits[:, -1], streams)
                for j, x in enumerate(nxt):
                    if not finished[j]:
                        seq[j].append(x)
                        finished[j] = x in eos
                if progress and (step + 1) % 128 == 0:
                    print(
                        "progress",
                        mode,
                        ids[0],
                        step + 1,
                        sum(finished),
                        "finished",
                        time.time(),
                        flush=True,
                    )
                if all(finished):
                    break
                tokens = torch.tensor(nxt).unsqueeze(1)
                pos = pos[:, -1:] + 1
                mask = valid[:, None, None, : cache.n + 1]
    finally:
        cfg._attn_implementation = old
    for i, p, out in zip(ids, prompts, seq):
        metrics = parse_tokens(tok, out, eos)
        gold = parse_solution(rows[i]["answer"]).final_answer
        yield dict(
            index=i,
            mode=mode,
            gold=gold,
            prompt_tokens=len(p),
            correct=int(metrics["prediction"] == str(gold)),
            **metrics,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    rows, ids = prepare(args.root)
    model, tok = load(args.root)
    column_major(model)
    args.output.mkdir(exist_ok=True, parents=True)
    for start in range(0, len(ids), args.batch):
        group = ids[start : start + args.batch]
        for mode in ("off", "on") if (start // args.batch) % 2 == 0 else ("on", "off"):
            name = f"{start:03}-{mode}"
            path = args.output / (name + ".csv")
            if path.exists():
                with path.open() as f:
                    if [int(r["index"]) for r in csv.DictReader(f)] != group:
                        raise ValueError("Use a clean output directory")
                continue
            print("start", name, time.time(), flush=True)
            t = time.perf_counter()
            result = list(decode(model, tok, rows, group, mode, progress=True))
            seconds = time.perf_counter() - t
            tmp = path.with_suffix(".tmp")
            with tmp.open("w") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
                w.writeheader()
                w.writerows(dict(r, batch=name) for r in result)
            path.with_suffix(".json").write_text(
                json.dumps(
                    dict(
                        batch=name,
                        seconds=round(seconds, 3),
                        count=len(group),
                        tokens=sum(r["generated"] for r in result),
                        padded_steps=max(r["generated"] for r in result),
                    )
                )
            )
            tmp.replace(path)
            print("done", name, round(seconds, 2), flush=True)


if __name__ == "__main__":
    main()

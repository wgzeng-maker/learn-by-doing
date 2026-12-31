"""No-step mechanical checks for hidden feedback and boundary distillation on Qwen3."""

import argparse
import json
import math
import resource
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from data_audit import parse_solution
from sources import load, prepare
from verify_decode import examples


class Adapter(nn.Module):
    """A standard zero-output starting point for the student and the shared teacher."""

    def __init__(self, layer, rank=8):
        super().__init__()
        self.base = layer
        self.a = nn.Linear(layer.in_features, rank, bias=False)
        self.b = nn.Linear(rank, layer.out_features, bias=False)
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return self.base(x) + self.b(self.a(x))


def norm(g):
    if g is None or not torch.isfinite(g).all() or not g.norm().item() > 0:
        raise AssertionError("Missing, nonfinite or zero gradient")
    return g.norm().item()


def relative(a, b):
    scale = max(b.norm().item(), 1e-12)
    err = (a - b).norm().item() / scale
    if not math.isfinite(err):
        raise AssertionError("Invalid comparison")
    return err


def compare(a, b, limit=0.005):
    err = relative(a, b)
    if err > limit:
        raise AssertionError(f"Cached/reference relative L2 difference {err:g}")
    return err


class Probe:
    def __init__(self, model, tok, scale=1.0, count=6):
        self.count = count
        self.scale = scale
        self.model = model
        self.tok = tok
        self.emb = model.get_input_embeddings()
        for layer in model.model.layers:
            attn = layer.self_attn
            attn.q_proj = Adapter(attn.q_proj)
            attn.v_proj = Adapter(attn.v_proj)
        d = model.config.hidden_size
        self.projector = nn.Sequential(
            nn.Linear(d, d), nn.GELU(), nn.Linear(d, d), nn.LayerNorm(d)
        )
        self.adapter = model.model.layers[0].self_attn.v_proj.b.weight
        self.start = tok.convert_tokens_to_ids("<think>")
        self.end = tok.convert_tokens_to_ids("</think>")
        self.eos = tok.eos_token_id
        self.pause = tok.encode(".", add_special_tokens=False)
        assert (
            len(self.pause) == 1
            and len(set([self.start, self.end, self.eos, *self.pause])) == 4
        )

    def encode(self, x):
        return self.tok.encode(x, add_special_tokens=False)

    def embed(self, ids):
        return self.emb(torch.tensor([ids]))

    def setup(self, row):
        sol = parse_solution(row["answer"])
        q = self.tok.apply_chat_template(
            [{"role": "user", "content": row["question"]}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        self.prefix = q + [self.start]
        self.lines = [self.encode(s.source + "\n") for s in sol.steps]
        target = str(sol.final_answer)
        lead = "\nThe answer is: "
        self.marker = self.encode(lead)
        self.answer = self.encode(lead + target)
        # Reject a boundary where the last prefix token also contains part of the answer.
        assert self.answer[: len(self.marker)] == self.marker
        assert self.tok.decode(self.answer[len(self.marker) :]) == target
        self.answer += [self.eos]
        self.teacher_ids = self.prefix + sum(self.lines, []) + [self.end] + self.answer
        self.teacher_boundary = (
            len(self.teacher_ids) - len(self.answer) + len(self.marker) - 1
        )
        self.student_boundary = len(self.prefix) + self.count + len(self.marker)
        assert (
            self.teacher_ids[self.teacher_boundary + 1] == self.answer[len(self.marker)]
        )
        assert self.teacher_ids[self.teacher_boundary] == self.marker[-1]

    def rollout(self, n, suffix, cached, kind, cut=False):
        # This uses stock autograd-capable Qwen, never the generation-only KV buffer.
        prefix = self.embed(self.prefix)
        z = self.model.model(inputs_embeds=prefix, use_cache=cached)
        full = prefix
        hs, slots = [], []
        for i in range(n):
            source = z.last_hidden_state[:, -1:, :]
            hs.append(source)
            if kind == "pause":
                slot = self.embed(self.pause)
            elif kind == "projected":
                slot = self.projector(source) * self.scale
            else:
                slot = source
            if cut and i == 0:
                slot = slot.detach().requires_grad_()
            slots.append(slot)
            if cached:
                z = self.model.model(
                    inputs_embeds=slot,
                    past_key_values=z.past_key_values,
                    use_cache=True,
                )
            else:
                full = torch.cat([full, slot], 1)
                z = self.model.model(inputs_embeds=full, use_cache=False)
        tail = self.embed(suffix)
        if cached:
            z = self.model.model(
                inputs_embeds=tail,
                past_key_values=z.past_key_values,
                output_hidden_states=True,
                use_cache=True,
            )
        else:
            z = self.model.model(
                inputs_embeds=torch.cat([full, tail], 1),
                output_hidden_states=True,
                use_cache=False,
            )
        states = [h[:, -len(suffix) :] for h in z.hidden_states]
        return states, hs, slots

    def ce(self, states, targets):
        # First position conditions the first supervised token, final position has no target.
        logits = self.model.lm_head(states[-1][:, -(len(targets) + 1) : -1])
        assert logits.size(1) == len(targets)
        return F.cross_entropy(logits[0], torch.tensor(targets)), logits

    def curriculum(self, cached, cut=False, pause=False):
        remaining = sum(self.lines[1:], []) + self.answer
        states, hs, slots = self.rollout(
            2, [self.end] + remaining, cached, "pause" if pause else "raw", cut=cut
        )
        ce, logits = self.ce(states, remaining)
        targets = [self.adapter] if pause else [self.adapter, hs[0], *slots]
        g = torch.autograd.grad(ce, targets, allow_unused=True)
        metrics = dict(loss=ce.item(), adapter_grad=norm(g[0]), targets=len(remaining))
        if not pause:
            assert (g[1] is None) == cut
            metrics.update(
                slot_grads=[norm(a) for a in g[2:]],
                source_absent=g[1] is None,
                raw_rms=slots[0].detach().square().mean().sqrt().item(),
                marker_rms=self.embed([self.start]).square().mean().sqrt().item(),
            )
        return metrics, logits.detach(), [a.detach() for a in g[2:]]

    def teacher(self):
        ids = torch.tensor([self.teacher_ids])
        with torch.no_grad():
            full = self.model.model(ids, use_cache=False, output_hidden_states=True)
            target = [v[:, self.teacher_boundary].detach() for v in full.hidden_states]
            # Future gold tokens must have no effect on the teacher target.
            pre = self.model.model(
                ids[:, : self.teacher_boundary + 1],
                use_cache=False,
                output_hidden_states=True,
            )
            discrepancy = max(
                compare(h[:, -1], t)
                for h, t in zip(pre.hidden_states, target, strict=True)
            )
        assert all(not t.requires_grad and t.std().item() > 0 for t in target)
        z = self.model.model(ids, use_cache=False)
        loss, _ = self.ce([z.last_hidden_state], self.teacher_ids[len(self.prefix) :])
        g = torch.autograd.grad(loss, self.adapter)[0]
        return target, dict(
            loss=loss.item(),
            adapter_grad=norm(g),
            future_prefix_error=discrepancy,
            teacher_boundary=self.teacher_boundary,
            student_boundary=self.student_boundary,
            boundary_token=self.marker[-1],
            targets=len(self.teacher_ids) - len(self.prefix),
        )

    def distill(self, cached, teacher):
        suffix = [self.end] + self.answer
        states, hs, slots = self.rollout(self.count, suffix, cached, "projected")
        index = len(self.marker)
        assert (
            suffix[index] == self.marker[-1]
            and suffix[index + 1] == self.answer[len(self.marker)]
        )
        layers = [
            F.smooth_l1_loss(h[:, index], t) / t.std()
            for h, t in zip(states, teacher, strict=True)
        ]
        assert (
            layers[0].item() == 0
            and len(layers) == self.model.config.num_hidden_layers + 1
        )
        loss = torch.stack(layers).mean()
        ce, logits = self.ce(states, self.answer)
        g = torch.autograd.grad(
            loss,
            [self.adapter, self.projector[0].weight, hs[0], *slots],
            retain_graph=True,
        )
        gc = torch.autograd.grad(ce, [self.adapter, self.projector[0].weight, *slots])
        metrics = dict(
            loss=loss.item(),
            adapter_grad=norm(g[0]),
            projector_grad=norm(g[1]),
            source_grad=norm(g[2]),
            slot_grads=[norm(a) for a in g[3:]],
            student_ce=ce.item(),
            student_ce_adapter_grad=norm(gc[0]),
            student_ce_projector_grad=norm(gc[1]),
            student_ce_slot_grads=[norm(a) for a in gc[2:]],
            layer_count=len(layers),
            embedding_term=layers[0].item(),
            targets=len(self.answer),
            slot_rms=slots[0].detach().square().mean().sqrt().item(),
        )
        return (
            metrics,
            logits.detach(),
            [a.detach() for a in g[3:]],
            [a.detach() for a in slots],
            [a.detach() for a in (g[0], g[1], gc[0], gc[1])],
        )

    def run(self, row, distill_only=False):
        self.setup(row)
        info = dict(prefix=len(self.prefix), lines=len(self.lines))

        def measure(name, fn, *args, **kw):
            start = time.perf_counter()
            val = fn(*args, **kw)
            info[name + "_s"] = round(time.perf_counter() - start, 3)
            print(name, info[name + "_s"], flush=True)
            return val

        if not distill_only:
            base, logits, grads = measure("curriculum", self.curriculum, True)
            ref, raw, ref_grads = measure("recompute", self.curriculum, False)
            cut, detached, _ = measure("detach", self.curriculum, True, cut=True)
            pause, _, _ = measure("pause", self.curriculum, True, pause=True)
            assert base["targets"] == pause["targets"] == cut["targets"]
            assert torch.equal(logits, detached) and cut["loss"] == base["loss"]
            info.update(
                curriculum=base,
                detached=cut,
                pause=pause,
                feedback_logit_error=compare(logits, raw),
                feedback_grad_error=max(map(compare, grads, ref_grads)),
                feedback_loss_diff=abs(base["loss"] - ref["loss"]),
            )
            del logits, raw, detached
        target, teacher = measure("teacher", self.teacher)
        student, logits, grads, values, other = measure(
            "distill", self.distill, True, target
        )
        reference, raw, ref_grads, ref_values, ref_other = measure(
            "distill_recompute", self.distill, False, target
        )
        info.update(
            teacher=teacher,
            student=student,
            student_logit_error=relative(logits, raw),
            slot_error=list(map(relative, values, ref_values)),
            slot_grad_error=list(map(relative, grads, ref_grads)),
            parameter_grad_error=list(map(relative, other, ref_other)),
            slot_grad_cosine=[
                F.cosine_similarity(x.flatten(), y.flatten(), dim=0).item()
                for x, y in zip(grads, ref_grads, strict=True)
            ],
            student_grad_error=max(map(relative, grads, ref_grads)),
            matching_loss_diff=abs(student["loss"] - reference["loss"]),
        )
        info["match_pass"] = (
            max(
                [
                    info["student_logit_error"],
                    info["student_grad_error"],
                    *info["parameter_grad_error"],
                ]
            )
            <= 0.005
        )
        print(
            "scale",
            self.scale,
            "pass",
            info["match_pass"],
            "max relative slot grad error",
            info["student_grad_error"],
            "logits",
            info["student_logit_error"],
            flush=True,
        )
        return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--double", action="store_true")
    p.add_argument("--slots", type=int, default=6, choices=[1, 2, 4, 6])
    p.add_argument("--match-scale", action="store_true")
    p.add_argument("--distill-only", action="store_true")
    p.add_argument("--count", type=int, default=3, choices=[1, 2, 3])
    args = p.parse_args()
    rows, ids = prepare(args.root)
    pool = examples(rows, ids)
    torch.manual_seed(701)
    model, tok = load(args.root, args.threads)
    if args.match_scale:
        # Empirical base vocabulary scale, excluding chat and control symbols.
        w = model.get_input_embeddings().weight[: tok.vocab_size]
        args.scale = (w.norm(dim=1).mean() / math.sqrt(w.shape[1])).item()
    probe = Probe(model, tok, args.scale, args.slots)
    if args.double:
        # Use the same weights. Keep projections, RMS and attention computations in double.
        model.double()
        probe.projector.double()

        # Qwen3's stock RMSNorm explicitly casts inputs to float32.
        def rms(layer, x):
            return (
                layer.weight
                * x
                * torch.rsqrt(
                    x.square().mean(-1, keepdim=True) + layer.variance_epsilon
                )
            )

        for layer in model.modules():
            if layer.__class__.__name__ == "Qwen3RMSNorm":
                layer.forward = rms.__get__(layer)

    weights = [
        (p, p._version) for p in [*model.parameters(), *probe.projector.parameters()]
    ]
    output = dict(
        slots=args.slots,
        matched=args.match_scale,
        scale=args.scale,
        double=args.double,
        threads=args.threads,
        adapter_params=sum(p.numel() for p in model.parameters() if p.requires_grad),
        projector_params=sum(p.numel() for p in probe.projector.parameters()),
        rows=[],
    )
    for i in pool[: args.count]:
        print("row", i, flush=True)
        row = probe.run(rows[i], args.distill_only)
        output["rows"].append(dict(index=i, **row))
        assert all(p._version == v for p, v in weights)
        output["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    if not all(r["match_pass"] for r in output["rows"]):
        raise SystemExit("Cache mismatch. See recorded errors. No optimizer steps.")
    print("PASS. No optimizer steps.", flush=True)


if __name__ == "__main__":
    main()

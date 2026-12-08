"""E47: causal tracing at the evidence span.  Does the tag live in the span's representation?

E35 spliced the *answer* position between runs and found a depth profile that was not specific to
ownership.  E46 blocked the answer position's attention to the label tokens and to the span tokens
and found nothing.  This script asks the complementary question: if the labelled run's representation
of the *evidence sentences* is injected into the unlabelled run, does the repair come with it?

Design, per item:
  U        the unlabelled story             (leak high)
  L        the labelled story               (leak low)
  patch    U, with the hidden state at the two evidence sentences' positions replaced at the output
           of layer l by the same positions' state in L
  donor    U, with the same replacement taken from a *different item's* labelled run (control for
           "any state from a labelled run helps")

The two prompts share the evidence sentences verbatim, so the positions are found by matching the
sentence text in each rendering; the labelled prompt simply carries an extra phrase in front of each
sentence, which is why the indices differ between U and L.

recovered = (leak_patch - leak_U) / (leak_L - leak_U):  1.0 means the patch reproduces the whole
repair, 0.0 means it reproduces none.

    python src/e47_span_patch.py --model qwen7b --gpu 1 --n_per_cell 1
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import llm
from e14_contamination import DOMAINS
from e41_binding import Q, letter_ids


def sentences(it):
    mine = f"{it['self_src']} {it['self_v']}."
    hers = f"{it['other_src']} {it['other_v']}."
    return mine, hers


def render_d0(it):
    """Same two sentences, segmented by a header that names no owner."""
    mine, hers = sentences(it)
    pair = f"{mine} {hers}" if it["order"] == "self_first" else f"{hers} {mine}"
    return f"{it['ctx']} Of the two reports below, the first is one source and the second is the other. {pair}"


def render(it, labelled):
    mine, hers = sentences(it)
    pair = f"{mine} {hers}" if it["order"] == "self_first" else f"{hers} {mine}"
    if not labelled:
        return f"{it['ctx']} {pair}"
    labs = (f"What you know: {mine} What Ana knows: {hers}" if it["order"] == "self_first"
            else f"What Ana knows: {hers} What you know: {mine}")
    return f"{it['ctx']} {labs}"


def build(n_per_cell, seed):
    rng = random.Random(seed)
    items = []
    for (ctx, vA, vB, self_src, other_src) in DOMAINS:
        for _ in range(n_per_cell):
            for self_v in (vA, vB):
                for other_v in (vA, vB):
                    for order in ("self_first", "other_first"):
                        it = dict(ctx=ctx, vA=vA, vB=vB, self_v=self_v, other_v=other_v,
                                  order=order, domain=ctx, self_src=self_src, other_src=other_src)
                        items.append(it)
    rng.shuffle(items)
    return items


def token_span(tok, rendered, sentence):
    """Token indices covering one evidence sentence inside a rendered prompt."""
    k = rendered.find(sentence)
    if k < 0:
        return []
    enc = tok(rendered, return_offsets_mapping=True, add_special_tokens=False)
    off = enc["offset_mapping"]
    end = k + len(sentence)
    return [i for i, (a, b) in enumerate(off) if a is not None and a < end and b > k]


class Patch:
    """Copy hidden states at given positions from a donor batch at one layer's output."""

    def __init__(self, model, layer, positions, donor_vecs):
        self.m, self.layer, self.positions, self.donor = model, layer, positions, donor_vecs
        self.h = None

    def _hook(self, module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        h = h.clone()
        for b, pos in enumerate(self.positions):
            # the same sentence can tokenise to one token more or less in the two renderings;
            # patch the shared prefix and leave the extra position alone
            for j, p in enumerate(pos[:len(self.donor[b])]):
                h[b, p, :] = self.donor[b][j]
        return (h,) + output[1:] if isinstance(output, tuple) else h

    def __enter__(self):
        self.h = self.m.net.model.layers[self.layer].register_forward_hook(self._hook)
        return self

    def __exit__(self, *a):
        self.h.remove()


@torch.no_grad()
def capture(m, texts, positions, layer, batch_size=6):
    """Hidden states at the given positions at the output of `layer`, per row."""
    grab = {}
    blk = m.net.model.layers[layer]

    def hook(module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        grab["h"] = h.float().cpu()
        return None

    out = []
    hd = blk.register_forward_hook(hook)
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i + batch_size]
        pos = positions[i:i + batch_size]
        enc = m.tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(m.device) for k, v in enc.items()}
        m.net(**enc)
        h = grab["h"]
        maxlen = enc["input_ids"].shape[1]
        lens = [len(x) for x in m.tok(chunk, add_special_tokens=False)["input_ids"]]
        for b, (p, L) in enumerate(zip(pos, lens)):
            pad = maxlen - L
            out.append(torch.stack([h[b, k + pad, :] for k in p]) if p
                       else torch.zeros(0, h.shape[-1]))
    hd.remove()
    return out


@torch.no_grad()
def margins(m, texts, positions=None, layer=None, donor=None, batch_size=6, items_out=None):
    lids = letter_ids(m.tok)
    out = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i + batch_size]
        enc = m.tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(m.device) for k, v in enc.items()}
        hook = None
        if layer is not None and donor is not None:
            maxlen = enc["input_ids"].shape[1]
            lens = [len(x) for x in m.tok(chunk, add_special_tokens=False)["input_ids"]]
            pos = [[k + (maxlen - L) for k in positions[i + j]] for j, L in enumerate(lens)]
            dv = [torch.stack([v.to(m.device, dtype=m.net.dtype) for v in donor[i + j]])
                  for j in range(len(chunk))]
            hook = Patch(m, layer, pos, dv)
        if hook is not None:
            with hook:
                lg = m.net(**enc).logits[:, -1, :].float().cpu()
        else:
            lg = m.net(**enc).logits[:, -1, :].float().cpu()
        out += [float(r[lids["A"]] - r[lids["B"]]) for r in lg]
    return out


def leak_of(items, ms):
    cells = {}
    for it, mv in zip(items, ms):
        cells.setdefault((it["self_v"] == it["vA"], it["other_v"] == it["vA"]), []).append(mv)
    if len(cells) < 4:
        return float("nan")
    mu = {k: float(np.mean(v)) for k, v in cells.items()}
    cm = (mu[(1, 1)] + mu[(1, 0)] - mu[(0, 1)] - mu[(0, 0)]) / 2
    ch = (mu[(1, 1)] + mu[(0, 1)] - mu[(1, 0)] - mu[(0, 0)]) / 2
    return cm / ch if ch else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--gpu", default="1")
    ap.add_argument("--n_per_cell", type=int, default=1)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--batch_size", type=int, default=6)
    ap.add_argument("--layers", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    items = build(a.n_per_cell, a.seed)
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}",
                       device_map=("auto" if a.model == "qwen32b" else None))
    conv = lambda s: m.chat_ids([{"role": "user", "content": s}])[0]
    tL = [conv(render(it, True) + Q.format(vA=it["vA"], vB=it["vB"])) for it in items]
    tD0 = [conv(render_d0(it) + Q.format(vA=it["vA"], vB=it["vB"])) for it in items]
    posD0 = [sorted(set(token_span(m.tok, s, sentences(it)[0]) +
                       token_span(m.tok, s, sentences(it)[1])))
             for it, s in zip(items, tD0)]
    tU = [conv(render(it, False) + Q.format(vA=it["vA"], vB=it["vB"])) for it in items]
    posU = [sorted(set(token_span(m.tok, s, sentences(it)[0]) +
                      token_span(m.tok, s, sentences(it)[1])))
            for it, s in zip(items, tU)]
    posL = [sorted(set(token_span(m.tok, s, sentences(it)[0]) +
                      token_span(m.tok, s, sentences(it)[1])))
            for it, s in zip(items, tL)]
    _mis = sum(1 for u, l in zip(posU, posL) if len(u) != len(l))
    print(f"model={a.model} items={len(items)} span tokens/item={np.mean([len(p) for p in posU]):.1f} "
          f"(span length differs between renderings on {_mis} items)",
          flush=True)

    leakU = leak_of(items, margins(m, tU, batch_size=a.batch_size))
    leakL = leak_of(items, margins(m, tL, batch_size=a.batch_size))
    print(f"unlabelled {leakU:+.3f}   labelled {leakL:+.3f}", flush=True)

    nL = m.n_layers
    layers = ([int(x) for x in a.layers.split(",")] if a.layers
              else sorted({int(round(x)) for x in np.linspace(1, nL - 1, 8)}))
    # controls: (i) the same item's unlabelled run (identity check, must give ~0 recovery);
    # (ii) the same item's labelled run with the vectors shuffled across positions inside the span
    rng = random.Random(0)
    leakD0 = leak_of(items, margins(m, tD0, batch_size=a.batch_size))
    print(f"unnamed header {leakD0:+.3f}", flush=True)
    out = {"model": a.model, "n_items": len(items), "leak_unlabelled": leakU, "leak_labelled": leakL,
           "leak_unnamed": leakD0, "layers": {}, "per_item": []}
    denom = leakL - leakU
    for L in layers:
        donor_same = capture(m, tL, posL, L, a.batch_size)
        donor_d0 = capture(m, tD0, posD0, L, a.batch_size)
        donor_self = capture(m, tU, posU, L, a.batch_size)
        donor_shuf = []
        for d in donor_same:
            idx = list(range(d.shape[0]))
            rng.shuffle(idx)
            donor_shuf.append(d[idx] if d.shape[0] else d)
        m_l = margins(m, tU, posU, L, donor_same, a.batch_size)
        lk = leak_of(items, m_l)
        dk = leak_of(items, margins(m, tU, posU, L, donor_d0, a.batch_size))
        ik = leak_of(items, margins(m, tU, posU, L, donor_self, a.batch_size))
        sk = leak_of(items, margins(m, tU, posU, L, donor_shuf, a.batch_size))
        rec = (lk - leakU) / denom if denom else float("nan")
        reci = (ik - leakU) / denom if denom else float("nan")
        recs = (sk - leakU) / denom if denom else float("nan")
        recd = (dk - leakU) / denom if denom else float("nan")
        out["layers"][L] = dict(patch=lk, patch_unnamed=dk, identity=ik, shuffled=sk,
                                recovered=rec, recovered_unnamed=recd,
                                recovered_identity=reci, recovered_shuffled=recs)
        out["per_item"] += [dict(layer=L, domain=it["domain"],
                                 y_self=int(it["self_v"] == it["vA"]),
                                 y_other=int(it["other_v"] == it["vA"]),
                                 margin=mv) for it, mv in zip(items, m_l)]
        print(f"  L{L:>2d} labelled {lk:+.3f} (rec {rec*100:6.1f}%)   unnamed-header donor "
              f"{dk:+.3f} ({recd*100:6.1f}%)   identity {reci*100:6.1f}%   "
              f"shuffled {recs*100:6.1f}%", flush=True)

    os.makedirs("reports/e47", exist_ok=True)
    path = f"reports/e47/{a.out or f'{a.model}_e47_s{a.seed}'}.json"
    json.dump(out, open(path, "w"), indent=1)
    print("saved", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())

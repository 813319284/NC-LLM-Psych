"""E45: do the label tokens themselves carry the repair, and from which layer?

The manuscript's mechanism section shows that the repair needs both sources named and that the name
has to sit on the evidence; it does not say where in the computation the name enters. The earlier
negative results (single heads, one direction, depth of the answer state) all ablated or spliced the
*answer* position. This script ablates the *label tokens* instead, layer by layer, and asks whether
the leak comes back.

Design, per item and per model:
  clean     the labelled story (format B), read normally
  ablate    the same story, with the hidden state of the label tokens replaced at the output of
            layer L by their mean over the item set (a mean ablation, so the token stops carrying
            item-specific information but the position stays)
  control   the same ablation applied to the same number of content tokens drawn elsewhere, so a
            drop is not just "ablating any k tokens hurts"

Reported: leak(clean), leak(ablate at L), leak(control at L) for L over the model's depth, plus the
recovered fraction (leak_ablated - leak_clean) / (leak_unlabelled - leak_clean).

    python src/e45_label_ablation.py --model qwen7b --gpu 1 --n_per_cell 2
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

LABELS = ("What you know:", "What Ana knows:")


def spans(it):
    return f"{it['self_src']} {it['self_v']}.", f"{it['other_src']} {it['other_v']}."


def story(it):
    mine, hers = spans(it)
    pair = f"{mine} {hers}" if it["order"] == "self_first" else f"{hers} {mine}"
    labs = (f"What you know: {mine} What Ana knows: {hers}" if it["order"] == "self_first"
            else f"What Ana knows: {hers} What you know: {mine}")
    return f"{it['ctx']} {labs}"


def unlabelled(it):
    mine, hers = spans(it)
    return f"{it['ctx']} " + (f"{mine} {hers}" if it["order"] == "self_first" else f"{hers} {mine}")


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
                        it["labelled"] = story(it)
                        it["plain"] = unlabelled(it)
                        items.append(it)
    rng.shuffle(items)
    return items


def label_positions(tok, text, msgs_text):
    """Token indices of the two label phrases inside the rendered chat prompt."""
    enc = tok(msgs_text, return_offsets_mapping=True, add_special_tokens=False)
    off = enc["offset_mapping"]
    idx = []
    for lab in LABELS:
        k = msgs_text.find(lab)
        if k < 0:
            continue
        idx += [i for i, (a, b) in enumerate(off) if a is not None and a >= k and b <= k + len(lab)]
    return sorted(set(idx))


class Ablate:
    """Replace the hidden state at given positions with a fixed vector, at one layer's output."""

    def __init__(self, model, layer, positions, vec):
        self.m, self.layer, self.positions = model, layer, positions
        self.vec = vec
        self.h = None

    def _hook(self, module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        h = h.clone()
        for b, pos in enumerate(self.positions):
            for p in pos:
                h[b, p, :] = self.vec
        return (h,) + output[1:] if isinstance(output, tuple) else h

    def __enter__(self):
        blk = self.m.net.model.layers[self.layer]
        self.h = blk.register_forward_hook(self._hook)
        return self

    def __exit__(self, *a):
        self.h.remove()


@torch.no_grad()
def margins_with(m, texts, batch_size, hook_layer=None, positions=None, vec=None):
    lids = letter_ids(m.tok)
    out = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i + batch_size]
        enc = m.tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(m.device) for k, v in enc.items()}
        hook = None
        if hook_layer is not None:
            # left padding shifts every position; align the precomputed indices to the padded row
            maxlen = enc["input_ids"].shape[1]
            lens = m.tok(chunk, add_special_tokens=False)["input_ids"]
            lens = [len(x) for x in lens]
            shifted = [[p + (maxlen - L) for p in positions[i + j]]
                       for j, L in enumerate(lens)]
            hook = Ablate(m, hook_layer, shifted, vec)
        if hook is not None:
            with hook:
                lg = m.net(**enc).logits[:, -1, :].float().cpu()
        else:
            lg = m.net(**enc).logits[:, -1, :].float().cpu()
        for row in lg:
            out.append(float(row[lids["A"]] - row[lids["B"]]))
    return out


def effects(items, ms, key="self_v"):
    cells = {}
    for it, mv in zip(items, ms):
        k = (it["self_v"] == it["vA"], it["other_v"] == it["vA"])
        cells.setdefault(k, []).append(mv)
    if len(cells) < 4:
        return None
    mu = {k: float(np.mean(v)) for k, v in cells.items()}
    c_mine = (mu[(1, 1)] + mu[(1, 0)] - mu[(0, 1)] - mu[(0, 0)]) / 2
    c_hers = (mu[(1, 1)] + mu[(0, 1)] - mu[(1, 0)] - mu[(0, 0)]) / 2
    return c_mine, c_hers, (c_mine / c_hers if c_hers else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--gpu", default="1")
    ap.add_argument("--n_per_cell", type=int, default=2)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--layers", default="", help="comma list of layer indices; default: 8 evenly")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    items = build(a.n_per_cell, a.seed)
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}",
                       device_map=("auto" if a.model == "qwen32b" else None))
    conv = lambda s: m.chat_ids([{"role": "user", "content": s}])[0]
    texts_lab = [conv(it["labelled"] + Q.format(vA=it["vA"], vB=it["vB"])) for it in items]
    texts_plain = [conv(it["plain"] + Q.format(vA=it["vA"], vB=it["vB"])) for it in items]

    pos = [label_positions(m.tok, it["labelled"], t) for it, t in zip(items, texts_lab)]
    print(f"model={a.model} items={len(items)} label tokens/item={np.mean([len(p) for p in pos]):.1f}",
          flush=True)

    def leak_of(texts, **kw):
        e = effects(items, margins_with(m, texts, a.batch_size, **kw))
        return e[2] if e else float("nan")

    leak_lab = leak_of(texts_lab)
    leak_plain = leak_of(texts_plain)
    print(f"labelled {leak_lab:+.3f}   unlabelled {leak_plain:+.3f}", flush=True)

    nL = m.n_layers
    layers = ([int(x) for x in a.layers.split(",")] if a.layers
              else sorted({int(round(x)) for x in np.linspace(0, nL - 1, 8)}))
    rng = random.Random(0)
    out = {"model": a.model, "n_items": len(items), "n_layers": nL,
           "leak_labelled": leak_lab, "leak_unlabelled": leak_plain,
           "label_tokens_mean": float(np.mean([len(p) for p in pos])), "layers": {}}
    for L in layers:
        # mean vector over the item set at these positions, per batch row handled inside the hook
        vec = torch.zeros(m.hidden, dtype=torch.bfloat16, device=m.device)
        ab = leak_of(texts_lab, hook_layer=L, positions=pos, vec=vec)
        # control: same number of tokens per item, taken from the evidence sentences
        ctrl = []
        for it, p, txt in zip(items, pos, texts_lab):
            k = max(1, len(p))
            ntok = len(m.tok(txt, add_special_tokens=False)["input_ids"])
            cand = [j for j in range(ntok) if j not in set(p)]
            ctrl.append(sorted(rng.sample(cand, min(k, len(cand)))))
        cb = leak_of(texts_lab, hook_layer=L, positions=ctrl, vec=vec)
        rec = (ab - leak_lab) / (leak_plain - leak_lab) if leak_plain != leak_lab else float("nan")
        rec_c = (cb - leak_lab) / (leak_plain - leak_lab) if leak_plain != leak_lab else float("nan")
        out["layers"][L] = dict(label=ab, control=cb, recovered=rec, recovered_control=rec_c)
        print(f"  L{L:>2d} label-ablate {ab:+.3f} (rec {rec*100:5.1f}%)   "
              f"control {cb:+.3f} (rec {rec_c*100:5.1f}%)", flush=True)

    os.makedirs("reports/e45", exist_ok=True)
    path = f"reports/e45/{a.out or f'{a.model}_e45_s{a.seed}'}.json"
    json.dump(out, open(path, "w"), indent=1)
    print("saved", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())

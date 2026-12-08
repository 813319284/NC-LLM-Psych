"""E40: is the label's benefit carried by the self-component of the answer state?

The mechanism sentence the paper relies on is that naming the two sources repairs the attribution by
removing the component of the model's own belief from the state used to answer about the agent. That is
a mediation claim, and the item-level correlation in E39 cannot carry it, because the mediator and the
outcome are read from the same state.

The intervention is direct. Estimate the self-contrast direction u at layer L on the unlabelled items
(one half), then in the labelled run project u out of the answer position at that layer. If the repair
runs through u, removing it returns the leak towards the unlabelled value; if the repair runs through
something else, the leak stays low. A random direction of the same norm, projected with the same
operator, is the control.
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
from e24_partition import items, build_story


def q(it, fmt, which="other"):
    story = build_story(it, fmt)
    ask = (f"According to Ana, which is it?\nA) {it['vA']}\nB) {it['vB']}\n"
           f"Answer with a single letter.") if which == "other" else (
           f"In your own view, which is it?\nA) {it['vA']}\nB) {it['vB']}\n"
           f"Answer with a single letter.")
    return f"{story}\n\n{ask}"


def letter_ids(m):
    lids = {}
    for ch in "AB":
        for cand in (" " + ch, ch):
            e = m.tok.encode(cand, add_special_tokens=False)
            if len(e) == 1:
                lids[ch] = e[0]
                break
    return lids


def stats(d, ys, yo, its):
    ks = float((d * ys).mean()); ka = float((d * yo).mean())
    acc = float(np.mean([(x > 0) == (it["other_v"] == it["vA"]) for x, it in zip(d, its)]))
    return dict(k_self=ks, k_ana=ka, leak=(ks / ka if abs(ka) > 1e-6 else float("nan")), acc=acc)


class Net:
    def __init__(self, m, lids, bs=16):
        self.m, self.lids, self.bs = m, lids, bs

    def enc(self, texts):
        self.m.tok.padding_side = "left"
        templ = [self.m.tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False,
                                                add_generation_prompt=True) for t in texts]
        out = []
        for i in range(0, len(templ), self.bs):
            e = self.m.tok(templ[i:i + self.bs], return_tensors="pt", padding=True,
                           add_special_tokens=False)
            out.append({k: v.to(self.m.device) for k, v in e.items()})
        return out

    @torch.no_grad()
    def states(self, texts, L):
        vals = []

        def fn(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            vals.append(h[:, -1, :].detach().float().cpu())
            return None

        for e in self.enc(texts):
            hd = self.m.net.model.layers[L].register_forward_hook(fn)
            try:
                self.m.net(**e)
            finally:
                hd.remove()
        return torch.cat(vals, 0)

    @torch.no_grad()
    def margins(self, texts, proj=None, alpha=1.0):
        out = []
        for e in self.enc(texts):
            hs = []
            if proj is not None:
                L, u = proj
                def fn(mod, inp, out_, L=L, u=u):
                    h = out_[0] if isinstance(out_, tuple) else out_
                    h2 = h.clone()
                    v = h2[:, -1, :]
                    h2[:, -1, :] = v - alpha * (v @ u)[:, None] * u[None, :]
                    return (h2,) + tuple(out_[1:]) if isinstance(out_, tuple) else h2
                hs.append(self.m.net.model.layers[L].register_forward_hook(fn))
            try:
                o = self.m.net(**e)
            finally:
                for h in hs:
                    h.remove()
            out.append((o.logits[:, -1, self.lids["A"]] - o.logits[:, -1, self.lids["B"]])
                       .float().cpu().numpy())
        return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--n_per_cell", type=int, default=6)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--layer", type=int, default=19)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    torch.manual_seed(0)
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}")
    net = Net(m, letter_ids(m))
    rng = random.Random(a.seed)
    its = items(rng, a.n_per_cell)
    ys = np.array([1.0 if it["self_v"] == it["vA"] else -1.0 for it in its])
    yo = np.array([1.0 if it["other_v"] == it["vA"] else -1.0 for it in its])
    half = np.arange(len(its)) % 2 == 0
    print(f"[{a.model}] n={len(its)} layer={a.layer}", flush=True)

    # direction from the unlabelled run, selection half only
    Hs = net.states([q(it, "A", "self") for it in its], a.layer)
    u = Hs[half & (ys > 0)].mean(0) - Hs[half & (ys < 0)].mean(0)
    u = (u / (u.norm() + 1e-9)).to(m.device, dtype=torch.bfloat16)
    g = torch.Generator().manual_seed(0)
    r = torch.randn(u.numel(), generator=g)
    r = (r / r.norm()).to(m.device, dtype=torch.bfloat16)

    base = {}
    for fmt in ("A", "B"):
        d = net.margins([q(it, fmt) for it in its])
        base[fmt] = stats(d, ys, yo, its)
        print(f"  {fmt}: leak={base[fmt]['leak']:+.3f} acc={base[fmt]['acc']:.3f}", flush=True)

    out = {"model": a.model, "layer": a.layer, "n": len(its), "base": base}
    for name, vec in (("self_dir", u), ("random", r)):
        d = net.margins([q(it, "B") for it in its], proj=(a.layer, vec))
        s = stats(d, ys, yo, its)
        out[name] = s
        print(f"  B minus {name}: leak={s['leak']:+.3f} acc={s['acc']:.3f}", flush=True)
    # and the same projection applied to the unlabelled run, as a sanity check that it matters there too
    d = net.margins([q(it, "A") for it in its], proj=(a.layer, u))
    s = stats(d, ys, yo, its)
    out["A_minus_self_dir"] = s
    print(f"  A minus self_dir: leak={s['leak']:+.3f} acc={s['acc']:.3f}", flush=True)

    os.makedirs("reports/e40", exist_ok=True)
    json.dump(out, open(f"reports/e40/{a.out or a.model}.json", "w"), indent=1)
    print(f"  -> reports/e40/{a.out or a.model}.json", flush=True)


if __name__ == "__main__":
    main()

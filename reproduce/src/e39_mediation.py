"""E39: does the label move the behaviour item by item, through the self-anchor?

The layer analysis in the main text is a group statistic: the self-anchor transfer lambda is computed
over items, for a format at a time. The claim it supports is that the labels reduce the component of
the model's own belief present in the state used to answer about the agent. That claim would be much
stronger if the reduction held item by item: items whose state loses more of the self-component should
be the items whose answer moves more.

Per item i and layer L:
  u_L      the group self-contrast direction at the other-query position (estimated on half the items,
           applied to the other half)
  a_i(L)   the projection of item i's answer-position state onto u_L, i.e. how much of the model's own
           belief that state carries
  d_i      the answer margin, from reports/e24

then, on held-out halves, regress (d_i^B - d_i^A) on (a_i^B - a_i^A) with the sign convention that a
positive coefficient means "less self-anchor, answer moved with the label".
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
from e24_partition import items


def q(it, fmt, which="other"):
    from e24_partition import build_story
    story = build_story(it, fmt)
    ask = (f"According to Ana, which is it?\nA) {it['vA']}\nB) {it['vB']}\n"
           f"Answer with a single letter.") if which == "other" else (
           f"In your own view, which is it?\nA) {it['vA']}\nB) {it['vB']}\n"
           f"Answer with a single letter.")
    return f"{story}\n\n{ask}"


class Net:
    def __init__(self, m, bs=16):
        self.m, self.bs = m, bs
        self.L = m.n_layers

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
    def states(self, texts, layers):
        acc = {L: [] for L in layers}
        for e in self.enc(texts):
            hs = []
            for L in layers:
                def fn(mod, inp, out, L=L):
                    h = out[0] if isinstance(out, tuple) else out
                    acc[L].append(h[:, -1, :].detach().float().cpu())
                    return None
                hs.append(self.m.net.model.layers[L].register_forward_hook(fn))
            try:
                self.m.net(**e)
            finally:
                for h in hs:
                    h.remove()
        return {L: torch.cat(acc[L], 0) for L in layers}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--n_per_cell", type=int, default=6)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--layers", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}")
    net = Net(m)
    layers = ([int(x) for x in a.layers.split(",")] if a.layers
              else [int(round(f * (net.L - 1))) for f in (0.5, 0.7, 0.85, 1.0)] + [net.L - 1])
    layers = sorted(set(layers))
    print(f"[{a.model}] L={net.L} layers={layers}", flush=True)

    rng = random.Random(a.seed)
    its = items(rng, a.n_per_cell)
    ys = np.array([1.0 if it["self_v"] == it["vA"] else -1.0 for it in its])
    yo = np.array([1.0 if it["other_v"] == it["vA"] else -1.0 for it in its])

    m24 = json.load(open(f"reports/e24/{a.model}.json"))
    res = {"model": a.model, "L": net.L, "layers": layers, "n": len(its), "per_layer": {}}

    for fmt in ("A", "B"):
        text_o = [q(it, fmt, "other") for it in its]
        text_s = [q(it, fmt, "self") for it in its]
        res[fmt] = {"H_other": net.states(text_o, layers), "H_self": net.states(text_s, layers)}

    d = {"A": np.array(m24["A"], float), "B": np.array(m24["B"], float)}
    assert len(d["A"]) == len(its), (len(d["A"]), len(its))

    half = np.arange(len(its)) % 2 == 0           # estimate the direction on one half
    for L in layers:
        # group self-contrast direction, estimated on the selection half only
        Hs = res["A"]["H_self"][L]
        u = (Hs[half & (ys > 0)].mean(0) - Hs[half & (ys < 0)].mean(0))
        u = u / (u.norm() + 1e-9)
        aA = (res["A"]["H_other"][L] @ u).numpy()
        aB = (res["B"]["H_other"][L] @ u).numpy()
        da = aB - aA
        dd = d["B"] - d["A"]
        # the label reduces the self-anchor and moves the answer away from own evidence: both negative
        # for items whose own evidence is A. Use the signed product to test the mediation direction.
        te = ~half
        r = float(np.corrcoef(da[te], dd[te])[0, 1])
        slope = float(np.polyfit(da[te], dd[te], 1)[0])
        res["per_layer"][L] = dict(r=r, slope=slope,
                                   mean_da=float(da.mean()), mean_dd=float(dd.mean()),
                                   n_test=int(te.sum()))
        print(f"  L{L:2d}: corr(Δanchor, Δmargin)={r:+.3f} slope={slope:+.3f} "
              f"mean Δanchor={da.mean():+.2f} mean Δmargin={dd.mean():+.2f}", flush=True)

    os.makedirs("reports/e39", exist_ok=True)
    slim = {"model": res["model"], "L": res["L"], "layers": res["layers"], "n": res["n"],
            "per_layer": res["per_layer"]}                    # the hidden states are not needed downstream
    json.dump(slim, open(f"reports/e39/{a.out or a.model}.json", "w"), indent=1)
    print(f"  -> reports/e39/{a.out or a.model}.json", flush=True)


if __name__ == "__main__":
    main()

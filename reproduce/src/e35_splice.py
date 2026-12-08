"""E35: at which layer does the ownership label enter the answer?

A constant difference direction added to every item does not reproduce the repair (E32), which says
the repair is conditional on the item: the label has to route *this* item's evidence, not shift a
bias.  The standard causal test for that is activation patching, item by item.

For every layer L the answer-position residual of the labelled run (format B) is spliced into the
unlabelled run (format A), and the fraction of the repair that the splice reproduces is measured:

    rho_L = (leak_A - leak_patched(L)) / (leak_A - leak_B)

Patching at the last layer is uninformative by construction; the informative quantity is how early
the splice already suffices, which is where the label information has been committed to the state
that produces the answer.  The reverse splice (A into B) should undo the repair, and the
self-anchor transfer lambda of the spliced state is reported alongside, so that the behavioural
effect and the representational one are read at the same site.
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


def text_of(it, fmt, q="other"):
    story = build_story(it, fmt)
    ask = (f"According to Ana, which is it?\nA) {it['vA']}\nB) {it['vB']}\n"
           f"Answer with a single letter.") if q == "other" else (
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
    ks = float((d * ys).mean())
    ka = float((d * yo).mean())
    acc = float(np.mean([(x > 0) == (it["other_v"] == it["vA"]) for x, it in zip(d, its)]))
    return dict(k_self=ks, k_ana=ka, leak=(ks / ka if abs(ka) > 1e-6 else float("nan")), acc=acc)


class Net:
    def __init__(self, m, lids, bs=16):
        self.m, self.lids, self.bs = m, lids, bs
        self.L = m.n_layers
        self.blocks = [m.net.model.layers[i] for i in range(self.L)]
        self._cache = {}

    def enc(self, texts, suffix=""):
        key = hash((tuple(texts), suffix))
        if key in self._cache:
            return self._cache[key]
        self.m.tok.padding_side = "left"
        templ = [self.m.tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False,
                                                add_generation_prompt=True) + suffix for t in texts]
        bs = []
        for i in range(0, len(templ), self.bs):
            e = self.m.tok(templ[i:i + self.bs], return_tensors="pt", padding=True,
                           add_special_tokens=False)
            bs.append({k: v.to(self.m.device) for k, v in e.items()})
        self._cache[key] = bs
        return bs

    @torch.no_grad()
    def last_hidden(self, texts, L, suffix=""):
        vals = []

        def cap(module, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            vals.append(h[:, -1, :].detach().float().cpu())
            return None

        for e in self.enc(texts, suffix):
            hd = self.blocks[L].register_forward_hook(cap)
            try:
                self.m.net(**e)
            finally:
                hd.remove()
        return torch.cat(vals, 0)

    @torch.no_grad()
    def margins(self, texts, hooks=(), suffix=""):
        out = []
        for e in self.enc(texts, suffix):
            hs = []
            for hk in hooks:
                if len(hk) == 3:
                    mod, fn, kind = hk
                    hs.append(mod.register_forward_hook(fn) if kind == "post"
                              else mod.register_forward_pre_hook(fn))
                else:
                    mod, fn = hk
                    hs.append(mod.register_forward_pre_hook(fn))
            try:
                o = self.m.net(**e)
            finally:
                for h in hs:
                    h.remove()
            out.append((o.logits[:, -1, self.lids["A"]] - o.logits[:, -1, self.lids["B"]])
                       .float().cpu().numpy())
        return np.concatenate(out)

    def splice(self, L, donor):
        """Replace the answer-position residual after block L with the donor's, per batch row."""
        state = {"i": 0}

        def fn(module, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            i0 = state["i"]
            n = h.shape[0]
            d = donor[i0:i0 + n].to(device=h.device, dtype=h.dtype)
            h2 = h.clone()
            h2[:, -1, :] = d
            state["i"] += n
            return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2

        return (self.blocks[L], fn, "post")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--n_per_cell", type=int, default=4)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    torch.manual_seed(0)
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}")
    lids = letter_ids(m)
    net = Net(m, lids, a.batch_size)
    print(f"[{a.model}] L={net.L}", flush=True)

    rng = random.Random(a.seed)
    its = items(rng, a.n_per_cell)
    sel = [it for i, it in enumerate(its) if i % 2 == 0]
    tst = [it for i, it in enumerate(its) if i % 2 == 1]
    ys_t = np.array([1.0 if it["self_v"] == it["vA"] else -1.0 for it in tst])
    yo_t = np.array([1.0 if it["other_v"] == it["vA"] else -1.0 for it in tst])
    ys_s = np.array([1.0 if it["self_v"] == it["vA"] else -1.0 for it in sel])
    print(f"  items {len(its)} sel {len(sel)} test {len(tst)}", flush=True)

    tA = [text_of(it, "A") for it in tst]
    tB = [text_of(it, "B") for it in tst]
    sA = [text_of(it, "A") for it in sel]
    sB = [text_of(it, "B") for it in sel]

    baseA = stats(net.margins(tA), ys_t, yo_t, tst)
    baseB = stats(net.margins(tB), ys_t, yo_t, tst)
    print(f"  A leak={baseA['leak']:+.3f} acc={baseA['acc']:.3f} | "
          f"B leak={baseB['leak']:+.3f} acc={baseB['acc']:.3f}", flush=True)
    gap = baseA["leak"] - baseB["leak"]

    # donor states
    HsB = [net.last_hidden(tB, L) for L in range(net.L)]   # same items as the target
    HsA = [net.last_hidden(tA, L) for L in range(net.L)]

    fwd, rev = [], []
    for L in range(net.L):
        d = net.margins(tA, [net.splice(L, HsB[L])])
        s = stats(d, ys_t, yo_t, tst)
        fwd.append(dict(layer=L, leak=s["leak"], acc=s["acc"],
                        rho=(baseA["leak"] - s["leak"]) / gap if abs(gap) > 1e-9 else float("nan")))
        d = net.margins(tB, [net.splice(L, HsA[L])])
        s = stats(d, ys_t, yo_t, tst)
        rev.append(dict(layer=L, leak=s["leak"], acc=s["acc"],
                        rho=(s["leak"] - baseB["leak"]) / gap if abs(gap) > 1e-9 else float("nan")))
        print(f"  patch L{L:2d}: A->B rho={fwd[-1]['rho']:+.3f} (leak {fwd[-1]['leak']:+.3f}) | "
              f"B->A rho={rev[-1]['rho']:+.3f} (leak {rev[-1]['leak']:+.3f})", flush=True)

    # lambda profile of B and of the spliced A (donor = B) at the best-forward layer
    best = max(fwd, key=lambda r: r["rho"]) if gap > 0 else min(fwd, key=lambda r: r["rho"])
    Lb = best["layer"]

    def lam(fmt, L, donor=None):
        o = [text_of(it, fmt, "other") for it in tst]
        s = [text_of(it, fmt, "self") for it in tst]
        Ho = net.last_hidden(o, L) if donor is None else donor
        Hs = net.last_hidden(s, L)
        do = (Ho[ys_t > 0].mean(0) - Ho[ys_t < 0].mean(0))
        ds = (Hs[ys_t > 0].mean(0) - Hs[ys_t < 0].mean(0))
        return float(do @ ds / (ds @ ds + 1e-9))

    lamB, lamA = lam("B", Lb), lam("A", Lb)
    lam_spliced = lam("A", Lb, donor=HsB[Lb])
    print(f"  lambda at L{Lb}: A={lamA:+.3f} B={lamB:+.3f} spliced={lam_spliced:+.3f}", flush=True)

    os.makedirs("reports/e35", exist_ok=True)
    tag = a.out or a.model
    json.dump(dict(model=a.model, n_items=len(its), n_sel=len(sel), n_test=len(tst),
                   baseA=baseA, baseB=baseB, forward=fwd, reverse=rev,
                   best_layer=Lb, lambda_=dict(A=lamA, B=lamB, spliced=lam_spliced),
                   args=vars(a)),
              open(f"reports/e35/{tag}.json", "w"), indent=1)
    print(f"  -> reports/e35/{tag}.json", flush=True)


if __name__ == "__main__":
    main()

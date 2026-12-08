"""E31c: matched control for the joint head injection.

E31 reports that adding the twelve most effective head differences jointly to the unlabelled items
recovers 15% of the repair.  A reviewer will ask what twelve arbitrary heads recover.  This script
runs the same joint injection for the twelve most effective heads and for the twelve least effective
ones, on the same items, with the same norm per head.
"""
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
from e32_direction import text_of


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
        cfg = m.net.config
        self.L, self.H = m.n_layers, cfg.num_attention_heads
        self.hd = m.hidden // self.H
        self.blocks = [m.net.model.layers[i].self_attn.o_proj for i in range(self.L)]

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
    def margins(self, texts, hooks=()):
        out = []
        for e in self.enc(texts):
            hs = [mod.register_forward_pre_hook(fn) for mod, fn in hooks]
            try:
                o = self.m.net(**e)
            finally:
                for h in hs:
                    h.remove()
            out.append((o.logits[:, -1, self.lids["A"]] - o.logits[:, -1, self.lids["B"]])
                       .float().cpu().numpy())
        return np.concatenate(out)

    @torch.no_grad()
    def head_out(self, texts, L, h):
        lo, hi = h * self.hd, (h + 1) * self.hd
        vals = []

        def cap(module, args):
            vals.append(args[0][:, -1, lo:hi].detach().float().cpu())
            return None

        for e in self.enc(texts):
            hd = self.blocks[L].register_forward_pre_hook(cap)
            try:
                self.m.net(**e)
            finally:
                hd.remove()
        return torch.cat(vals, 0)

    def inject(self, L, h, vec, alpha=1.0):
        lo, hi = h * self.hd, (h + 1) * self.hd

        def fn(module, args):
            x = args[0].clone()
            x[:, -1, lo:hi] = x[:, -1, lo:hi] + alpha * vec.to(device=x.device, dtype=x.dtype)
            return (x,) + tuple(args[1:])

        return (self.blocks[L], fn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--sweep", default="reports/e31/qwen7b.json")
    ap.add_argument("--topk", type=int, default=12)
    ap.add_argument("--n_per_cell", type=int, default=3)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    torch.manual_seed(0)
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}")
    net = Net(m, letter_ids(m))
    print(f"[{a.model}] L={net.L} H={net.H}", flush=True)

    sweep = sorted(json.load(open(a.sweep))["sweep"], key=lambda r: -r["d_leak"])
    sets = {"top": [(r["layer"], r["head"]) for r in sweep[:a.topk]],
            "bottom": [(r["layer"], r["head"]) for r in sweep[-a.topk:]]}
    print(f"  top {sets['top'][:3]} bottom {sets['bottom'][:3]}", flush=True)

    rng = random.Random(a.seed)
    its = items(rng, a.n_per_cell)
    sel = [it for i, it in enumerate(its) if i % 2 == 0]
    tst = [it for i, it in enumerate(its) if i % 2 == 1]
    ys = np.array([1.0 if it["self_v"] == it["vA"] else -1.0 for it in tst])
    yo = np.array([1.0 if it["other_v"] == it["vA"] else -1.0 for it in tst])
    tA = [text_of(it, "A") for it in tst]
    base = stats(net.margins(tA), ys, yo, tst)
    print(f"  base A leak {base['leak']:+.3f} acc {base['acc']:.3f}", flush=True)

    sA = [text_of(it, "A") for it in sel]
    sB = [text_of(it, "B") for it in sel]
    res = {"base": base, "sets": {}}
    for name, heads in sets.items():
        vecs = []
        for (L, h) in heads:
            v = net.head_out(sB, L, h).mean(0) - net.head_out(sA, L, h).mean(0)
            vecs.append((L, h, v))
        for alpha in (0.5, 1.0):
            d = net.margins(tA, [net.inject(L, h, v, alpha) for L, h, v in vecs])
            s = stats(d, ys, yo, tst)
            res["sets"][f"{name}_{alpha}"] = dict(leak=s["leak"], acc=s["acc"],
                                                  d_leak=s["leak"] - base["leak"])
            print(f"  {name} alpha={alpha}: leak={s['leak']:+.3f} acc={s['acc']:.3f} "
                  f"(d={s['leak'] - base['leak']:+.3f})", flush=True)

    os.makedirs("reports/e31c", exist_ok=True)
    json.dump(res, open(f"reports/e31c/{a.out or a.model}.json", "w"), indent=1)
    print(f"  -> reports/e31c/{a.out or a.model}.json")


if __name__ == "__main__":
    main()

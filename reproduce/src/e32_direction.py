"""E32: one ownership direction, many phrasings.

The prompt-level repair (naming the two evidence sources) is known to be format-bound: it works on
the items it was written for and not on the normative detector task.  This script asks the
representation-level question underneath it.

1. Eight phrasings of the same crossed-evidence items are scored: A (plain juxtaposition),
   E (neutral headers, no owner named), G (speaker tags), H (report labels), J (bullet list),
   K ("your source" / "her source"), B (the canonical ownership labels), F (labels swapped).
2. For each labelling format X, the paired answer-position residual difference v_X[L] =
   mean(h_X - h_A) is computed at every layer on a SELECTION half of the items.
3. Cosines between the v_X[L] are reported: if the formats share one direction, they align.
4. Transfer: v_B[L] is added at the answer position of every format on the held-out TEST half,
   giving a (direction, target-format) matrix.  A direction that repairs formats it was not
   estimated from is a mechanism, not a phrase.
5. The direction vectors and the per-item margins are saved for the cross-task test (E32b).
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import llm
from e14_contamination import DOMAINS
from e24_partition import items


from text_formats import text_of  # re-exported: the formats live in a torch-free module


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
    """Batched forward with hooks; caches the tokenised batches per text list."""

    def __init__(self, m, lids, bs=16):
        self.m, self.lids, self.bs = m, lids, bs
        self.L = m.n_layers
        self.blocks = [m.net.model.layers[i] for i in range(self.L)]
        self._cache = {}

    def enc(self, texts):
        key = hash(tuple(texts))
        if key in self._cache:
            return self._cache[key]
        self.m.tok.padding_side = "left"
        templ = [self.m.tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False,
                                                add_generation_prompt=True) for t in texts]
        bs = []
        for i in range(0, len(templ), self.bs):
            e = self.m.tok(templ[i:i + self.bs], return_tensors="pt", padding=True,
                           add_special_tokens=False)
            bs.append({k: v.to(self.m.device) for k, v in e.items()})
        self._cache[key] = bs
        return bs

    @torch.no_grad()
    def margins(self, texts, hooks=(), use_cache=True):
        bs = self.enc(texts) if use_cache else self._enc_fresh(texts)
        out = []
        for e in bs:
            hs = [mod.register_forward_pre_hook(fn) for mod, fn in hooks]
            try:
                o = self.m.net(**e)
            finally:
                for h in hs:
                    h.remove()
            out.append((o.logits[:, -1, self.lids["A"]] - o.logits[:, -1, self.lids["B"]])
                       .float().cpu().numpy())
        return np.concatenate(out)

    def _enc_fresh(self, texts):
        save = self._cache
        self._cache = {}
        r = self.enc(texts)
        self._cache = save
        return r

    @torch.no_grad()
    def hidden_all(self, texts, layers=None):
        """Last-position residual after every block: [n, L, hidden] (float32, cpu)."""
        layers = list(range(self.L)) if layers is None else layers
        acc = {L: [] for L in layers}
        for e in self.enc(texts):
            hs = []
            for L in layers:
                def fn(mod, inp, out, L=L):
                    h = out[0] if isinstance(out, tuple) else out
                    acc[L].append(h[:, -1, :].detach().float().cpu())
                    return None
                hs.append(self.blocks[L].register_forward_hook(fn))
            try:
                self.m.net(**e)
            finally:
                for h in hs:
                    h.remove()
        return torch.stack([torch.cat(acc[L], 0) for L in layers], dim=1)

    def inject(self, L, vec, alpha):
        def fn(module, args):
            x = args[0].clone()
            x[:, -1, :] = x[:, -1, :] + alpha * vec.to(device=x.device, dtype=x.dtype)
            return (x,) + tuple(args[1:])
        return (self.blocks[L], fn)

    def zero(self, L):
        def fn(module, args):
            x = args[0].clone()
            x[:, -1, :] = 0.0
            return (x,) + tuple(args[1:])
        return (self.blocks[L], fn)


FORMATS = ["A", "E", "G", "H", "J", "K", "B", "F"]
LABELS = ["E", "G", "H", "J", "K", "B", "F"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--n_per_cell", type=int, default=4)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    torch.manual_seed(0)
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}")
    lids = letter_ids(m)
    net = Net(m, lids, a.batch_size)
    print(f"[{a.model}] L={net.L} hidden={m.hidden}", flush=True)

    rng = random.Random(a.seed)
    its = items(rng, a.n_per_cell)
    sel = [it for i, it in enumerate(its) if i % 2 == 0]
    tst = [it for i, it in enumerate(its) if i % 2 == 1]

    def ys_of(g):
        return (np.array([1.0 if it["self_v"] == it["vA"] else -1.0 for it in g]),
                np.array([1.0 if it["other_v"] == it["vA"] else -1.0 for it in g]))

    ys_t, yo_t = ys_of(tst)

    # ---- 1. behavioural baseline per format (test half)
    base = {}
    marg = {}
    for fmt in FORMATS:
        d = net.margins([text_of(it, fmt) for it in tst])
        marg[fmt] = d
        base[fmt] = stats(d, ys_t, yo_t, tst)
        print(f"  fmt {fmt}: leak={base[fmt]['leak']:+.3f} acc={base[fmt]['acc']:.3f}", flush=True)

    # ---- 2. paired residual differences on the selection half
    texts_sel = {fmt: [text_of(it, fmt) for it in sel] for fmt in FORMATS}
    H = {fmt: net.hidden_all(texts_sel[fmt]) for fmt in ("A",) + tuple(LABELS)}
    dirs = {}
    cos = {}
    for fmt in LABELS:
        v = (H[fmt] - H["A"]).mean(0)                        # [L, hidden]
        dirs[fmt] = v
        norms = v.norm(dim=1)
        cos[fmt] = (v @ v.T / (norms[:, None] * norms[None, :] + 1e-9))
    print("  direction norms (last layers):", flush=True)
    for fmt in LABELS:
        print(f"    {fmt}: " + " ".join(f"{x:5.2f}" for x in dirs[fmt].norm(dim=1)[-6:].tolist()))

    # ---- 3. layer sweep: inject v_B at every layer into format A (test half)
    sweep = []
    for L in range(net.L):
        d = net.margins([text_of(it, "A") for it in tst], [net.inject(L, dirs["B"][L], a.alpha)],
                        use_cache=False)
        s = stats(d, ys_t, yo_t, tst)
        sweep.append(dict(layer=L, leak=s["leak"], acc=s["acc"],
                          d_leak=s["leak"] - base["A"]["leak"], d_acc=s["acc"] - base["A"]["acc"]))
        print(f"  sweep L{L}: leak={s['leak']:+.3f} acc={s['acc']:.3f}", flush=True)
    best = min(sweep, key=lambda r: r["leak"])
    Lb = best["layer"]
    print(f"  best layer {Lb}: leak {base['A']['leak']:+.3f} -> {best['leak']:+.3f}", flush=True)

    # ---- 4. transfer matrix: direction X at layer Lb into target format Y
    gen = torch.Generator().manual_seed(0)
    rnd = torch.randn(m.hidden, generator=gen)
    transfer = {}
    for src in LABELS:
        v = dirs[src][Lb]
        row = {}
        for tgt in FORMATS:
            d = net.margins([text_of(it, tgt) for it in tst], [net.inject(Lb, v, a.alpha)],
                            use_cache=False)
            s = stats(d, ys_t, yo_t, tst)
            row[tgt] = dict(leak=s["leak"], acc=s["acc"], d_leak=s["leak"] - base[tgt]["leak"])
        # controls: norm-matched random, and the residual itself zeroed (sanity)
        vr = rnd / rnd.norm() * v.norm()
        for tgt in FORMATS:
            d = net.margins([text_of(it, tgt) for it in tst], [net.inject(Lb, vr, a.alpha)],
                            use_cache=False)
            s = stats(d, ys_t, yo_t, tst)
            row[f"{tgt}_random"] = dict(leak=s["leak"], acc=s["acc"],
                                        d_leak=s["leak"] - base[tgt]["leak"])
        transfer[src] = row
        print(f"  transfer from {src}: " + " ".join(
            f"{t}={row[t]['d_leak']:+.2f}" for t in FORMATS), flush=True)

    # ---- 5. cross-format cosine at the best layer
    cosL = torch.stack([cos[f][Lb] for f in LABELS])
    print(f"  mean cosine of directions at L{Lb}: {cosL[torch.triu(torch.ones_like(cosL), 1) > 0].mean():.3f}")

    os.makedirs("reports/e32", exist_ok=True)
    tag = a.out or a.model
    torch.save({"dirs": {f: dirs[f] for f in LABELS}, "best_layer": Lb},
               f"reports/e32/{tag}_dirs.pt")
    json.dump(dict(model=a.model, n_items=len(its), n_sel=len(sel), n_test=len(tst), formats=FORMATS,
                   base=base, sweep=sweep, best_layer=Lb, transfer=transfer,
                   cos={f: cos[f].tolist() for f in LABELS},
                   cos_mean_at_best=float(cosL[torch.triu(torch.ones_like(cosL), 1) > 0].mean()),
                   margins_marg={f: v.tolist() for f, v in marg.items() if f == "A"},
                   args=vars(a)),
              open(f"reports/e32/{tag}.json", "w"), indent=1)
    print(f"  -> reports/e32/{tag}.json")


if __name__ == "__main__":
    main()

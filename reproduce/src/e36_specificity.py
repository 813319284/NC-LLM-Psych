"""E36: is the depth at which the repair is committed specific to the ownership contrast?

E35 splices the answer-position state of the labelled run into the unlabelled run and finds that the
splice starts to matter at about 60-70% of depth.  The obvious confound is that any contrast between
two prompts is finalised at roughly the same depth, so the depth profile would then say nothing
about ownership.

This script splices three contrasts through the identical machinery, item by item, and compares the
depth profiles:

  ownership : the same item, with and without the two ownership labels            (A -> B)
  agent     : two items that differ only in Ana's own evidence                    (other_v A vs B)
  self      : two items that differ only in the model's own evidence              (self_v A vs B)

For each contrast the splice reproduces a fraction of the item's donor-induced margin difference;

    rho_L = <m_patch - m_base, m_donor - m_base> / <m_donor - m_base, m_donor - m_base>

averaged over items, in [0, 1] when the splice moves the answer towards the donor.  If the ownership
contrast is committed at a different depth than the other two, the depth localisation is about the
label and not about where answers in general are formatted.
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


class Net:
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
    def last_hidden(self, texts, L):
        vals = []

        def cap(module, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            vals.append(h[:, -1, :].detach().float().cpu())
            return None

        for e in self.enc(texts):
            hd = self.blocks[L].register_forward_hook(cap)
            try:
                self.m.net(**e)
            finally:
                hd.remove()
        return torch.cat(vals, 0)

    @torch.no_grad()
    def margins(self, texts, donor=None, L=None):
        out, state = [], {"i": 0}
        for e in self.enc(texts):
            hs = []
            if donor is not None:
                def fn(module, inp, out_, state=state, donor=donor, L=L):
                    h = out_[0] if isinstance(out_, tuple) else out_
                    i0 = state["i"]
                    n = h.shape[0]
                    d = donor[state["perm"][i0:i0 + n]].to(device=h.device, dtype=h.dtype)
                    h2 = h.clone()
                    h2[:, -1, :] = d
                    state["i"] += n
                    return (h2,) + tuple(out_[1:]) if isinstance(out_, tuple) else h2
                hs.append(self.blocks[L].register_forward_hook(fn))
                state["perm"] = torch.as_tensor(donor_perm, dtype=torch.long)
            try:
                o = self.m.net(**e)
            finally:
                for h in hs:
                    h.remove()
            out.append((o.logits[:, -1, self.lids["A"]] - o.logits[:, -1, self.lids["B"]])
                       .float().cpu().numpy())
        return np.concatenate(out)


donor_perm = None


def pairs_for(its, key):
    """For each item, the index of the item that differs only in `key`"""
    idx = {}
    for i, it in enumerate(its):
        k = tuple((kk, it[kk]) for kk in ("ctx", "vA", "vB", "self_v", "other_v") if kk != key)
        idx.setdefault(k, []).append(i)
    perm = list(range(len(its)))
    for k, g in idx.items():
        by_val = {}
        for i in g:
            by_val.setdefault(its[i][key], []).append(i)
        vals = list(by_val)
        if len(vals) != 2:
            continue
        for x, y in zip(by_val[vals[0]], by_val[vals[1]]):
            perm[x], perm[y] = y, x
    return perm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--n_per_cell", type=int, default=4)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    global donor_perm
    torch.manual_seed(0)
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}",
                       device_map=("auto" if a.model == "qwen32b" else None))
    lids = letter_ids(m)
    net = Net(m, lids, a.batch_size)
    print(f"[{a.model}] L={net.L}", flush=True)

    rng = random.Random(a.seed)
    allit = items(rng, a.n_per_cell)
    tst = [it for i, it in enumerate(allit) if i % 2 == 1]
    # drop items whose partner is missing so every permutation is a real partner swap
    for key in ("other_v", "self_v"):
        perm = pairs_for(tst, key)
        keep = [i for i in range(len(tst)) if perm[i] != i]
        print(f"  {key}: {len(keep)} paired items of {len(tst)}", flush=True)

    txtA = [text_of(it, "A") for it in tst]
    txtB = [text_of(it, "B") for it in tst]

    results = {}
    for key in ("other_v", "self_v"):
        perm = pairs_for(tst, key)
        keep = [i for i in range(len(tst)) if perm[i] != i]
        sub = [tst[i] for i in keep]
        subperm = [keep.index(perm[i]) for i in keep]
        subA = [text_of(it, "A") for it in sub]
        base = net.margins(subA)
        donor_marg = base[subperm]
        gap = donor_marg - base
        rows = []
        for L in range(net.L):
            H = net.last_hidden(subA, L)
            donor_perm = torch.as_tensor(subperm)
            # same-list splice: replace row k with the partner row
            patched = net.margins(subA, donor=H, L=L)
            rho = float(np.dot(patched - base, gap) / (np.dot(gap, gap) + 1e-9))
            rows.append(dict(layer=L, rho=rho))
            if L % 4 == 0 or L == net.L - 1:
                print(f"  [{key}] L{L:2d} rho={rho:+.3f}", flush=True)
        results[key] = rows

    # ownership contrast, same machinery: donor is format B of the same item
    base = net.margins(txtA)
    donor_marg = net.margins(txtB)
    gap = donor_marg - base
    rows = []
    for L in range(net.L):
        H = net.last_hidden(txtB, L)
        donor_perm = torch.arange(len(tst))
        patched = net.margins(txtA, donor=H, L=L)
        rho = float(np.dot(patched - base, gap) / (np.dot(gap, gap) + 1e-9))
        rows.append(dict(layer=L, rho=rho))
        if L % 4 == 0 or L == net.L - 1:
            print(f"  [ownership] L{L:2d} rho={rho:+.3f}", flush=True)
    results["ownership"] = rows

    def onset(rows, thr=0.5):
        for r in rows:
            if r["rho"] >= thr:
                return r["layer"]
        return None

    summ = {k: dict(onset50=onset(v), max_rho=max(r["rho"] for r in v),
                    first_positive=next((r["layer"] for r in v if r["rho"] > 0.05), None))
            for k, v in results.items()}
    print(f"  summary: {summ}", flush=True)

    os.makedirs("reports/e36", exist_ok=True)
    tag = a.out or a.model
    json.dump(dict(model=a.model, L=net.L, results=results, summary=summ, args=vars(a)),
              open(f"reports/e36/{tag}.json", "w"), indent=1)
    print(f"  -> reports/e36/{tag}.json", flush=True)


if __name__ == "__main__":
    main()

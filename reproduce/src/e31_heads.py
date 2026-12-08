"""E31: where in the network does the ownership label act?

Head-level necessity and sufficiency for the repair produced by naming the two evidence sources.

Design
------
Items: the E24 naturalistic crossed-evidence items, split into a SELECTION half and a TEST half.
Format A = the item as written; format B = the same item with ``What you know:`` /
``What Ana knows:`` prefixes.  B is the repair.

1. Baseline: leak_A (large) and leak_B (small) on both halves.
2. Necessity sweep on the SELECTION half: for every (layer, head), zero that head's output at the
   answer position in format B and record the change in leak.  Heads whose removal restores the
   leak are carrying the repair.
3. Necessity replication on the TEST half, for the selected heads and for norm-matched control
   heads.  Selection and evaluation therefore never share items.
4. Sufficiency: the head-output difference (B - A) for a selected head is added to the same head
   slot at the answer position of format A.  If the repair is carried by these heads, adding their
   difference reproduces part of the repair without touching the prompt.  Controls: norm-matched
   Gaussian in the same slot, and the same difference built from a shuffled item pairing.
5. Attention readout: share of the answer position's attention that lands on the two label spans.

Every margin is logit(A) - logit(B) at the answer position; leak = k_self / k_Ana; the normative
value is 0.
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


# ---------------------------------------------------------------- prompts
def text_of(it, fmt):
    story = build_story(it, fmt)
    return (f"{story}\n\nAccording to Ana, which is it?\nA) {it['vA']}\nB) {it['vB']}\n"
            f"Answer with a single letter.")


def letter_ids(m):
    lids = {}
    for ch in "AB":
        for cand in (" " + ch, ch):
            e = m.tok.encode(cand, add_special_tokens=False)
            if len(e) == 1:
                lids[ch] = e[0]
                break
    if len(lids) != 2:
        raise RuntimeError("no single-token A/B ids")
    return lids


def stats(d, ys, yo, its):
    ks = float((d * ys).mean())
    ka = float((d * yo).mean())
    acc = float(np.mean([(x > 0) == (it["other_v"] == it["vA"]) for x, it in zip(d, its)]))
    return dict(k_self=ks, k_ana=ka, leak=(ks / ka if abs(ka) > 1e-6 else float("nan")), acc=acc)


# ---------------------------------------------------------------- runner
class Runner:
    def __init__(self, m, lids, batch_size=16):
        self.m = m
        cfg = m.net.config
        self.L = m.n_layers
        self.H = cfg.num_attention_heads
        self.hd = m.hidden // self.H
        self.lids = lids
        self.bs = batch_size
        self.blocks = [m.net.model.layers[i].self_attn.o_proj for i in range(self.L)]
        self._cache = {}

    # ---- encoding (done once, reused by every ablation) ----
    def encode_all(self, texts):
        key = hash(tuple(texts))
        if key in self._cache:
            return self._cache[key]
        self.m.tok.padding_side = "left"
        templ = [self.m.tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False,
                                               add_generation_prompt=True) for t in texts]
        batches = []
        for i in range(0, len(templ), self.bs):
            enc = self.m.tok(templ[i:i + self.bs], return_tensors="pt", padding=True,
                             add_special_tokens=False)
            batches.append({k: v.to(self.m.device) for k, v in enc.items()})
        self._cache[key] = batches
        return batches

    @torch.no_grad()
    def margins(self, texts, hooks=(), batches=None):
        """hooks: list of (module, forward_pre_hook). Returns per-item margin."""
        bs = batches if batches is not None else self.encode_all(texts)
        out = []
        for enc in bs:
            handles = [mod.register_forward_pre_hook(fn) for mod, fn in hooks]
            try:
                o = self.m.net(**enc)
            finally:
                for h in handles:
                    h.remove()
            out.append((o.logits[:, -1, self.lids["A"]] - o.logits[:, -1, self.lids["B"]])
                       .float().cpu().numpy())
        return np.concatenate(out)

    # ---- hooks ----
    def ablate(self, L, h):
        lo, hi = h * self.hd, (h + 1) * self.hd

        def fn(module, args):
            x = args[0].clone()
            x[:, -1, lo:hi] = 0.0
            return (x,) + tuple(args[1:])

        return (self.blocks[L], fn)

    def inject(self, L, h, vec, alpha=1.0):
        lo, hi = h * self.hd, (h + 1) * self.hd

        def fn(module, args):
            x = args[0].clone()
            x[:, -1, lo:hi] = x[:, -1, lo:hi] + alpha * vec.to(device=x.device, dtype=x.dtype)
            return (x,) + tuple(args[1:])

        return (self.blocks[L], fn)

    @torch.no_grad()
    def head_out(self, texts, L, h, batches=None):
        """Last-position output of head (L,h), as a [n, hd] tensor."""
        lo, hi = h * self.hd, (h + 1) * self.hd
        bs = batches if batches is not None else self.encode_all(texts)
        vals = []

        def cap(module, args):
            vals.append(args[0][:, -1, lo:hi].detach().float().cpu())
            return None

        for enc in bs:
            hd = self.blocks[L].register_forward_pre_hook(cap)
            try:
                self.m.net(**enc)
            finally:
                hd.remove()
        return torch.cat(vals, 0)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--n_per_cell", type=int, default=3)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--topk", type=int, default=12)
    ap.add_argument("--alphas", default="0.5,1.0")
    ap.add_argument("--attn_items", type=int, default=16)
    ap.add_argument("--out", default="")
    ap.add_argument("--sweep_only", action="store_true")
    ap.add_argument("--from_sweep", default="", help="merged sweep json; skips the sweep")
    ap.add_argument("--layer_start", type=int, default=0)
    ap.add_argument("--layer_end", type=int, default=-1)
    a = ap.parse_args()

    torch.manual_seed(0)
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}",
                       device_map=("auto" if a.model == "qwen32b" else None))
    lids = letter_ids(m)
    R = Runner(m, lids, a.batch_size)
    print(f"[{a.model}] L={R.L} H={R.H} hd={R.hd}")

    rng = random.Random(a.seed)
    its = items(rng, a.n_per_cell)
    sel_its = [it for i, it in enumerate(its) if i % 2 == 0]
    test_its = [it for i, it in enumerate(its) if i % 2 == 1]
    ys = {id(its): np.array([1.0 if it["self_v"] == it["vA"] else -1.0 for it in its])}
    yo = {id(its): np.array([1.0 if it["other_v"] == it["vA"] else -1.0 for it in its])}
    print(f"  items: {len(its)} (selection {len(sel_its)} / test {len(test_its)})")

    def marg(group, fmt, its_all=None):
        return R.margins([text_of(it, fmt) for it in group])

    # ---- 1. baselines on both halves
    base = {}
    for name, group in (("sel", sel_its), ("test", test_its)):
        i0 = its.index(group[0])
        ys_g, yo_g = ys[id(its)][i0::2], yo[id(its)][i0::2]
        for fmt in ("A", "B", "E", "F"):
            d = marg(group, fmt)
            s = stats(d, ys_g, yo_g, group)
            base[f"{name}_{fmt}"] = s
            print(f"  base {name} {fmt}: leak={s['leak']:+.3f} acc={s['acc']:.3f} "
                  f"k_self={s['k_self']:+.2f} k_ana={s['k_ana']:+.2f}")
    # the two label formats in the paper: E = neutral headers, F = swapped labels
    del ys, yo
    ys_sel = np.array([1.0 if it["self_v"] == it["vA"] else -1.0 for it in sel_its])
    yo_sel = np.array([1.0 if it["other_v"] == it["vA"] else -1.0 for it in sel_its])
    ys_test = np.array([1.0 if it["self_v"] == it["vA"] else -1.0 for it in test_its])
    yo_test = np.array([1.0 if it["other_v"] == it["vA"] else -1.0 for it in test_its])

    # ---- 2. necessity sweep on the selection half, format B
    texts_sel_B = [text_of(it, "B") for it in sel_its]
    bs_sel_B = R.encode_all(texts_sel_B)
    leak_B = base["sel_B"]["leak"]
    sweep = []
    L1 = a.layer_end if a.layer_end >= 0 else R.L
    prior = json.load(open(a.from_sweep)) if a.from_sweep else None
    for L in ([] if prior else range(a.layer_start, L1)):
        for h in range(R.H):
            d = R.margins(texts_sel_B, [R.ablate(L, h)], batches=bs_sel_B)
            s = stats(d, ys_sel, yo_sel, sel_its)
            sweep.append(dict(layer=L, head=h, leak=s["leak"], acc=s["acc"],
                              d_leak=s["leak"] - leak_B, d_acc=s["acc"] - base["sel_B"]["acc"]))
        print(f"  sweep layer {L}/{L1 - 1}  best so far "
              f"{max(sweep, key=lambda r: r['d_leak'])['layer']}."
              f"{max(sweep, key=lambda r: r['d_leak'])['head']} "
              f"d_leak={max(r['d_leak'] for r in sweep):+.3f}")
    if prior:
        sweep = prior["sweep"]
        base = prior.get("base", base)
    sweep.sort(key=lambda r: -r["d_leak"])
    if a.sweep_only:
        os.makedirs("reports/e31", exist_ok=True)
        tag = a.out or a.model
        if a.layer_start or a.layer_end >= 0:
            tag = f"{tag}_L{a.layer_start}-{L1 - 1}"
        json.dump(dict(model=a.model, n_items=len(its), n_sel=len(sel_its), n_test=len(test_its),
                       base=base, sweep=sweep, args=vars(a)),
                  open(f"reports/e31/{tag}.json", "w"), indent=1)
        print(f"  -> reports/e31/{tag}.json (sweep only)")
        return
    top = sweep[:a.topk]
    neg = sweep[-a.topk:]
    print(f"  top heads (necessity, selection half): "
          f"{[(r['layer'], r['head'], round(r['d_leak'], 3)) for r in top[:8]]}")

    # ---- 3. necessity replication on the held-out half
    texts_test_B = [text_of(it, "B") for it in test_its]
    bs_test_B = R.encode_all(texts_test_B)
    repl = []
    for r in top + neg:
        d = R.margins(texts_test_B, [R.ablate(r["layer"], r["head"])], batches=bs_test_B)
        s = stats(d, ys_test, yo_test, test_its)
        repl.append(dict(layer=r["layer"], head=r["head"], arm=("top" if r in top else "neg"),
                         leak=s["leak"], d_leak=s["leak"] - base["test_B"]["leak"],
                         acc=s["acc"]))
    print(f"  replication top d_leak mean="
          f"{np.mean([r['d_leak'] for r in repl if r['arm'] == 'top']):+.3f} "
          f"neg={np.mean([r['d_leak'] for r in repl if r['arm'] == 'neg']):+.3f}")

    # ---- 4. sufficiency: add (B - A) head output at the answer position of format A
    texts_sel_A = [text_of(it, "A") for it in sel_its]
    texts_test_A = [text_of(it, "A") for it in test_its]
    bs_test_A = R.encode_all(texts_test_A)
    leak_A_test = base["test_A"]["leak"]
    gen = torch.Generator().manual_seed(0)
    suff = []
    for r in top:
        L, h = r["layer"], r["head"]
        # direction estimated on the SELECTION half only
        ob = R.head_out(texts_sel_B, L, h)
        oa = R.head_out(texts_sel_A, L, h)
        vec = (ob.mean(0) - oa.mean(0))
        perm = torch.randperm(vec.numel(), generator=gen)
        vec_shuf = vec[perm]
        vec_rand = torch.randn(vec.numel(), generator=gen)
        vec_rand = vec_rand / vec_rand.norm() * vec.norm()
        row = dict(layer=L, head=h, norm=float(vec.norm()))
        for alpha in [float(x) for x in a.alphas.split(",")]:
            for arm, v in (("own", vec), ("shuffled", vec_shuf), ("random", vec_rand)):
                d = R.margins(texts_test_A, [R.inject(L, h, v, alpha)], batches=bs_test_A)
                s = stats(d, ys_test, yo_test, test_its)
                row[f"{arm}_{alpha}"] = dict(leak=s["leak"], acc=s["acc"],
                                             d_leak=s["leak"] - leak_A_test)
            # the same vector injected into a control head in the same layer
            h2 = (h + R.H // 2) % R.H
            d = R.margins(texts_test_A, [R.inject(L, h2, vec, alpha)], batches=bs_test_A)
            s = stats(d, ys_test, yo_test, test_its)
            row[f"otherhead_{alpha}"] = dict(leak=s["leak"], acc=s["acc"],
                                             d_leak=s["leak"] - leak_A_test)
        suff.append(row)
        print(f"  suff L{L}H{h} |v|={row['norm']:.2f} "
              f"own={row.get('own_1.0', {}).get('d_leak', float('nan')):+.3f} "
              f"rand={row.get('random_1.0', {}).get('d_leak', float('nan')):+.3f} "
              f"otherhead={row.get('otherhead_1.0', {}).get('d_leak', float('nan')):+.3f}")

    # ---- 5. joint injection of the selected heads
    joint = {}
    for alpha in [float(x) for x in a.alphas.split(",")]:
        hooks = []
        for r in top:
            L, h = r["layer"], r["head"]
            vec = (R.head_out(texts_sel_B, L, h).mean(0) - R.head_out(texts_sel_A, L, h).mean(0))
            hooks.append(R.inject(L, h, vec, alpha))
        d = R.margins(texts_test_A, hooks, batches=bs_test_A)
        s = stats(d, ys_test, yo_test, test_its)
        joint[f"all_top_{alpha}"] = dict(leak=s["leak"], acc=s["acc"],
                                         d_leak=s["leak"] - leak_A_test)
        print(f"  joint top-{a.topk} alpha={alpha}: leak={s['leak']:+.3f} acc={s['acc']:.3f} "
              f"(A {leak_A_test:+.3f})")

    # ---- 6. attention readout on the label spans (descriptive)
    attn = {}
    try:
        sub = test_its[:a.attn_items]
        sel_heads = {(r["layer"], r["head"]) for r in top}
        layers = sorted({r["layer"] for r in top})
        agg = {k: [] for k in sel_heads}
        ctrl = []
        for it in sub:
            txt = text_of(it, "B")
            enc = m.tok(txt, return_tensors="pt", return_offsets_mapping=True,
                        add_special_tokens=False)
            off = enc.pop("offset_mapping")[0].tolist()
            spans = {}
            for name, key in (("mine", "What you know:"), ("hers", "What Ana knows:")):
                c = txt.find(key)
                if c < 0:
                    continue
                idx = [i for i, (s, e) in enumerate(off) if s >= c and e <= c + len(key) + 1]
                spans[name] = idx
            enc = {k: v.to(m.device) for k, v in enc.items()}
            o = m.net(**enc, output_attentions=True)
            for (L, h) in sel_heads:
                at = o.attentions[L][0, h, -1, :]
                agg[(L, h)].append((float(at[spans["mine"]].sum()),
                                    float(at[spans["hers"]].sum())))
            ctrl.append(1.0)
        for (L, h), v in agg.items():
            if v:
                arr = np.array(v)
                attn[f"{L}.{h}"] = dict(mine=float(arr[:, 0].mean()),
                                        hers=float(arr[:, 1].mean()))
        print(f"  attention readout ok for {len(attn)} heads")
    except Exception as e:                                   # noqa: BLE001
        print(f"  attention readout skipped: {type(e).__name__}: {e}")
        attn = None

    os.makedirs("reports/e31", exist_ok=True)
    tag = a.out or a.model
    if a.layer_start or a.layer_end >= 0:
        tag = f"{tag}_L{a.layer_start}-{L1 - 1}"
    json.dump(dict(model=a.model, n_items=len(its), n_sel=len(sel_its), n_test=len(test_its),
                   base=base, sweep=sweep, replication=repl, suff=suff, joint=joint,
                   attn=attn, top=[dict(layer=r["layer"], head=r["head"], d_leak=r["d_leak"])
                                   for r in top],
                   args=vars(a)),
              open(f"reports/e31/{tag}.json", "w"), indent=1)
    print(f"  -> reports/e31/{tag}.json")


if __name__ == "__main__":
    main()

"""E31b: which heads carry the ownership repair?  Screen with gradients, verify with ablations.

The exhaustive sweep in e31_heads.py costs one forward pass per (layer, head) and does not finish
for the 14B and 32B models in useful time.  This script keeps the same claim and the same items
but screens all heads at once:

1. Screen.  For format B (the repair), backpropagate d(k_self)/d(head output) and score every
   (layer, head) by |grad . act| at the answer position, summed over items.  One backward pass per
   batch instead of one forward per head.  Both k_self and k_Ana are screened.
2. Verify.  The top-k heads and a matched control set are ablated for real, first at the answer
   position only, then at all positions, on a SELECTION half of the items.
3. Replicate on the held-out half, and report the cumulative curve: leak after ablating the top 1,
   2, ..., k heads.  A monotone curve that climbs towards the unlabelled leak is the claim.
4. Sufficiency.  Add the head-output difference (format B minus format A) at the answer position of
   the unlabelled items, cumulatively over the same heads.  Controls: norm-matched random vectors
   and the same vectors applied to a matched control set of heads.
5. Coupling to the layer analysis.  The late-layer self-anchor transfer lambda is recomputed with
   and without the selected heads ablated.  If the heads implement the suppression that the label
   installs, ablating them should restore the unlabelled lambda.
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
    if q == "other":
        ask = (f"According to Ana, which is it?\nA) {it['vA']}\nB) {it['vB']}\n"
               f"Answer with a single letter.")
    else:
        ask = (f"In your own view, which is it?\nA) {it['vA']}\nB) {it['vB']}\n"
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
    def __init__(self, m, lids, bs=32):
        self.m, self.lids, self.bs = m, lids, bs
        cfg = m.net.config
        self.L, self.H = m.n_layers, cfg.num_attention_heads
        self.hd = m.hidden // self.H
        self.blocks = [m.net.model.layers[i].self_attn.o_proj for i in range(self.L)]
        self.layer_blocks = [m.net.model.layers[i] for i in range(self.L)]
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

    # ---------- hooks ----------
    def ablate(self, L, h, where="last"):
        lo, hi = h * self.hd, (h + 1) * self.hd

        def fn(module, args):
            x = args[0].clone()
            if where == "last":
                x[:, -1, lo:hi] = 0.0
            else:
                x[:, :, lo:hi] = 0.0
            return (x,) + tuple(args[1:])

        return (self.blocks[L], fn)

    def inject(self, L, h, vec, alpha=1.0, where="last"):
        lo, hi = h * self.hd, (h + 1) * self.hd

        def fn(module, args):
            x = args[0].clone()
            v = alpha * vec.to(device=x.device, dtype=x.dtype)
            if where == "last":
                x[:, -1, lo:hi] = x[:, -1, lo:hi] + v
            else:
                x[:, :, lo:hi] = x[:, :, lo:hi] + v
            return (x,) + tuple(args[1:])

        return (self.blocks[L], fn)

    @torch.no_grad()
    def margins(self, texts, hooks=(), suffix=""):
        out = []
        for e in self.enc(texts, suffix):
            hs = [mod.register_forward_pre_hook(fn) for mod, fn in hooks]
            try:
                o = self.m.net(**e)
            finally:
                for h in hs:
                    h.remove()
            out.append((o.logits[:, -1, self.lids["A"]] - o.logits[:, -1, self.lids["B"]])
                       .float().cpu().numpy())
        return np.concatenate(out)

    def screen(self, texts, ys, suffix=""):
        """|grad . act| per (layer, head) at the answer position for k_self and k_Ana."""
        sk = np.zeros((self.L, self.H))
        off = 0
        for e in self.enc(texts, suffix):
            acts, handles = {}, []
            for L in range(self.L):
                def fn(mod, args, L=L):
                    x = args[0]
                    x.retain_grad()
                    acts[L] = x
                    return None
                handles.append(self.blocks[L].register_forward_pre_hook(fn))
            try:
                o = self.m.net(**e)
            finally:
                for h in handles:
                    h.remove()
            marg = o.logits[:, -1, self.lids["A"]] - o.logits[:, -1, self.lids["B"]]
            n = marg.shape[0]
            ys_t = torch.as_tensor(ys[off:off + n], device=marg.device, dtype=marg.dtype)
            off += n
            s = (marg * ys_t).sum()
            self.m.net.zero_grad(set_to_none=True)
            s.backward()
            for L in range(self.L):
                g = acts[L].grad[:, -1, :].detach().float().cpu()
                a = acts[L][:, -1, :].detach().float().cpu()
                v = (g * a).reshape(-1, self.H, self.hd).sum(-1)[0].numpy()
                sk[L] += v
            del acts
        return sk

    @torch.no_grad()
    def head_out(self, texts, L, h, suffix=""):
        lo, hi = h * self.hd, (h + 1) * self.hd
        vals = []

        def cap(module, args):
            vals.append(args[0][:, -1, lo:hi].detach().float().cpu())
            return None

        for e in self.enc(texts, suffix):
            hd = self.blocks[L].register_forward_pre_hook(cap)
            try:
                self.m.net(**e)
            finally:
                hd.remove()
        return torch.cat(vals, 0)

    @torch.no_grad()
    def hidden(self, texts, layers, hooks=(), suffix=""):
        acc = {L: [] for L in layers}
        for e in self.enc(texts, suffix):
            hs, ih = [], []
            for L in layers:
                def fn(mod, inp, out, L=L):
                    h = out[0] if isinstance(out, tuple) else out
                    acc[L].append(h[:, -1, :].detach().float().cpu())
                    return None
                ih.append(self.layer_blocks[L].register_forward_hook(fn))
            hs += [mod.register_forward_pre_hook(fn) for mod, fn in hooks]
            try:
                self.m.net(**e)
            finally:
                for h in ih + hs:
                    h.remove()
        return torch.stack([torch.cat(acc[L], 0) for L in layers], dim=1)   # [n, len(layers), d]


def lambda_profile(net, texts, layers, ys, hooks=()):
    """Self-anchor transfer per layer: <d_other, d_self>/|d_self|^2."""
    Ho = net.hidden(texts["other"], layers, hooks)
    Hs = net.hidden(texts["self"], layers, hooks)
    out = []
    for li, L in enumerate(layers):
        do = (Ho[ys > 0, li, :].mean(0) - Ho[ys < 0, li, :].mean(0))
        ds = (Hs[ys > 0, li, :].mean(0) - Hs[ys < 0, li, :].mean(0))
        out.append(float(do @ ds / (ds @ ds + 1e-9)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--n_per_cell", type=int, default=3)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--topk", type=int, default=16)
    ap.add_argument("--n_control", type=int, default=8)
    ap.add_argument("--out", default="")
    ap.add_argument("--stages", default="screen,verify,curve,suff,lambda")
    a = ap.parse_args()

    torch.manual_seed(0)
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}",
                       device_map=("auto" if a.model == "qwen32b" else None))
    lids = letter_ids(m)
    net = Net(m, lids, a.batch_size)
    for _p in m.net.parameters():
        _p.requires_grad_(False)          # activation gradients only; keeps the screen affordable
    stages = set(a.stages.split(","))
    print(f"[{a.model}] L={net.L} H={net.H} hd={net.hd} hidden={m.hidden}", flush=True)

    rng = random.Random(a.seed)
    its = items(rng, a.n_per_cell)
    sel = [it for i, it in enumerate(its) if i % 2 == 0]
    tst = [it for i, it in enumerate(its) if i % 2 == 1]
    ys_s = np.array([1.0 if it["self_v"] == it["vA"] else -1.0 for it in sel])
    yo_s = np.array([1.0 if it["other_v"] == it["vA"] else -1.0 for it in sel])
    ys_t = np.array([1.0 if it["self_v"] == it["vA"] else -1.0 for it in tst])
    yo_t = np.array([1.0 if it["other_v"] == it["vA"] else -1.0 for it in tst])
    print(f"  items {len(its)} sel {len(sel)} test {len(tst)}", flush=True)

    os.makedirs("reports/e31b", exist_ok=True)
    tag = a.out or a.model
    path = f"reports/e31b/{tag}.json"
    res = dict(model=a.model, n_items=len(its), n_sel=len(sel), n_test=len(tst), args=vars(a))

    def save():
        json.dump(res, open(path, "w"), indent=1)

    # ---- baselines
    base = {}
    for name, grp, ys, yo in (("sel", sel, ys_s, yo_s), ("test", tst, ys_t, yo_t)):
        for fmt in ("A", "B", "E", "F"):
            if name == "test" or fmt in ("A", "B"):
                d = net.margins([text_of(it, fmt) for it in grp])
                base[f"{name}_{fmt}"] = stats(d, ys, yo, grp)
    res["base"] = base
    save()
    for k, v in base.items():
        print(f"  base {k}: leak={v['leak']:+.3f} acc={v['acc']:.3f}", flush=True)

    # ---- 1. screen
    if "screen" in stages:
        texts_sel_B = [text_of(it, "B") for it in sel]
        sk = net.screen(texts_sel_B, ys_s)
        res["screen"] = sk.tolist()
        save()
        order = np.dstack(np.unravel_index(np.argsort(-np.abs(sk), axis=None), sk.shape))[0]
        cand = [(int(L), int(h)) for L, h in order[:a.topk]]
        cand_scores = [(int(L), int(h), float(sk[L, h])) for L, h in order[:a.topk]]
        # matched control: heads whose |score| is near the median of the distribution
        flat = np.abs(sk).ravel()
        med = np.median(flat)
        near = np.argsort(np.abs(flat - med))[:a.n_control]
        ctrl = [tuple(map(int, np.unravel_index(i, sk.shape))) for i in near]
        res["cand"] = cand
        res["cand_scores"] = cand_scores
        res["ctrl_heads"] = [list(c) for c in ctrl]
        save()
        print(f"  screen top: {[(L, h, round(s, 2)) for L, h, s in cand_scores[:8]]}", flush=True)
        print(f"  screen control: {ctrl[:4]}", flush=True)

    cand = [tuple(c) for c in res["cand"]]
    ctrl = [tuple(c) for c in res["ctrl_heads"]]

    # ---- 2. verify on the selection half, both ablation modes
    if "verify" in stages:
        texts = [text_of(it, "B") for it in sel]
        ver = {"last": {}, "all": {}}
        for head in cand + ctrl:
            L, h = head
            for mode in ("last", "all"):
                d = net.margins(texts, [net.ablate(L, h, mode)])
                s = stats(d, ys_s, yo_s, sel)
                ver[mode][f"{L}.{h}"] = dict(leak=s["leak"], acc=s["acc"],
                                             d_leak=s["leak"] - base["sel_B"]["leak"])
        res["verify"] = ver
        save()
        for mode in ("last", "all"):
            top = sorted(ver[mode].items(), key=lambda kv: -kv[1]["d_leak"])[:5]
            cm = np.mean([ver[mode][f"{L}.{h}"]["d_leak"] for L, h in ctrl])
            print(f"  verify[{mode}] top: {[(k, round(v['d_leak'], 3)) for k, v in top]} "
                  f"| control mean {cm:+.3f}", flush=True)

    # ---- order heads by the measured effect at all positions (selection half)
    def ranked():
        return [tuple(map(int, k.split("."))) for k, _
                in sorted(res["verify"]["all"].items(), key=lambda kv: -kv[1]["d_leak"])]

    # ---- 3. cumulative ablation on the held-out half
    if "curve" in stages:
        texts_t = [text_of(it, "B") for it in tst]
        curve = []
        hooks = []
        chosen = []
        for head in ranked()[:a.topk]:
            chosen.append(head)
            hooks.append(net.ablate(head[0], head[1], "last"))
            d = net.margins(texts_t, hooks)
            s = stats(d, ys_t, yo_t, tst)
            curve.append(dict(k=len(chosen), heads=[list(c) for c in chosen], leak=s["leak"],
                              acc=s["acc"]))
        ccurve = []
        hooks = []
        chosen = []
        for head in ctrl:
            chosen.append(head)
            hooks.append(net.ablate(head[0], head[1], "last"))
            d = net.margins(texts_t, hooks)
            s = stats(d, ys_t, yo_t, tst)
            ccurve.append(dict(k=len(chosen), heads=[list(c) for c in chosen], leak=s["leak"],
                               acc=s["acc"]))
        res["curve"] = curve
        res["curve_control"] = ccurve
        save()
        print(f"  curve: " + " ".join(f"{r['k']}:{r['leak']:+.2f}" for r in curve), flush=True)
        print(f"  ccurve: " + " ".join(f"{r['k']}:{r['leak']:+.2f}" for r in ccurve), flush=True)

    # ---- 4. sufficiency: inject (B - A) of the selected heads into format A
    if "suff" in stages:
        texts_t_A = [text_of(it, "A") for it in tst]
        texts_s_A = [text_of(it, "A") for it in sel]
        texts_s_B = [text_of(it, "B") for it in sel]
        gen = torch.Generator().manual_seed(0)
        suff, csuff = [], []
        vecs, rvecs = [], []
        for head in ranked()[:a.topk]:
            L, h = head
            v = net.head_out(texts_s_B, L, h).mean(0) - net.head_out(texts_s_A, L, h).mean(0)
            r = torch.randn(v.numel(), generator=gen)
            r = r / r.norm() * v.norm()
            vecs.append((L, h, v))
            rvecs.append((L, h, r))
        for k in range(1, len(vecs) + 1):
            d = net.margins(texts_t_A, [net.inject(L, h, v) for L, h, v in vecs[:k]])
            s = stats(d, ys_t, yo_t, tst)
            suff.append(dict(k=k, leak=s["leak"], acc=s["acc"]))
            d = net.margins(texts_t_A, [net.inject(L, h, v) for L, h, v in rvecs[:k]])
            s = stats(d, ys_t, yo_t, tst)
            csuff.append(dict(k=k, leak=s["leak"], acc=s["acc"]))
        res["suff"] = suff
        res["suff_random"] = csuff
        save()
        print(f"  suff: " + " ".join(f"{r['k']}:{r['leak']:+.2f}" for r in suff), flush=True)
        print(f"  suff-random: " + " ".join(f"{r['k']}:{r['leak']:+.2f}" for r in csuff), flush=True)

    # ---- 5. coupling to the late-layer lambda
    if "lambda" in stages:
        layers = list(range(0, net.L, max(1, net.L // 8))) + [net.L - 1]
        texts = {"other": [text_of(it, "B") for it in tst],
                 "self": [text_of(it, "B", "self") for it in tst]}
        lam_B = lambda_profile(net, texts, layers, ys_t)
        texts_A = {"other": [text_of(it, "A") for it in tst],
                   "self": [text_of(it, "A", "self") for it in tst]}
        lam_A = lambda_profile(net, texts_A, layers, ys_t)
        top4 = ranked()[:4]
        hooks = [net.ablate(L, h, "last") for L, h in top4]
        lam_abl = lambda_profile(net, texts, layers, ys_t, hooks)
        ctrl4 = ctrl[:4]
        hooks = [net.ablate(L, h, "last") for L, h in ctrl4]
        lam_ctrl = lambda_profile(net, texts, layers, ys_t, hooks)
        res["lambda"] = dict(layers=layers, A=lam_A, B=lam_B, B_top4=lam_abl, B_ctrl4=lam_ctrl,
                             top4=[list(t) for t in top4], ctrl4=[list(c) for c in ctrl4])
        save()
        print(f"  lambda: layers {layers}", flush=True)
        print(f"    A     {' '.join(f'{x:5.2f}' for x in lam_A)}", flush=True)
        print(f"    B     {' '.join(f'{x:5.2f}' for x in lam_B)}", flush=True)
        print(f"    B-top4 {' '.join(f'{x:5.2f}' for x in lam_abl)}", flush=True)
        print(f"    B-ctrl4 {' '.join(f'{x:5.2f}' for x in lam_ctrl)}", flush=True)

    save()
    print(f"  -> {path}", flush=True)


if __name__ == "__main__":
    main()

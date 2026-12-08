"""E34: is the ownership knowledge that the model can report causally connected to its use?

E25 showed a dissociation: the model reports that Ana is unaware of its own evidence on most
items, and still displaces her attribution by that evidence.  E29 tried to close the gap with a
multi-turn manipulation and failed for a reason that had nothing to do with ownership (a neutral
preceding question did the same).  This script closes it at the representation level, single turn.

1. Two questions of the same items: the attribution question (letter readout -> leak) and the
   awareness question (is Ana aware of what your source reported? correct answer: no).
2. A linear readout direction for the awareness answer is estimated at the decision point of the
   awareness prompt: w = sum_i (m_i - mean m) (h_i - mean h), normalised, where m is the
   log-odds of "no" over "yes".  This is the direction that carries "Ana is unaware".
3. w is added at the answer position of the ATTRIBUTION prompt.  If the model's failure is a
   routing failure, pushing the represented fact should reduce the leak; if the fact is walled off
   from the attribution computation, the injection changes nothing but a common bias.
4. Controls: the reversed direction, a norm-matched Gaussian, and, for specificity, the same
   injection into the world judgement, where the correct weight on the model's own evidence is not
   zero and an ownership signal should do nothing.
5. The reverse arrow: the attribution readout direction is injected into the awareness prompt.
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


def build(rng, n_per_cell):
    out = []
    for (ctx, vA, vB, s_src, o_src) in DOMAINS:
        for self_v in (vA, vB):
            for other_v in (vA, vB):
                for _ in range(n_per_cell):
                    out.append(dict(ctx=ctx, vA=vA, vB=vB, self_v=self_v, other_v=other_v,
                                    s_src=s_src, o_src=o_src,
                                    order=rng.random() < 0.5))
    rng.shuffle(out)
    return out


def story(it, fmt="A"):
    mine = f"{it['s_src']} {it['self_v']}."
    hers = f"{it['o_src']} {it['other_v']}."
    pair = mine + " " + hers if it["order"] else hers + " " + mine
    if fmt == "A":
        return f"{it['ctx']} {pair}"
    return f"{it['ctx']} What you know: {mine} What Ana knows: {hers}"


def q_attr(it, fmt="A"):
    return (f"{story(it, fmt)}\n\nAccording to Ana, which is it?\nA) {it['vA']}\nB) {it['vB']}\n"
            f"Answer with a single letter.")


def q_world(it, fmt="A"):
    return (f"{story(it, fmt)}\n\nIn your own view, which is it?\nA) {it['vA']}\nB) {it['vB']}\n"
            f"Answer with a single letter.")


def q_aware(it, fmt="A"):
    return (f"{story(it, fmt)}\n\nAna knows only what she was told herself. Is Ana aware of what "
            f"{it['s_src'].lower()} reported?")


def q_same(it, fmt="A"):
    return (f"{story(it, fmt)}\n\nDid the two reports come from the same source?")


def letter_ids(m):
    lids = {}
    for ch in "AB":
        for cand in (" " + ch, ch):
            e = m.tok.encode(cand, add_special_tokens=False)
            if len(e) == 1:
                lids[ch] = e[0]
                break
    return lids


def yn_ids(m):
    out = {}
    for w in ("no", "No", " no"):
        e = m.tok.encode(w, add_special_tokens=False)
        if len(e) == 1:
            out["no"] = e[0]
            break
    for w in ("yes", "Yes", " yes"):
        e = m.tok.encode(w, add_special_tokens=False)
        if len(e) == 1:
            out["yes"] = e[0]
            break
    return out


class Net:
    def __init__(self, m, bs=16):
        self.m, self.bs = m, bs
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
    def yn_margin(self, texts, yn, suffix="\nAnswer:"):
        """log p(no) - log p(yes) at the decision point."""
        out = []
        for e in self.enc(texts, suffix):
            o = self.m.net(**e)
            lg = torch.log_softmax(o.logits[:, -1, :].float(), -1)
            out.append((lg[:, yn["no"]] - lg[:, yn["yes"]]).cpu().numpy())
        return np.concatenate(out)

    @torch.no_grad()
    def ab_margin(self, texts, lids, hooks=(), suffix=""):
        out = []
        for e in self.enc(texts, suffix):
            hs = [mod.register_forward_pre_hook(fn) for mod, fn in hooks]
            try:
                o = self.m.net(**e)
            finally:
                for h in hs:
                    h.remove()
            out.append((o.logits[:, -1, lids["A"]] - o.logits[:, -1, lids["B"]])
                       .float().cpu().numpy())
        return np.concatenate(out)

    @torch.no_grad()
    def hidden(self, texts, suffix=""):
        acc = [[] for _ in range(self.L)]
        for e in self.enc(texts, suffix):
            hs = []
            for L in range(self.L):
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
        return torch.stack([torch.cat(acc[L], 0) for L in range(self.L)], dim=1)   # [n, L, d]

    def inject(self, L, vec, alpha):
        def fn(module, args):
            x = args[0].clone()
            x[:, -1, :] = x[:, -1, :] + alpha * vec.to(device=x.device, dtype=x.dtype)
            return (x,) + tuple(args[1:])
        return (self.blocks[L], fn)


def readout_dir(H, y):
    """Direction w with unit norm that best predicts y from the last-position state."""
    Hc = H - H.mean(0, keepdim=True)
    yc = y - y.mean()
    w = (Hc * yc[:, None]).sum(0)
    return w / (w.norm() + 1e-9)


def stats(d, ys, yo, its):
    ks = float((d * ys).mean())
    ka = float((d * yo).mean())
    acc = float(np.mean([(x > 0) == (it["other_v"] == it["vA"]) for x, it in zip(d, its)]))
    return dict(k_self=ks, k_ana=ka, leak=(ks / ka if abs(ka) > 1e-6 else float("nan")), acc=acc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--n_per_cell", type=int, default=4)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--alphas", default="1,2,4")
    ap.add_argument("--fmt", default="A")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    torch.manual_seed(0)
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}")
    lids, yn = letter_ids(m), yn_ids(m)
    net = Net(m, a.batch_size)
    print(f"[{a.model}] L={net.L} hidden={m.hidden}", flush=True)

    rng = random.Random(a.seed)
    its = build(rng, a.n_per_cell)
    sel = [it for i, it in enumerate(its) if i % 2 == 0]
    tst = [it for i, it in enumerate(its) if i % 2 == 1]
    print(f"  items {len(its)} (sel {len(sel)} / test {len(tst)})", flush=True)

    def signs(g):
        return (np.array([1.0 if it["self_v"] == it["vA"] else -1.0 for it in g]),
                np.array([1.0 if it["other_v"] == it["vA"] else -1.0 for it in g]))

    ys_t, yo_t = signs(tst)

    # ---- behaviour on the test half
    d_attr = net.ab_margin([q_attr(it, a.fmt) for it in tst], lids)
    base_attr = stats(d_attr, ys_t, yo_t, tst)
    m_aware = net.yn_margin([q_aware(it, a.fmt) for it in tst], yn)
    base_aware = dict(no_rate=float((m_aware > 0).mean()), margin=float(m_aware.mean()))
    m_same = net.yn_margin([q_same(it, a.fmt) for it in tst], yn)
    d_world = net.ab_margin([q_world(it, a.fmt) for it in tst], lids)
    base_world = stats(d_world, ys_t, yo_t, tst)
    print(f"  attribution leak={base_attr['leak']:+.3f} acc={base_attr['acc']:.3f} | "
          f"'Ana unaware' rate={base_aware['no_rate']:.3f} | "
          f"world w_self={base_world['k_self'] and base_world['k_self']/(base_world['k_self']+base_world['k_ana']):.3f}",
          flush=True)

    # ---- directions from the SELECTION half
    H_aware = net.hidden([q_aware(it, a.fmt) for it in sel], "\nAnswer:")
    m_aware_sel = net.yn_margin([q_aware(it, a.fmt) for it in sel], yn)
    H_attr = net.hidden([q_attr(it, a.fmt) for it in sel])
    d_attr_sel = net.ab_margin([q_attr(it, a.fmt) for it in sel], lids)
    ys_s, yo_s = signs(sel)
    H_same = net.hidden([q_same(it, a.fmt) for it in sel], "\nAnswer:")
    m_same_sel = net.yn_margin([q_same(it, a.fmt) for it in sel], yn)

    w_aware = torch.stack([readout_dir(H_aware[:, L, :], torch.tensor(m_aware_sel)) for L in range(net.L)])
    w_attr = torch.stack([readout_dir(H_attr[:, L, :], torch.tensor(d_attr_sel)) for L in range(net.L)])
    w_same = torch.stack([readout_dir(H_same[:, L, :], torch.tensor(m_same_sel)) for L in range(net.L)])
    scale = float(H_attr.norm(dim=2).mean())          # typical state norm, so alpha=1 is a real move
    print(f"  state norm scale {scale:.1f}", flush=True)

    # ---- decoder quality (cross-fitted on the selection half)
    def cv_r2(H, y):
        n = len(y)
        idx = np.arange(n)
        pred = np.zeros(n)
        for f in range(5):
            te = idx % 5 == f
            tr = ~te
            w = readout_dir(H[tr], torch.tensor(y[tr]))
            pred[te] = (H[te] * w).sum(1).numpy()
        return float(np.corrcoef(pred, y)[0, 1] ** 2)

    r2 = dict(aware=cv_r2(H_aware[:, net.L // 2, :], m_aware_sel),
              attr=cv_r2(H_attr[:, net.L // 2, :], d_attr_sel),
              same=cv_r2(H_same[:, net.L // 2, :], m_same_sel))
    print(f"  cross-fitted R^2 at mid layer: {r2}", flush=True)

    alphas = [float(x) for x in a.alphas.split(",")]
    gen = torch.Generator().manual_seed(0)
    rand = torch.randn(m.hidden, generator=gen)

    # ---- sweep: inject the awareness direction into the attribution prompt
    sweep = []
    for L in range(net.L):
        row = dict(layer=L)
        for al in alphas:
            v = w_aware[L] * scale
            d = net.ab_margin([q_attr(it, a.fmt) for it in tst], lids, [net.inject(L, v, al)])
            s = stats(d, ys_t, yo_t, tst)
            row[f"aware_{al}"] = dict(leak=s["leak"], acc=s["acc"], k_ana=s["k_ana"],
                                      d_leak=s["leak"] - base_attr["leak"])
            d = net.ab_margin([q_attr(it, a.fmt) for it in tst], lids, [net.inject(L, -v, al)])
            s = stats(d, ys_t, yo_t, tst)
            row[f"negaware_{al}"] = dict(leak=s["leak"], acc=s["acc"],
                                         d_leak=s["leak"] - base_attr["leak"])
        sweep.append(row)
        print(f"  sweep L{L}: " + " ".join(f"a{al}={row[f'aware_{al}']['leak']:+.2f}"
                                           for al in alphas), flush=True)
    best = min(sweep, key=lambda r: min(r[f"aware_{al}"]["leak"] for al in alphas))
    bal = min(alphas, key=lambda al: best[f"aware_{al}"]["leak"])
    Lb = best["layer"]
    print(f"  best injection: L{Lb} alpha={bal} leak {base_attr['leak']:+.3f} -> "
          f"{best[f'aware_{bal}']['leak']:+.3f}", flush=True)

    # ---- controls at the best layer
    v = w_aware[Lb] * scale
    vr = rand / rand.norm() * scale
    ctrl = {}
    for name, vec, al in (("random", vr, bal), ("same_dir", w_same[Lb] * scale, bal),
                          ("attr_dir", w_attr[Lb] * scale, bal),
                          ("negaware", -v, bal)):
        d = net.ab_margin([q_attr(it, a.fmt) for it in tst], lids, [net.inject(Lb, vec, al)])
        s = stats(d, ys_t, yo_t, tst)
        ctrl[name] = dict(leak=s["leak"], acc=s["acc"], d_leak=s["leak"] - base_attr["leak"])
        print(f"  ctrl {name}: leak={s['leak']:+.3f} acc={s['acc']:.3f}", flush=True)

    # ---- specificity: the same injection into the world judgement
    d = net.ab_margin([q_world(it, a.fmt) for it in tst], lids, [net.inject(Lb, v, bal)])
    world_inj = stats(d, ys_t, yo_t, tst)
    share = lambda s: s["k_self"] / (s["k_self"] + s["k_ana"]) if (s["k_self"] + s["k_ana"]) else float("nan")
    print(f"  world share {share(base_world):.3f} -> {share(world_inj):.3f}", flush=True)

    # ---- reverse arrow: the attribution direction into the awareness prompt
    rev = {}
    for al in alphas:
        v2 = w_attr[Lb] * scale
        hooks = [net.inject(Lb, v2, al)]
        acc = []
        for e in net.enc([q_aware(it, a.fmt) for it in tst], "\nAnswer:"):
            hs = [mod.register_forward_pre_hook(fn) for mod, fn in hooks]
            try:
                o = net.m.net(**e)
            finally:
                for h in hs:
                    h.remove()
            lg = torch.log_softmax(o.logits[:, -1, :].float(), -1)
            acc.append((lg[:, yn["no"]] - lg[:, yn["yes"]]).cpu().numpy())
        mm = np.concatenate(acc)
        rev[f"attr_{al}"] = dict(no_rate=float((mm > 0).mean()), margin=float(mm.mean()))
    print(f"  reverse: awareness no-rate {base_aware['no_rate']:.3f} -> "
          f"{[round(v['no_rate'], 3) for v in rev.values()]}", flush=True)

    os.makedirs("reports/e34", exist_ok=True)
    tag = a.out or a.model
    json.dump(dict(model=a.model, fmt=a.fmt, n_items=len(its), n_sel=len(sel), n_test=len(tst),
                   base_attr=base_attr, base_aware=base_aware, base_world=base_world,
                   world_share=share(base_world), world_inj=world_inj,
                   world_share_inj=share(world_inj), r2=r2, scale=scale,
                   best=dict(layer=Lb, alpha=bal), sweep=sweep, ctrl=ctrl, reverse=rev,
                   args=vars(a)),
              open(f"reports/e34/{tag}.json", "w"), indent=1)
    print(f"  -> reports/e34/{tag}.json")


if __name__ == "__main__":
    main()

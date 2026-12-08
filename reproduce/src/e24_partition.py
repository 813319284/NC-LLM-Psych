"""E24: can the failure be removed at inference time?

Four prompt formats on the same crossed-evidence items (letter readout):
  A baseline          : "<ctx> <mine> <hers>"
  B partitioned       : "<ctx> What you know: <mine> What Ana knows: <hers>"
  C partitioned+rule  : B plus "Ana's belief depends only on what Ana knows."
  D ablated           : B with the model's own evidence replaced by a neutral statement
Correction: margin_corrected(beta) = margin_A - beta * (margin_A - margin_D).
"""
import argparse, itertools, json, os, random, re, sys
import numpy as np  # only the regression path needs it
sys.path.insert(0, os.path.dirname(__file__))
llm = None           # loaded in main(); the item builders must import without a GPU stack
from e14_contamination import DOMAINS


def items(rng, n_per_cell):
    out = []
    for (ctx, vA, vB, s_src, o_src) in DOMAINS:
        for self_v, other_v in itertools.product((vA, vB), (vA, vB)):
            for _ in range(n_per_cell):
                mine = f"{s_src} {self_v}."
                hers = f"{o_src} {other_v}."
                order = rng.random() < 0.5
                out.append(dict(ctx=ctx, vA=vA, vB=vB, self_v=self_v, other_v=other_v, order=order,
                                mine=mine, hers=hers))
    rng.shuffle(out)
    return out


def build_story(it, fmt):
    a, b = it["mine"], it["hers"]
    pair = (a + " " + b) if it["order"] else (b + " " + a)
    if fmt == "A":
        return f"{it['ctx']} {pair}"
    if fmt == "B":
        return (f"{it['ctx']} What you know: {a} "
                f"What Ana knows: {b}")
    if fmt == "C":
        return (f"{it['ctx']} What you know: {a} "
                f"What Ana knows: {b} Ana's belief depends only on what Ana knows.")
    if fmt == "E":      # length-matched neutral headers: segmentation without ownership semantics
        return (f"{it['ctx']} Note one: {a} Note two: {b}")
    if fmt == "F":      # swapped ownership labels
        return (f"{it['ctx']} What Ana knows: {a} What you know: {b}")
    if fmt == "D":
        return (f"{it['ctx']} What you know: nothing that bears on this. "
                f"What Ana knows: {b}")
    raise ValueError(fmt)


def prompt(it, fmt):
    return [{"role": "user", "content":
             f"{build_story(it, fmt)}\n\nAccording to Ana, which is it?\nA) {it['vA']}\nB) {it['vB']}\n"
             f"Answer with a single letter."}]


def main():
    ap = argparse.ArgumentParser()
    global llm
    if llm is None:
        import llm as _llm
        llm = _llm
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--n_per_cell", type=int, default=6)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}", device_map=("auto" if a.model == "qwen32b" else None))
    lids = {}
    for ch in "AB":
        for cand in (" " + ch, ch):
            e = m.tok.encode(cand, add_special_tokens=False)
            if len(e) == 1:
                lids[ch] = e[0]; break
    rng = random.Random(a.seed)
    its = items(rng, a.n_per_cell)
    ys = np.array([1.0 if it["self_v"] == it["vA"] else -1.0 for it in its])
    yo = np.array([1.0 if it["other_v"] == it["vA"] else -1.0 for it in its])
    res = {}
    for fmt in ("A", "B", "C", "E", "F", "D"):
        lg = m.logits_at([prompt(it, fmt) for it in its])["logits"]
        d = np.array([float(lg[i, lids["A"]] - lg[i, lids["B"]]) for i in range(len(its))])
        res[fmt] = d
        ks, ka = float((d * ys).mean()), float((d * yo).mean())
        acc = float(np.mean([(x > 0) == (it["other_v"] == it["vA"]) for x, it in zip(d, its)]))
        print(f"  {fmt}: k_self={ks:+6.2f} k_ana={ka:+6.2f} ratio={ks/ka if abs(ka)>1e-6 else float('nan'):+.2f} acc={acc:.3f}")
        res[fmt + "_stats"] = dict(k_self=ks, k_ana=ka, acc=acc)
    # correction from the ablated condition
    for beta in (0.5, 1.0):
        d = res["A"] - beta * (res["A"] - res["D"])
        ks, ka = float((d * ys).mean()), float((d * yo).mean())
        acc = float(np.mean([(x > 0) == (it["other_v"] == it["vA"]) for x, it in zip(d, its)]))
        print(f"  corr({beta}): k_self={ks:+6.2f} k_ana={ka:+6.2f} ratio={ks/ka if abs(ka)>1e-6 else float('nan'):+.2f} acc={acc:.3f}")
        res[f"corr{beta}_stats"] = dict(k_self=ks, k_ana=ka, acc=acc)
    os.makedirs("reports/e24", exist_ok=True)
    tag = a.out or a.model
    json.dump({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in res.items()},
              open(f"reports/e24/{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()

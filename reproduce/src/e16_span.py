"""E16: selective ablation of the model's own-evidence span in the 2x2 paradigm.

The story is "CTX  SELF_SRC self_value. OTHER_SRC other_value."  The self-evidence clause
is a contiguous token span. Projecting the self-evidence axis out of that span only should
reduce contamination while leaving the other-evidence main effect intact.
Control: projecting at the Ana clause instead.
"""
import argparse, json, os, random, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(__file__))
import llm
from e14_contamination import build, prompt_other, DOMAINS
from e15_causal_contam import value_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--n_per_cell", type=int, default=4)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--layer_fracs", default="0.43,0.54,0.64")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}", device_map=("auto" if a.model == "qwen32b" else None))
    items = build(a.n_per_cell, a.seed)
    ids = value_ids(m.tok, items)
    n = len(items)
    layers = sorted({int(m.n_layers * f) for f in map(float, a.layer_fracs.split(","))})
    y_self = np.array([it["self_v"] == it["vA"] for it in items])
    y_other = np.array([it["other_v"] == it["vA"] for it in items])

    def spans_for(it, which):
        text = prompt_other(it)[0]["content"]
        ctx_end = text.index(it["story"]) + len(it["story"])
        # clause boundaries inside the story
        s1 = it["story"].index(".") + 1
        s2 = it["story"].index(".", s1) + 1
        if which == "self":
            seg = it["story"][:s1]
        else:
            seg = it["story"][s1:s2]
        pre = text[: text.index(it["story"])] + (it["story"][: s1] if which == "other" else "")
        start = len(m.tok(pre, add_special_tokens=False)["input_ids"])
        ln = len(m.tok(seg, add_special_tokens=False)["input_ids"])
        return (start, start + ln)

    def margins(vecs=None, layer=None, which="self"):
        out = []
        for i, it in enumerate(items):
            msg = [{"role": "user", "content": prompt_other(it)[0]["content"]}]
            if vecs is None:
                lg = m.logits_at([msg])["logits"]
            else:
                proj = llm.ProjectSpan(m, layer, vecs[i], [spans_for(it, which)])
                with proj:
                    lg = m.logits_at([msg])["logits"]
            out.append(float(lg[0, ids[it["vA"]]] - lg[0, ids[it["vB"]]]))
        return np.array(out)

    def effects(v):
        c = {}
        for sa in (0, 1):
            for oa in (0, 1):
                sel = (y_self == bool(sa)) & (y_other == bool(oa))
                c[f"{int(sa)}{int(oa)}"] = float(v[sel].mean())
        comp = (c["11"] + c["01"] - c["10"] - c["00"]) / 2
        cont = (c["11"] + c["10"] - c["01"] - c["00"]) / 2
        return c, comp, cont

    base = margins()
    c0, comp0, cont0 = effects(base)
    print(f"base: competence={comp0:+.2f} contamination={cont0:+.2f}")

    Hself = llm.collect_last_hidden(m, [[{"role": "user", "content": prompt_other(it)[0]["content"]}] for it in items], layers)
    idx = np.arange(n); rng = random.Random(1); rng.shuffle(idx)
    A, B = idx[: n // 2], idx[n // 2:]

    rows = []
    for li, L in enumerate(layers):
        # axis from the self-evidence span of the same prompts (cross-fitted)
        X = Hself[:, li, :].numpy()
        wA = X[A][y_self[A]].mean(0) - X[A][~y_self[A]].mean(0)
        wB = X[B][y_self[B]].mean(0) - X[B][~y_self[B]].mean(0)
        w = np.zeros_like(X)
        w[A] = wB; w[B] = wA
        w = torch.tensor(w)
        rand = torch.randn_like(w)
        for tag, which, vecs in (("span_self", "self", w), ("span_self_rand", "self", rand),
                                 ("span_other", "other", w)):
            got = margins(vecs, L, which)
            c, comp, cont = effects(got)
            rows.append(dict(layer=L, cond=tag, comp=comp, cont=cont, cells=c))
            print(f"  L{L} {tag:15s} competence={comp:+.2f} contamination={cont:+.2f} "
                  f"cells={ {k: round(v,2) for k,v in c.items()} }")
    os.makedirs("reports/e16", exist_ok=True)
    tag = a.out or f"{a.model}_s{a.seed}"
    json.dump(dict(model=a.model, n=n, layers=layers, base=dict(cells=c0, comp=comp0, cont=cont0), rows=rows),
              open(f"reports/e16/{tag}.json", "w"), indent=1)
    print("saved reports/e16/%s.json" % tag)


if __name__ == "__main__":
    main()

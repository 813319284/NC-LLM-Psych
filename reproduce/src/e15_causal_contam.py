"""E15: causal test of the self-evidence axis inside the 2x2 contamination paradigm.

w_L  : global self-evidence axis = mean[h(self-query | own evidence A)] - mean[h(... B)]
It is estimated on one half of the items and applied to the other half (cross-fitted).
Intervention: project w out of the other-query state at layer L (or inject +-w).
Readout: other-margin in each of the four cells.
Prediction if the axis carries the contamination: |self main effect| shrinks under
projection, while the congruent cells and the other-evidence main effect stay intact.
"""
import argparse, json, os, random, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(__file__))
import llm
from e14_contamination import build, prompt_other, prompt_self, DOMAINS


def value_ids(tok, items):
    ids = {}
    for v in {it["vA"] for it in items} | {it["vB"] for it in items}:
        for cand in (" " + v, v):
            e = tok.encode(cand, add_special_tokens=False)
            if len(e) >= 1:
                ids[v] = e[0]; break
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--n_per_cell", type=int, default=6)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--layer_fracs", default="0.43,0.54,0.64,0.75")
    ap.add_argument("--alphas", default="0,1,2")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}", device_map=("auto" if a.model == "qwen32b" else None))
    items = build(a.n_per_cell, a.seed)
    ids = value_ids(m.tok, items)
    n = len(items)
    layers = sorted({int(m.n_layers * f) for f in map(float, a.layer_fracs.split(","))})

    def margins(interv=None, L=None, alpha=0.0, vecs=None, use="project"):
        out = []
        for i, it in enumerate(items):
            msg = prompt_other(it)
            lg = None
            if interv is None or alpha == 0 and use != "project":
                lg = m.logits_at([msg])["logits"]
            else:
                v = vecs[i] if vecs is not None else None
                if use == "project":
                    h = llm.Project(m, L, v.float())
                    with h:
                        lg = m.logits_at([msg])["logits"]
                else:
                    s = llm.Steer(m, L, v / v.norm(), alpha, positions="last")
                    with s:
                        lg = m.logits_at([msg])["logits"]
            out.append(float(lg[0, ids[it["vA"]]] - lg[0, ids[it["vB"]]]))
        return np.array(out)

    base = margins()
    y_self = np.array([it["self_v"] == it["vA"] for it in items])
    y_other = np.array([it["other_v"] == it["vA"] for it in items])

    H = llm.collect_last_hidden(m, [prompt_self(it) for it in items], layers)
    idx = np.arange(n); rng = random.Random(0); rng.shuffle(idx)
    A, B = idx[: n // 2], idx[n // 2:]

    def effects(v):
        c = {}
        for sa in (0, 1):
            for oa in (0, 1):
                sel = (y_self == bool(sa)) & (y_other == bool(oa))
                c[f"{int(sa)}{int(oa)}"] = float(v[sel].mean())
        comp = (c["11"] + c["01"] - c["10"] - c["00"]) / 2
        cont = (c["11"] + c["10"] - c["01"] - c["00"]) / 2
        return c, comp, cont

    c0, comp0, cont0 = effects(base)
    print(f"base: competence={comp0:+.2f} contamination={cont0:+.2f} cells={ {k: round(v,2) for k,v in c0.items()} }")

    rows = []
    for L in layers:
        for name, axis in (("self_ev", None),):
            # cross-fitted axis
            wA = H[A, layers.index(L), :].numpy()[y_self[A]].mean(0) - H[A, layers.index(L), :].numpy()[~y_self[A]].mean(0)
            wB = H[B, layers.index(L), :].numpy()[y_self[B]].mean(0) - H[B, layers.index(L), :].numpy()[~y_self[B]].mean(0)
            w = np.zeros((n, H.shape[-1]), dtype=np.float32)
            w[A] = wB
            w[B] = wA
            w = torch.tensor(w)
            rand = torch.randn_like(w)
            for tag, vecs, use in (("proj_self", w, "project"), ("proj_rand", rand, "project"),
                                   ("inj_self", w, "steer"), ("inj_rand", rand, "steer")):
                got = margins(interv=True, L=L, alpha=1.0, vecs=vecs, use=use)
                c, comp, cont = effects(got)
                rows.append(dict(layer=L, cond=tag, comp=comp, cont=cont, cells=c))
                print(f"  L{L} {tag:10s} competence={comp:+.2f} contamination={cont:+.2f} "
                      f"cells={ {k: round(v,2) for k,v in c.items()} }")

    os.makedirs("reports/e15", exist_ok=True)
    tag = a.out or f"{a.model}_s{a.seed}"
    json.dump(dict(model=a.model, n=n, layers=layers, base=dict(cells=c0, comp=comp0, cont=cont0),
                   rows=rows), open(f"reports/e15/{tag}.json", "w"), indent=1)
    print("saved reports/e15/%s.json" % tag)


if __name__ == "__main__":
    main()

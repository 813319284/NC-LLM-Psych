"""E8: necessity test — remove the self-belief axis from the other-query state.

Divergent items (v_t): truth = T, target's belief = B. Base errors are egocentric (answer T).
Project out d_self (the item's own self-belief contrast) at layer L, all positions.
Controls: project the weather contrast, a random direction, a shuffled d_self.
"""
import argparse, json, os, random, sys
import torch
sys.path.insert(0, os.path.dirname(__file__))
import llm
from belief import CONTAINERS
from e4 import first_token_ids, make_item, prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--layer_fracs", default="0.32,0.43,0.54,0.64,0.75")
    ap.add_argument("--n_seen", type=int, default=2)
    ap.add_argument("--n_missed", type=int, default=2)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}", device_map=("auto" if a.model == "qwen32b" else None))
    tid = first_token_ids(m.tok, CONTAINERS)
    rng = random.Random(a.seed)
    items = [make_item(rng, a.n_seen, a.n_missed) for _ in range(a.n)]
    layers = sorted({int(m.n_layers * f) for f in map(float, a.layer_fracs.split(","))})

    def mar(p, proj=None):
        if proj is None:
            lg = m.logits_at([prompt(p, "v_t", "q_other")])["logits"]
        else:
            with proj:
                lg = m.logits_at([prompt(p, "v_t", "q_other")])["logits"]
        return float(lg[0, tid[p["B"]]] - lg[0, tid[p["T"]]])

    base = [mar(p) for p in items]
    acc = sum(1 for x in base if x > 0) / len(base)
    print(f"base: margin={sum(base)/len(base):+.2f}  acc={acc:.3f}  n={len(items)}")

    H, Hw = {}, {}
    for var in ("v_t", "v_b"):
        for q in ("q_other", "q_self"):
            H[f"{var}_{q}"] = llm.collect_last_hidden(m, [prompt(it, var, q) for it in items], layers)
    for w in ("sunny", "rainy"):
        Hw[w] = llm.collect_last_hidden(m, [prompt(it, "v_b", "q_other", world=w) for it in items], layers)

    rows = []
    for li, L in enumerate(layers):
        ds = H["v_t_q_self"][:, li, :] - H["v_b_q_self"][:, li, :]
        dw = Hw["sunny"][:, li, :] - Hw["rainy"][:, li, :]
        ds_sh = ds[torch.randperm(len(ds))]
        rand = torch.randn_like(ds)
        for name, dv in (("self", ds), ("world", dw), ("shuffled", ds_sh), ("random", rand)):
            vals = []
            for i, p in enumerate(items):
                v = dv[i]
                n = float(v.norm())
                pr = llm.Project(m, L, (v / n).float()) if n > 1e-6 else None
                vals.append(mar(p, pr))
            mean = sum(vals) / len(vals)
            acc2 = sum(1 for x in vals if x > 0) / len(vals)
            rows.append(dict(layer=L, proj=name, mean=mean, delta=mean - sum(base)/len(base),
                             acc=acc2, dacc=acc2 - acc, frac_up=sum(1 for x, y in zip(vals, base) if x > y)/len(vals)))
            print(f"  L{L:2d} proj={name:9s} M={mean:+.2f} (d={rows[-1]['delta']:+.2f}) acc={acc2:.3f} "
                  f"(d={rows[-1]['dacc']:+.3f}) up={rows[-1]['frac_up']:.2f}")

    os.makedirs("reports/e8", exist_ok=True)
    tag = a.out or f"{a.model}_s{a.seed}"
    json.dump(dict(model=a.model, n=len(items), base=base, rows=rows, layers=layers),
              open(f"reports/e8/{tag}.json", "w"), indent=1)
    print("saved reports/e8/%s.json" % tag)


if __name__ == "__main__":
    main()

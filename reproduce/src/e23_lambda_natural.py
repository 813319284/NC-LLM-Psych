"""E23: layer-wise self-anchor transfer in the naturalistic crossed-evidence paradigm."""
import argparse, json, os, random, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import llm
from e14_contamination import build, prompt_other, prompt_self


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--n_per_cell", type=int, default=4)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}", device_map=("auto" if a.model == "qwen32b" else None))
    items = build(a.n_per_cell, a.seed)
    layers = list(range(2, m.n_layers, max(1, m.n_layers // 12))) + [m.n_layers - 1]
    Ho = llm.collect_last_hidden(m, [prompt_other(it) for it in items], layers)
    Hs = llm.collect_last_hidden(m, [prompt_self(it) for it in items], layers)
    ys = np.array([1.0 if it["self_v"] == it["vA"] else -1.0 for it in items])
    yo = np.array([1.0 if it["other_v"] == it["vA"] else -1.0 for it in items])
    # contrast: self evidence up minus down, averaged (balanced design) -> simple mean difference of projections
    rows = []
    for li, L in enumerate(layers):
        so, ss = Ho[:, li, :], Hs[:, li, :]
        d_o = (so[ys > 0].mean(0) - so[ys < 0].mean(0)).numpy()
        d_s = (ss[ys > 0].mean(0) - ss[ys < 0].mean(0)).numpy()
        lam = float(d_o @ d_s / (d_s @ d_s + 1e-9))
        cos = float(d_o @ d_s / (np.linalg.norm(d_o) * np.linalg.norm(d_s) + 1e-9))
        rows.append(dict(layer=L, lam=lam, cos=cos))
        print(f"  L{L:02d} lam={lam:+.3f} cos={cos:+.3f}")
    os.makedirs("reports/e23", exist_ok=True)
    tag = a.out or a.model
    json.dump(dict(model=a.model, layers=layers, rows=rows), open(f"reports/e23/{tag}.json", "w"), indent=1)
    print("saved reports/e23/%s.json" % tag)


if __name__ == "__main__":
    main()

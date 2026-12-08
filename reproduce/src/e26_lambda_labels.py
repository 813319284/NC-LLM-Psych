"""E26: do ownership labels change the representation, or only the readout?

Computes the self-anchor transfer lambda for the same items written with (format B) and without
(format A) ownership labels. If the labels act at readout, lambda should be similar while the
behavioural leak differs.
"""
import argparse, json, os, random, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import llm
from e24_partition import items, build_story


def prompts(it, fmt, q):
    story = build_story(it, fmt)
    if q == "other":
        ask = f"According to Ana, which is it?\nA) {it['vA']}\nB) {it['vB']}\nAnswer with a single letter."
    else:
        ask = f"In your own view, which is it?\nA) {it['vA']}\nB) {it['vB']}\nAnswer with a single letter."
    return [{"role": "user", "content": f"{story}\n\n{ask}"}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--n_per_cell", type=int, default=6)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}", device_map=("auto" if a.model == "qwen32b" else None))
    rng = random.Random(a.seed)
    its = items(rng, a.n_per_cell)
    ys = np.array([1.0 if it["self_v"] == it["vA"] else -1.0 for it in its])
    layers = list(range(2, m.n_layers, max(1, m.n_layers // 10))) + [m.n_layers - 1]
    out = {}
    for fmt in ("A", "B"):
        Ho = llm.collect_last_hidden(m, [prompts(it, fmt, "other") for it in its], layers)
        Hs = llm.collect_last_hidden(m, [prompts(it, fmt, "self") for it in its], layers)
        rows = []
        for li, L in enumerate(layers):
            do = (Ho[ys > 0, li, :].mean(0) - Ho[ys < 0, li, :].mean(0)).numpy()
            ds = (Hs[ys > 0, li, :].mean(0) - Hs[ys < 0, li, :].mean(0)).numpy()
            lam = float(do @ ds / (ds @ ds + 1e-9))
            rows.append(dict(layer=L, lam=lam))
        out[fmt] = rows
        lams = [r["lam"] for r in rows]
        print(f"  format {fmt}: lambda max {max(lams):.2f} late {np.mean(lams[-2:]):.2f}")
    os.makedirs("reports/e26", exist_ok=True)
    tag = a.out or a.model
    json.dump(dict(model=a.model, out=out), open(f"reports/e26/{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()

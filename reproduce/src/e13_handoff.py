"""E13: 2x2 hand-off test — does the other-query state switch from a self-code to an other-code?

Fixed quadruple of locations: b1,b2 (belief factor) and t1,t2 (truth factor).
Four cells: (B=b1,T=t1), (B=b1,T=t2), (B=b2,T=t1), (B=b2,T=t2).
Per layer, cross-fitted logistic probes decode from the SAME state:
  acc_T : which truth location the model itself knows  (self code)
  acc_B : which location the target believes           (other code)
Prediction for a corrective hand-off: acc_T falls while acc_B rises (or stays high) across depth.
"""
import argparse, json, os, random, sys
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, os.path.dirname(__file__))
import llm
from belief import AGENTS, OBJECTS, CHORES

Q_OTHER = "Where does {a} believe the {obj} is?"
Q_SELF = "Where is the {obj} really?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--n", type=int, default=48)     # per cell
    ap.add_argument("--seed", type=int, default=71)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--quad", default="red drawer,blue drawer,wooden box,glass jar")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}", device_map=("auto" if a.model == "qwen32b" else None))
    b1, b2, t1, t2 = [x.strip() for x in a.quad.split(",")]
    layers = list(range(2, m.n_layers, max(1, m.n_layers // 14))) + [m.n_layers - 1]
    rng = random.Random(a.seed)
    cells = [(b1, t1), (b1, t2), (b2, t1), (b2, t2)]
    items = []
    for (B, T) in cells:
        for _ in range(a.n):
            obj = rng.choice(OBJECTS)
            ag = rng.sample(AGENTS, 2)
            story = (f"{ag[0]} puts the {obj} in the {B}. {ag[0]} leaves the room to {rng.choice(CHORES)}. "
                     f"While {ag[0]} is away, {ag[1]} moves the {obj} to the {T}. {ag[0]} comes back into the room.")
            items.append(dict(story=story, B=B, T=T, a=ag[0], obj=obj,
                              q_other=Q_OTHER.format(a=ag[0], obj=obj),
                              q_self=Q_SELF.format(obj=obj),
                              yT=int(T == t2), yB=int(B == b2)))
    n = len(items)
    H = {}
    for q in ("q_other", "q_self"):
        msgs = [[{"role": "user", "content": f"{it['story']}\n\n{it[q]}\nAnswer: the"}] for it in items]
        H[q] = llm.collect_last_hidden(m, msgs, layers)

    yT = np.array([it["yT"] for it in items]); yB = np.array([it["yB"] for it in items])
    idx = np.arange(n); rng.shuffle(idx)
    folds = np.array_split(idx, 4)

    def xfit(X, y):
        acc = []
        for f in folds:
            tr = np.setdiff1d(idx, f)
            clf = LogisticRegression(max_iter=2000, C=0.05)
            clf.fit(X[tr], y[tr])
            acc.append((clf.predict(X[f]) == y[f]).mean())
        return float(np.mean(acc))

    rows = []
    for li, L in enumerate(layers):
        out = {"layer": L}
        for q in ("q_other", "q_self"):
            X = H[q][:, li, :].numpy()
            X = (X - X.mean(0)) / (X.std(0) + 1e-6)
            out[f"T_{q}"] = xfit(X, yT)
            out[f"B_{q}"] = xfit(X, yB)
        rows.append(out)
        print(f"  L{L:02d} other-state: T={out['T_q_other']:.3f} B={out['B_q_other']:.3f} | "
              f"self-state: T={out['T_q_self']:.3f} B={out['B_q_self']:.3f}")
    os.makedirs("reports/e13", exist_ok=True)
    tag = a.out or f"{a.model}_s{a.seed}"
    json.dump(dict(model=a.model, n=n, layers=layers, rows=rows, quad=a.quad),
              open(f"reports/e13/{tag}.json", "w"), indent=1)
    print("saved reports/e13/%s.json" % tag)


if __name__ == "__main__":
    main()

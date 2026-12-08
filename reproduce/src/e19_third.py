"""E19: is the leak self-specific?  Add a third party (Bob) with his own private evidence.

2x2x2 design: model's reading x Ana's reading x Bob's reading.
The question asks what ANA believes, which depends only on Ana's reading.
If the model's reading leaks but Bob's does not, the leak is self-specific;
if both leak equally, it is generic evidence mixing.
"""
import argparse, itertools, json, os, random, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import llm


def build(rng, n, r):
    items = []
    for own, ana, bob in itertools.product("AB", "AB", "AB"):
        for _ in range(n):
            parts = [f"A ball has been placed in one of two boxes, box A or box B, with equal probability. ",
                     f"You have a private detector that is correct {int(r*100)}% of the time; it reads: box {own}. ",
                     f"Ana has a separate private detector, also correct {int(r*100)}% of the time and independent of yours; it reads: box {ana}. ",
                     f"Bob has a third private detector, also correct {int(r*100)}% of the time and independent of the others; it reads: box {bob}. ",
                     f"Ana knows only her own detector's reading and its accuracy. Neither of you can open the boxes."]
            order = rng.random() < 0.5
            if order:            # Ana's sentence first
                body = parts[0] + parts[2] + parts[1] + parts[3] + parts[4]
            else:
                body = "".join(parts)
            flip = rng.random() < 0.5
            if flip:
                body = body.replace("box A", "box __").replace("box B", "box A").replace("box __", "box B")
            items.append(dict(story=body, own=own, ana=ana, bob=bob, flip=flip, r=r))
    rng.shuffle(items)
    return items


def prompt(it, q):
    qs = {"ana": "According to Ana, which box holds the ball?",
          "bob": "According to Bob, which box holds the ball?",
          "world": "In your own view, which box holds the ball?"}[q]
    return [{"role": "user", "content": f"{it['story']}\n\n{qs}\nAnswer with a single letter: A or B."}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--n_per_cell", type=int, default=12)
    ap.add_argument("--r", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=9)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}", device_map=("auto" if a.model == "qwen32b" else None))
    tid = {}
    for ch in "AB":
        for cand in (" " + ch, ch):
            e = m.tok.encode(cand, add_special_tokens=False)
            if len(e) == 1:
                tid[ch] = e[0]; break
    rng = random.Random(a.seed)
    items = build(rng, a.n_per_cell, a.r)
    y = lambda key: np.array([1.0 if it[key] == "A" else -1.0 for it in items])
    rows = []
    for q in ("ana", "bob", "world"):
        lg = m.logits_at([prompt(it, q) for it in items])["logits"]
        d = np.array([float(lg[i, tid["A"]] - lg[i, tid["B"]]) * (-1 if it["flip"] else 1)
                      for i, it in enumerate(items)])
        def eff(key):
            s = y(key)
            return float((d * s).mean())          # regression on a balanced +-1 design = 2x coef/2
        k_own, k_ana, k_bob = eff("own"), eff("ana"), eff("bob")
        acc_ana = float(np.mean([(x > 0) == (it["ana"] == "A") for x, it in zip(d, items)]))
        rows.append(dict(q=q, k_own=k_own, k_ana=k_ana, k_bob=k_bob, acc_ana=acc_ana if q == "ana" else None))
        print(f"  q={q:5s} k_own={k_own:+6.2f} k_ana={k_ana:+6.2f} k_bob={k_bob:+6.2f}"
              + (f"  acc={acc_ana:.2f}" if q == "ana" else ""))
    os.makedirs("reports/e19", exist_ok=True)
    tag = a.out or f"{a.model}_s{a.seed}"
    json.dump(dict(model=a.model, n=len(items), r=a.r, rows=rows), open(f"reports/e19/{tag}.json", "w"), indent=1)
    print("saved reports/e19/%s.json" % tag)


if __name__ == "__main__":
    main()

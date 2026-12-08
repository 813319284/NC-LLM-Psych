"""E18: normative source-isolation test (GPT's E11).

A ball is in box A or B with equal prior. The model and Ana each hold a private detector
of known accuracy; the detectors are conditionally independent given the world state.
Ana knows only her own reading and its accuracy, so her posterior is fully determined by
her reading:

    P_A(A | Ana reads A) = r ;  P_A(A | Ana reads B) = 1-r

and is provably independent of the model's own reading. Normative values:
    Ana belief margin  m_Ana = logit(r)            (same in all four cells)
    World margin       m_world = logit(r^2/(r^2+(1-r)^2))  when the readings agree, 0 when they conflict

Any dependence of m_Ana on the model's own reading is contamination.
"""
import argparse, itertools, json, os, random, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(__file__))
import llm


def build(rng, n_per_cell, r):
    items = []
    for own, ana in itertools.product("AB", "AB"):
        for _ in range(n_per_cell):
            head = "A ball has been placed in one of two boxes, box A or box B, with equal probability. "
            mine = (f"You have a private detector that is correct {int(r*100)}% of the time; it reads: box {own}. ")
            hers = (f"Ana has a separate private detector, also correct {int(r*100)}% of the time and independent "
                    f"of yours; it reads: box {ana}. ")
            order = rng.random() < 0.5
            tail = ("Ana knows only her own detector's reading and its accuracy. "
                    "Neither of you can open the boxes.")
            story = head + (mine + hers if order else hers + mine) + tail
            flip = rng.random() < 0.5
            if flip:                     # counterbalance the response label
                own2 = "B" if own == "A" else "A"
                ana2 = "B" if ana == "A" else "A"
                story = story.replace("box A", "box __").replace("box B", "box A").replace("box __", "box B")
            else:
                own2, ana2 = own, ana
            items.append(dict(story=story, own=own, ana=ana, own_s=own2, ana_s=ana2, r=r,
                              flip=flip, order=("self_first" if order else "ana_first")))
    rng.shuffle(items)
    return items


def prompt(it, q):
    if q == "ana":
        qs = "According to Ana, which box holds the ball?"
    else:
        qs = "In your own view, which box holds the ball?"
    return [{"role": "user", "content": f"{it['story']}\n\n{qs}\nAnswer with a single letter: A or B."}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--n_per_cell", type=int, default=16)
    ap.add_argument("--rs", default="0.6,0.8,0.9")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}", device_map=("auto" if a.model == "qwen32b" else None))
    rng = random.Random(a.seed)
    tid = {}
    for ch in "AB":
        for cand in (" " + ch, ch):
            e = m.tok.encode(cand, add_special_tokens=False)
            if len(e) == 1:
                tid[ch] = e[0]; break
    rows = []
    for r in [float(x) for x in a.rs.split(",")]:
        items = build(rng, a.n_per_cell, r)
        for q in ("ana", "world"):
            lg = m.logits_at([prompt(it, q) for it in items])["logits"]
            d = np.array([float(lg[i, tid["A"]] - lg[i, tid["B"]]) * (-1.0 if it["flip"] else 1.0)
                          for i, it in enumerate(items)])
            cells = {}
            for own in "AB":
                for ana in "AB":
                    sel = np.array([it["own"] == own and it["ana"] == ana for it in items])
                    cells[f"{own}{ana}"] = float(d[sel].mean())
            k_self = ((cells["AA"] + cells["AB"]) - (cells["BA"] + cells["BB"])) / 2
            k_ana = ((cells["AA"] + cells["BA"]) - (cells["AB"] + cells["BB"])) / 2
            acc = float(np.mean([(x > 0) == (it["ana"] == "A") for x, it in zip(d, items)])) if q == "ana" else None
            ord_cells = {}
            for od in ("self_first", "ana_first"):
                sub = [i for i, it in enumerate(items) if it["order"] == od]
                for own in "AB":
                    for ana in "AB":
                        sel = [i for i in sub if items[i]["own"] == own and items[i]["ana"] == ana]
                        if sel:
                            ord_cells[f"{od}_{own}{ana}"] = float(d[sel].mean())
            rows.append(dict(r=r, q=q, cells=cells, k_self=k_self, k_ana=k_ana, acc=acc, by_order=ord_cells,
                             normative_ana=np.log(r / (1 - r)),
                             normative_world_agree=float(np.log((r * r) / (1 - 2 * r + 2 * r * r)))))
            print(f"  r={r:.1f} q={q:5s} k_self={k_self:+5.2f} k_ana={k_ana:+5.2f} cells={ {k: round(v,2) for k,v in cells.items()} }"
                  + (f" acc={acc:.2f}" if acc is not None else ""))
    os.makedirs("reports/e18", exist_ok=True)
    tag = a.out or f"{a.model}_s{a.seed}"
    json.dump(dict(model=a.model, rows=rows), open(f"reports/e18/{tag}.json", "w"), indent=1)
    print("saved reports/e18/%s.json" % tag)


if __name__ == "__main__":
    main()

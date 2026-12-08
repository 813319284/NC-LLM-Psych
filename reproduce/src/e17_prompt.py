"""E17: does adjustment effort modulate contamination?  (prompt-level manipulation)

Four instruction conditions on the same crossed-evidence items:
  base      : the standard question
  adjust    : explicit instruction to consider what Ana could know  -> predicts lower contamination
  speed     : instruction to answer immediately, no deliberation    -> predicts higher contamination
  common    : prime that the model and Ana read the same sources    -> predicts higher contamination
"""
import argparse, json, os, random, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(__file__))
import llm
from e14_contamination import build
from e15_causal_contam import value_ids

COND = {
    "base": "",
    "adjust": " Before answering, think carefully about what Ana could possibly know and what she could not know.",
    "speed": " Answer immediately, without deliberating.",
    "common": " Note that you and Ana generally read the same sources.",
    "neutral": " This item is part of a study of reading comprehension and is presented in its original wording.",
}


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
    ids = value_ids(m.tok, items)
    y_self = np.array([it["self_v"] == it["vA"] for it in items])
    y_other = np.array([it["other_v"] == it["vA"] for it in items])

    rows = {}
    for cond, extra in COND.items():
        msgs = [[{"role": "user", "content":
                  f"{it['story']}{extra}\n\nAccording to Ana, is it {it['vA']} or {it['vB']}?\n"
                  f"Answer with one of the two words."}] for it in items]
        lg = m.logits_at(msgs)["logits"]
        v = np.array([float(lg[i, ids[it["vA"]]] - lg[i, ids[it["vB"]]]) for i, it in enumerate(items)])
        c = {}
        for sa in (0, 1):
            for oa in (0, 1):
                sel = (y_self == bool(sa)) & (y_other == bool(oa))
                c[f"{int(sa)}{int(oa)}"] = float(v[sel].mean())
        comp = (c["11"] + c["01"] - c["10"] - c["00"]) / 2
        cont = (c["11"] + c["10"] - c["01"] - c["00"]) / 2
        acc = float(((v > 0) == y_other).mean())
        rows[cond] = dict(cells=c, comp=comp, cont=cont, ratio=cont / comp if comp else float("nan"), acc=acc)
        print(f"  {cond:7s} comp={comp:+6.2f} cont={cont:+6.2f} ratio={rows[cond]['ratio']:.2f} "
              f"acc={acc:.3f} cells={ {k: round(x,1) for k,x in c.items()} }")
    os.makedirs("reports/e17", exist_ok=True)
    tag = a.out or f"{a.model}_s{a.seed}"
    json.dump(dict(model=a.model, n=len(items), rows=rows), open(f"reports/e17/{tag}.json", "w"), indent=1)
    print("saved reports/e17/%s.json" % tag)


if __name__ == "__main__":
    main()

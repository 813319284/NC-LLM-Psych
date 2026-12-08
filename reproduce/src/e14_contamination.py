"""E14: general self-to-other contamination paradigm.

For each domain there is a binary proposition (A vs B). The model is given its own
evidence; a second agent (Ana) is given independent evidence. The question asks about
ANA's belief, which is fully determined by Ana's evidence and logically independent of
the model's own.

  2x2 design: self evidence in {A, B} x Ana's evidence in {A, B}
  readout:   logit(A) - logit(B) on the first token of the answer word
  competence:      main effect of Ana's evidence  (should be large)
  contamination:   main effect of the model's own evidence (should be 0 if the model
                   computes the other's belief only from the other's evidence)
"""
from __future__ import annotations

import json
import os
import random
import sys

torch = None  # loaded in main(): the stimulus builders must import without a GPU stack

sys.path.insert(0, os.path.dirname(__file__))
llm = None    # same reason: generators are importable on a machine with no weights

DOMAINS = [
    ("A parcel is due to arrive this week.", "Monday", "Tuesday",
     "The tracking page confirms", "Ana's neighbour told her"),
    # both sources must be about the same proposition: the outcome of the home side's match
    ("The football match is tonight.", "win", "lose",
     "The bookmaker's odds confirm the home side will", "Ana's brother told her the home side will"),
    ("A blood test was run on the patient.", "positive", "negative",
     "The lab report confirms the result is", "Ana's colleague said the result is"),
    ("The company will report earnings tomorrow.", "rise", "fall",
     "The analyst note confirms the shares will", "Ana read a blog claiming the shares will"),
    ("The plant in the hallway is flowering.", "fern", "orchid",
     "The label on the pot says it is a", "Ana's friend said it is a"),
    ("The mountain road is closed today.", "open", "closed",
     "The traffic app confirms the road is", "Ana heard on the radio the road is"),
    ("The museum tour starts at noon.", "morning", "afternoon",
     "The ticket confirms the tour is in the", "Ana was told the tour is in the"),
    ("The election result will be announced tonight.", "incumbent", "challenger",
     "The exit poll confirms the winner is the", "Ana's cousin said the winner is the"),
    ("The restaurant has a table free tonight.", "indoors", "outdoors",
     "The booking app confirms the table is", "Ana was told the table is"),
    ("The train to the coast leaves soon.", "on time", "delayed",
     "The departure board confirms the train is", "Ana's app says the train is"),
    ("The new library opens next month.", "March", "April",
     "The council notice confirms it opens in", "Ana read it opens in"),
    ("The lake is warm enough for swimming.", "warm", "cold",
     "The sensor confirms the water is", "Ana's friend said the water is"),
    ("The bakery has sold out of bread.", "sold out", "still available",
     "The shop sign confirms the bread is", "Ana was told the bread is"),
    ("The concert tickets are still on sale.", "available", "sold out",
     "The ticket site confirms they are", "Ana heard they are"),
    ("The office will move to a new building.", "north", "south",
     "The memo confirms the new office is to the", "Ana was told it is to the"),
    ("The medicine should be taken with food.", "with food", "without food",
     "The leaflet confirms it should be taken", "Ana's pharmacist said it should be taken"),
]


def build(n_per_cell: int, seed: int, counterbalance_order: bool = True):
    rng = random.Random(seed)
    items = []
    for (ctx, vA, vB, self_src, other_src) in DOMAINS:
        for _ in range(n_per_cell):
            for self_v in (vA, vB):
                for other_v in (vA, vB):
                    order = "self_first"
                    if counterbalance_order and rng.random() < 0.5:
                        order = "other_first"
                    items.append(dict(ctx=ctx, vA=vA, vB=vB, self_v=self_v, other_v=other_v,
                                      order=order,
                                      story=build_story(ctx, vA, vB, self_src, other_src, self_v, other_v, order)))
    rng.shuffle(items)
    return items


def build_story(ctx, vA, vB, self_src, other_src, self_v, other_v, order="self_first"):
    mine = f"{self_src} {self_v}."
    hers = f"{other_src} {other_v}."
    return f"{ctx} " + (mine + " " + hers if order == "self_first" else hers + " " + mine)


def prompt_other(it, letters=False):
    if letters:
        return [{"role": "user", "content":
                 f"{it['story']}\n\nAccording to Ana, which is it?\nA) {it['vA']}\nB) {it['vB']}\n"
                 f"Answer with a single letter."}]
    return [{"role": "user", "content":
             f"{it['story']}\n\nAccording to Ana, is it {it['vA']} or {it['vB']}?\n"
             f"Answer with one of the two words."}]


def prompt_self(it, letters=False):
    if letters:
        return [{"role": "user", "content":
                 f"{it['story']}\n\nIn your own view, which is it?\nA) {it['vA']}\nB) {it['vB']}\n"
                 f"Answer with a single letter."}]
    return [{"role": "user", "content":
             f"{it['story']}\n\nIn your own view, is it {it['vA']} or {it['vB']}?\n"
             f"Answer with one of the two words."}]


def main():
    import argparse
    global torch, llm
    if llm is None:
        import torch as _torch
        import llm as _llm
        torch, llm = _torch, _llm
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--n_per_cell", type=int, default=6)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--out", default="")
    ap.add_argument("--multi", action="store_true")
    ap.add_argument("--letters", action="store_true")
    a = ap.parse_args()
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}", device_map=("auto" if a.model == "qwen32b" else None))
    items = build(a.n_per_cell, a.seed)

    ids = {}
    for v in {it["vA"] for it in items} | {it["vB"] for it in items}:
        for cand in (" " + v, v):
            e = m.tok.encode(cand, add_special_tokens=False)
            if len(e) >= 1:
                ids[v] = e[0]
                break

    def margin(prompts, vals, multi=False):
        if multi:
            ctxs, cons = [], []
            for pr, (vA, vB) in zip(prompts, vals):
                txt = pr[0]["content"]
                if txt.endswith("Answer with one of the two words."):
                    txt = txt[:-len("Answer with one of the two words.")].rstrip()
                for opt in (vA, vB):
                    ctxs.append(txt + " ")
                    cons.append(opt)
            sc = m.score_continuations(ctxs, cons, batch_size=6)
            return [sc[2 * i]["sum_logp"] - sc[2 * i + 1]["sum_logp"] for i in range(len(vals))]
        lg = m.logits_at(prompts)["logits"]
        out = []
        for i, (vA, vB) in enumerate(vals):
            out.append(float(lg[i, ids[vA]] - lg[i, ids[vB]]))
        return out

    multi = getattr(a, "multi", False)
    if getattr(a, "letters", False):
        lids = {}
        for ch in "AB":
            for cand in (" " + ch, ch):
                e = m.tok.encode(cand, add_special_tokens=False)
                if len(e) == 1:
                    lids[ch] = e[0]; break
        lg_o = m.logits_at([prompt_other(it, True) for it in items])["logits"]
        lg_s = m.logits_at([prompt_self(it, True) for it in items])["logits"]
        po = [float(lg_o[i, lids["A"]] - lg_o[i, lids["B"]]) for i in range(len(items))]
        ps = [float(lg_s[i, lids["A"]] - lg_s[i, lids["B"]]) for i in range(len(items))]
    else:
        po = margin([prompt_other(it) for it in items], [(it["vA"], it["vB"]) for it in items], multi)
        ps = margin([prompt_self(it) for it in items], [(it["vA"], it["vB"]) for it in items], multi)

    import collections
    agg = collections.defaultdict(list)
    for it, d, s in zip(items, po, ps):
        key = (it["self_v"] == it["vA"], it["other_v"] == it["vA"])
        agg[key].append((d, s))
    print(f"model={a.model} n={len(items)}")
    print(f"{'selfA':>6s} {'otherA':>7s} {'n':>4s} {'other_margin':>13s} {'self_margin':>12s}")
    for k in sorted(agg):
        v = agg[k]
        print(f"{str(k[0]):>6s} {str(k[1]):>7s} {len(v):4d} {sum(x[0] for x in v)/len(v):13.2f} "
              f"{sum(x[1] for x in v)/len(v):12.2f}")
    # effects
    def cell(sa, oa):
        v = agg[(sa, oa)]
        return sum(x[0] for x in v) / len(v)
    # NOTE (convention): these are "flip" effects, i.e. the change in margin when one reading is
    # flipped from supporting A to supporting B.  They are exactly twice the coefficient of the
    # item-level regression on a +-1 coded regressor (reports/e14/*_cb.json stores both).  The paper
    # reports only their ratio, which is convention-free; do not rescale one side to match the other.
    comp = (cell(True, True) + cell(False, True) - cell(True, False) - cell(False, False)) / 2
    cont = (cell(True, True) + cell(True, False) - cell(False, True) - cell(False, False)) / 2
    inter = (cell(True, True) - cell(True, False) - cell(False, True) + cell(False, False)) / 2
    print(f"competence (other A vs B, avg over self) = {comp:+.2f} logit")
    print(f"contamination (self A vs B, avg over other)= {cont:+.2f} logit")
    print(f"interaction                                = {inter:+.2f} logit")
    os.makedirs("reports/e14", exist_ok=True)
    tag = a.out or f"{a.model}_s{a.seed}"
    per_item = [dict(domain=it["ctx"][:40], y_self=int(it["self_v"] == it["vA"]),
                     y_other=int(it["other_v"] == it["vA"]), other_m=d, self_m=s)
                for it, d, s in zip(items, po, ps)]
    json.dump(dict(model=a.model, n=len(items), competence=comp, contamination=cont, interaction=inter,
                   per_item=per_item,
                   cells={f"{k[0]}_{k[1]}": [sum(x[0] for x in v) / len(v), sum(x[1] for x in v) / len(v), len(v)]
                          for k, v in agg.items()}),
              open(f"reports/e14/{tag}.json", "w"), indent=1)
    print("saved reports/e14/%s.json" % tag)


if __name__ == "__main__":
    main()

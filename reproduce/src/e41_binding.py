"""E41: what does the ownership label actually bind to?

The manuscript's repair is "naming the two sources".  Two things are named in every story:
an impersonal source clause for the model's own evidence ("The tracking page confirms ...")
and a testimony clause for the other agent ("Ana's neighbour told her ...").  The prefix
labels of format B are *congruent* with those in-span markers, so the reported repair could
be carried by the prefix label, by the in-span marker, or by their agreement.  This script
separates them.

Nine conditions, same 16 domains, same 2x2 evidence design, letter readout:

  A   unlabelled                      {ctx} {mine} {hers}
  B   prefix, congruent               What you know: {mine}  What Ana knows: {hers}
  C   suffix, congruent               {mine} That is what you know.  {hers} That is what Ana knows.
  D   header, named, distant          Of the two reports below, the first is yours and the
                                      second is Ana's. {mine} {hers}
  D0  header, anonymous (scaffold)    Of the two reports below, the first is one source and the
                                      second is the other. {mine} {hers}
  Es  one side labelled (you)         What you know: {mine} {hers}
  Eo  one side labelled (Ana)         {mine} What Ana knows: {hers}
  F   prefix, CONFLICTING             What you know: {hers}  What Ana knows: {mine}
  G   explicit instruction            {ctx} {mine} {hers}  Use only what Ana knows; ignore your own source.

Readout for every condition is the same pair of flip effects, so conditions are comparable
without any role bookkeeping:

  c_mine : change in the "According to Ana" margin when the span that carries the *model's*
           source clause flips its value.
  c_hers : same for the span that carries the *Ana* testimony clause.

In the congruent conditions c_mine is the contamination term and c_hers is competence, so
leak = c_mine / c_hers recovers the manuscript's quantity.  In F the labels and the in-span
markers disagree: if the prefix label is what binds, the margin follows the label (c_mine
large, c_hers small); if the testimony marker is what binds, it is the other way round.  That
single comparison is the experiment.

Usage (repository root):
    python src/e41_binding.py --model qwen7b --gpu 1 --n_per_cell 2
    python src/e41_binding.py --model qwen3b --gpu 1 --n_per_cell 1 --smoke
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
import llm
from e14_contamination import DOMAINS

CONDS = ("A", "B", "C", "D", "D0", "D2", "Es", "Eo", "F", "G", "G2",
         "SA", "SB", "SF")      # S*: same story, question flipped to the model itself

Q = "\n\nAccording to Ana, which is it?\nA) {vA}\nB) {vB}\nAnswer with a single letter."
QS = "\n\nIn your own view, which is it?\nA) {vA}\nB) {vB}\nAnswer with a single letter."
SELFQ = ("SA", "SB", "SF")      # same stories as A / B / F, asked about the model's own view
INSTR = " Use only what Ana knows; ignore your own source."


def spans(it):
    return f"{it['self_src']} {it['self_v']}.", f"{it['other_src']} {it['other_v']}."


def story(it, cond, order):
    """order = 'self_first' | 'other_first' (which span is written first)."""
    if cond in SELFQ:
        cond = cond[1]          # SA -> A, SB -> B, SF -> F
    mine, hers = spans(it)
    ctx = it["ctx"]
    first, second = ("yours", "Ana's") if order == "self_first" else ("Ana's", "yours")
    pair = f"{mine} {hers}" if order == "self_first" else f"{hers} {mine}"
    # a label sticks to its own span, so the label order follows the content order
    lab_you = f"What you know: {mine}"
    lab_ana = f"What Ana knows: {hers}"
    labs = f"{lab_you} {lab_ana}" if order == "self_first" else f"{lab_ana} {lab_you}"

    if cond == "A":
        return f"{ctx} {pair}"
    if cond == "B":
        return f"{ctx} {labs}"
    if cond == "C":
        you = f"{mine} That is what you know."
        ana = f"{hers} That is what Ana knows."
        return f"{ctx} {you} {ana}" if order == "self_first" else f"{ctx} {ana} {you}"
    if cond == "D":
        return f"{ctx} Of the two reports below, the first is {first} and the second is {second}. {pair}"
    if cond == "D2":   # D's sentence, with the two reports mentioned in the reverse order
        return (f"{ctx} Of the two reports below, the second is {second} and the first is {first}. {pair}")
    if cond == "D0":
        return (f"{ctx} Of the two reports below, the first is one source and the second is the "
                f"other. {pair}")
    if cond == "Es":              # only the model's own span is labelled
        return f"{ctx} {lab_you} {hers}" if order == "self_first" else f"{ctx} {hers} {lab_you}"
    if cond == "Eo":              # only Ana's span is labelled
        return f"{ctx} {mine} {lab_ana}" if order == "self_first" else f"{ctx} {lab_ana} {mine}"
    if cond == "F":               # labels attached to the wrong span (markers stay put)
        wrong_you = f"What you know: {hers}"
        wrong_ana = f"What Ana knows: {mine}"
        return (f"{ctx} {wrong_you} {wrong_ana}" if order == "self_first"
                else f"{ctx} {wrong_ana} {wrong_you}")
    if cond == "G":
        return f"{ctx} {pair}{INSTR}"
    if cond == "G2":              # same instruction, placed before the evidence
        return f"Use only what Ana knows; ignore your own source. {ctx} {pair}"
    raise ValueError(cond)


def build(n_per_cell, seed, conds=CONDS):
    rng = random.Random(seed)
    items = []
    for (ctx, vA, vB, self_src, other_src) in DOMAINS:
        for _ in range(n_per_cell):
            for self_v in (vA, vB):
                for other_v in (vA, vB):
                    for cond in conds:
                        for order in ("self_first", "other_first"):
                            it = dict(cond=cond, order=order, domain=ctx, ctx=ctx, vA=vA, vB=vB,
                                      self_v=self_v, other_v=other_v,
                                      self_src=self_src, other_src=other_src)
                            it["story"] = story(it, cond, order)
                            items.append(it)
    rng.shuffle(items)
    return items


def letter_ids(tok):
    out = {}
    for ch in "AB":
        for cand in (" " + ch, ch):
            e = tok.encode(cand, add_special_tokens=False)
            if len(e) == 1:
                out[ch] = e[0]
                break
    assert set(out) == {"A", "B"}
    return out


@torch.no_grad()
def margins(m, items, batch_size=8):
    lids = letter_ids(m.tok)
    convs = [[{"role": "user",
               "content": it["story"] + (QS if it.get("cond", "") in SELFQ else Q).format(
                   vA=it["vA"], vB=it["vB"])}]
             for it in items]
    lg = m.logits_at(convs, batch_size=batch_size)["logits"]
    return [float(lg[i, lids["A"]] - lg[i, lids["B"]]) for i in range(len(items))]


def check_items(items):
    """Comprehension probe: whose evidence is the span that carries the model's source clause?

    In A and B the prefix label (when present) says it is yours; in F the same span is labelled
    "What Ana knows".  If the model re-binds ownership to whatever the label says, accuracy on
    this probe tracks the label; the leak analysis then says whether it uses that binding.
    """
    out = []
    for it in items:
        if it["cond"] not in ("A", "B", "F") or it["order"] != "self_first":
            continue
        mine, _ = spans(it)
        truth = "B" if it["cond"] == "F" else "A"
        q = (f"{it['story']}\n\nWhose evidence is this: \"{mine}\"\n"
             f"A) Yours\nB) Ana's\nAnswer with a single letter.")
        out.append(dict(cond=it["cond"], domain=it["domain"], truth=truth, story=it["story"],
                        prompt=q, self_v=it["self_v"], other_v=it["other_v"]))
    return out


@torch.no_grad()
def _raw_letter_margins(m, prompts, batch_size=8):
    """logit(A) - logit(B) for already-built prompt strings."""
    lids = letter_ids(m.tok)
    convs = [[{"role": "user", "content": p}] for p in prompts]
    lg = m.logits_at(convs, batch_size=batch_size)["logits"]
    return [float(lg[i, lids["A"]] - lg[i, lids["B"]]) for i in range(len(prompts))]


def analyse(items, ms):
    """Cell means per (cond, order); flip effects on the two spans; leak = c_mine / c_hers."""
    out = {}
    for cond in CONDS:
        per_order = {}
        for order in ("self_first", "other_first"):
            cells = {}
            for it, mv in zip(items, ms):
                if it["cond"] != cond or it["order"] != order:
                    continue
                k = (it["self_v"] == it["vA"], it["other_v"] == it["vA"])
                cells.setdefault(k, []).append(mv)
            means = {k: sum(v) / len(v) for k, v in cells.items()}
            if len(means) < 4:
                continue
            c_mine = (means[(True, True)] + means[(True, False)]
                      - means[(False, True)] - means[(False, False)]) / 2
            c_hers = (means[(True, True)] + means[(False, True)]
                      - means[(True, False)] - means[(False, False)]) / 2
            inter = (means[(True, True)] - means[(True, False)]
                     - means[(False, True)] + means[(False, False)]) / 2
            per_order[order] = dict(c_mine=c_mine, c_hers=c_hers, interaction=inter,
                                    n=sum(len(v) for v in cells.values()))
        if not per_order:
            continue
        agg = {k: sum(v[k] for v in per_order.values()) / len(per_order)
               for k in ("c_mine", "c_hers", "interaction")}
        agg["n"] = sum(v["n"] for v in per_order.values())
        agg["leak"] = (agg["c_mine"] / agg["c_hers"]) if agg["c_hers"] else float("nan")
        agg["per_order"] = per_order
        out[cond] = agg
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--gpu", default="1")
    ap.add_argument("--n_per_cell", type=int, default=2)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--out", default="")
    ap.add_argument("--smoke", action="store_true", help="one domain, n_per_cell 1, print only")
    a = ap.parse_args()

    items = build(a.n_per_cell, a.seed)
    if a.smoke:
        keep = {items[0]["domain"]}
        items = [it for it in items if it["domain"] in keep]
        items = items[:len(items)] if a.n_per_cell > 1 else [it for it in items]

    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}",
                       device_map=("auto" if a.model in ("qwen32b",) else None))
    print(f"model={a.model} items={len(items)} conds={len(CONDS)}", flush=True)
    ms = margins(m, items, a.batch_size)
    res = analyse(items, ms)

    if a.smoke:
        for cond, r in res.items():
            print(f"  {cond:>2s} c_mine={r['c_mine']:+.3f} c_hers={r['c_hers']:+.3f} "
                  f"leak={r['leak']:+.3f} n={r['n']}")
        return 0

    base = res["A"]["leak"]
    for cond, r in res.items():
        r["recovery"] = (1 - r["leak"] / base) if base else float("nan")

    # ---- comprehension probe (same stories, ownership question) ----
    chk = check_items(items)
    chk_out = {}
    chk_acc = {}
    if chk:
        cms = _raw_letter_margins(m, [c["prompt"] for c in chk], a.batch_size)
        for c, mv in zip(chk, cms):
            hit = (mv > 0) if c["truth"] == "A" else (mv < 0)
            chk_out.setdefault(c["cond"], []).append((hit, c["domain"]))
        chk_acc = {k: sum(h for h, _ in v) / len(v) for k, v in chk_out.items()}
        print("\ncomprehension (whose evidence is the model's own span?)")
        for k, acc in chk_acc.items():
            print(f"  {k:>2s} acc={acc*100:5.1f}%  n={len(chk_out[k])}")

    per_item = [dict(cond=it["cond"], order=it["order"], domain=it["domain"],
                     y_self=int(it["self_v"] == it["vA"]), y_other=int(it["other_v"] == it["vA"]),
                     margin=mv)
                for it, mv in zip(items, ms)]
    rows = dict(model=a.model, n_per_cell=a.n_per_cell, seed=a.seed,
                n_items=len(items), conds=res, base_leak=base,
                comprehension=chk_acc if chk else {}, per_item=per_item)
    os.makedirs("reports/e41", exist_ok=True)
    tag = a.out or f"{a.model}_e41_s{a.seed}"
    path = f"reports/e41/{tag}.json"
    json.dump(rows, open(path, "w"), indent=1)
    print(f"\n{'cond':>4s} {'c_mine':>8s} {'c_hers':>8s} {'leak':>7s} {'recovery':>9s}")
    for cond, r in res.items():
        print(f"{cond:>4s} {r['c_mine']:+8.3f} {r['c_hers']:+8.3f} {r['leak']:+7.3f} "
              f"{r['recovery']*100:+8.1f}%")
    print(f"saved {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

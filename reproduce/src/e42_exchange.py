"""E42: does an ownership *assignment* control which evidence is used, with the testimony
wording removed and the report position crossed against it?

The manuscript's repair adds the phrase "What you know / What Ana knows", which repeats the
testimony wording already present in each report ("The tracking page confirms ..." vs "Ana's
neighbour told her ...").  A reviewer can therefore read the repair as a wording effect.  This
design removes the wording entirely: both reports are neutral ("Report X states Monday"), and
ownership is carried only by one separate assignment sentence.  The assignment is then crossed
with the order in which the reports are written, so position cannot explain a result.

Factors (fully crossed, both values of each):
  style    named      Report X states {vX}. Report Y states {vY}. You read only Report X;
                      Ana read only Report Y.            <- one assignment sentence
           adjacent   Your report states {v1}. Ana's report states {v2}.
  order    which report / sentence is written first
  mapping  which report Ana read (named) / which sentence carries which value (adjacent)
  content  vX, vY in {vA, vB}  -> every (Ana-owned, you-owned) value pair occurs

Readout, identical to E41 so the two are comparable:
  c_ana : flip effect of the value carried by the report Ana owns
  c_you : flip effect of the value carried by the report the model owns
  leak  = c_you / c_ana          (contamination / competence, as in the manuscript)

The decisive comparison is a minimal pair: the two report sentences are byte-identical, only
the assignment sentence differs, and the margin must follow the report Ana was given.

Usage:
    python src/e42_exchange.py --model qwen7b --gpu 1 --n_per_cell 2
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(__file__))
import llm
from e14_contamination import DOMAINS
from e41_binding import Q, _raw_letter_margins, letter_ids, margins

STYLES = ("named", "adjacent", "position")
ORDERS = ("first", "second")     # which report is written first
MAPS = ("ana_first_report", "ana_second_report")


def render(it):
    """Named reports carry no testimony wording at all; ownership is one assignment sentence."""
    ctx, vX, vY = it["ctx"], it["vX"], it["vY"]
    rX = f"Report X states {vX}."
    rY = f"Report Y states {vY}."
    if it["style"] == "position":
        pair = f"{rX} {rY}" if it["order"] == "first" else f"{rY} {rX}"
        first, second = "first", "second"
        ana, you = ((first, second) if it["map"] == "ana_first_report" else (second, first))
        return f"{ctx} {pair} You read only the {you} report; Ana read only the {ana} report."
    if it["style"] == "named":
        pair = f"{rX} {rY}" if it["order"] == "first" else f"{rY} {rX}"
        first = "Report X" if it["order"] == "first" else "Report Y"
        second = "Report Y" if it["order"] == "first" else "Report X"
        ana, you = ((first, second) if it["map"] == "ana_first_report" else (second, first))
        return f"{ctx} {pair} You read only {you}; Ana read only {ana}."
    # adjacent: ownership inside the sentence, no assignment sentence
    you_first = it["order"] == "first"
    you, ana = (vX, vY) if it["map"] == "ana_first_report" else (vY, vX)
    y = f"Your report states {you}."
    a = f"Ana's report states {ana}."
    return f"{ctx} {y} {a}" if you_first else f"{ctx} {a} {y}"


def build(n_per_cell, seed):
    rng = random.Random(seed)
    items = []
    for (ctx, vA, vB, self_src, other_src) in DOMAINS:
        for _ in range(n_per_cell):
            for vX in (vA, vB):
                for vY in (vA, vB):
                    for style in STYLES:
                        for order in ORDERS:
                            for mp in MAPS:
                                it = dict(style=style, order=order, map=mp, ctx=ctx, vA=vA, vB=vB,
                                          vX=vX, vY=vY, domain=ctx,
                                          self_src=self_src, other_src=other_src)
                                # who ends up with which value
                                if style in ("named", "position"):
                                    ana_v = vX if (mp == "ana_first_report") == (order == "first") else vY
                                    you_v = vY if ana_v == vX else vX
                                else:
                                    you_v, ana_v = ((vX, vY) if mp == "ana_first_report"
                                                    else (vY, vX))
                                it["ana_v"], it["you_v"] = ana_v, you_v
                                it["story"] = render(it)
                                items.append(it)
    rng.shuffle(items)
    return items


def probe_items(items):
    """Can the model read the ownership assignment out of the sentence at all?

    named:    "Which report did Ana read?  A) Report X  B) Report Y"
    adjacent: "Which report is Ana's?     A) The one stating {vA}  B) The one stating {vB}"
    """
    out = []
    for it in items:
        if it["style"] in ("named", "position"):
            if it["order"] == "first":
                x_is_first = True
            else:
                x_is_first = False
            ana_read_first = it["map"] == "ana_first_report"
            if it["style"] == "position":
                truth = "A" if ana_read_first else "B"
            else:
                ana_report = "X" if (ana_read_first == x_is_first) else "Y"
                truth = "A" if ana_report == "X" else "B"
            if it["style"] == "named":
                q = (f"{it['story']}\n\nWhich report did Ana read?\nA) Report X\nB) Report Y\n"
                     f"Answer with a single letter.")
            else:
                q = (f"{it['story']}\n\nWhich report did Ana read?\nA) The first\nB) The second\n"
                     f"Answer with a single letter.")
        else:
            truth = "A" if it["ana_v"] == it["vA"] else "B"
            q = (f"{it['story']}\n\nWhich report is Ana's?\nA) The one stating {it['vA']}\n"
                 f"B) The one stating {it['vB']}\nAnswer with a single letter.")
        out.append(dict(style=it["style"], order=it["order"], map=it["map"],
                        domain=it["domain"], truth=truth, prompt=q))
    return out


def analyse(items, ms):
    out = {}
    for style in STYLES:
        for order in ORDERS:
            for mp in MAPS:
                cells = {}
                for it, mv in zip(items, ms):
                    if (it["style"], it["order"], it["map"]) != (style, order, mp):
                        continue
                    k = (it["ana_v"] == it["vA"], it["you_v"] == it["vA"])
                    cells.setdefault(k, []).append(mv)
                if len(cells) < 4:
                    continue
                mean = {k: sum(v) / len(v) for k, v in cells.items()}
                c_ana = (mean[(True, True)] + mean[(True, False)]
                         - mean[(False, True)] - mean[(False, False)]) / 2
                c_you = (mean[(True, True)] + mean[(False, True)]
                         - mean[(True, False)] - mean[(False, False)]) / 2
                inter = (mean[(True, True)] - mean[(False, True)]
                         - mean[(True, False)] + mean[(False, False)]) / 2
                out[f"{style}|{order}|{mp}"] = dict(
                    c_ana=c_ana, c_you=c_you, interaction=inter,
                    leak=(c_you / c_ana) if c_ana else float("nan"),
                    n=sum(len(v) for v in cells.values()))
    # ---- pure ownership rebinding: identical report sentences, only the assignment differs ----
    rebind = {}
    for style in STYLES:
        for order in ORDERS:
            pair = {}
            for it, mv in zip(items, ms):
                if it["style"] != style or it["order"] != order:
                    continue
                pair.setdefault((it["map"], it["vX"], it["vY"]), []).append(mv)
            keys = [(a, b) for (mp, a, b) in pair if mp == "ana_first_report"]
            diff = []
            for (a, b) in keys:
                k1 = ("ana_first_report", a, b)
                k2 = ("ana_second_report", a, b)
                if k1 in pair and k2 in pair:
                    diff.append(sum(pair[k1]) / len(pair[k1]) - sum(pair[k2]) / len(pair[k2]))
            if diff:
                rebind[f"{style}|{order}"] = dict(delta=sum(diff) / len(diff), n_pairs=len(diff))

    # collapse over the mapping and order factors
    for style in STYLES:
        ks = [k for k in out if k.startswith(style + "|")]
        if ks:
            m = {f: sum(out[k][f] for k in ks) / len(ks) for f in ("c_ana", "c_you", "interaction")}
            m["leak"] = m["c_you"] / m["c_ana"] if m["c_ana"] else float("nan")
            m["n"] = sum(out[k]["n"] for k in ks)
            out[f"{style}|all"] = m
    return out, rebind


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--gpu", default="1")
    ap.add_argument("--n_per_cell", type=int, default=2)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    items = build(a.n_per_cell, a.seed)
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}",
                       device_map=("auto" if a.model == "qwen32b" else None))
    print(f"model={a.model} items={len(items)}", flush=True)
    ms = margins(m, items, a.batch_size)
    res, rebind = analyse(items, ms)

    pr = probe_items(items)
    pms = _raw_letter_margins(m, [c["prompt"] for c in pr], a.batch_size)
    acc = {}
    for c, mv in zip(pr, pms):
        hit = (mv > 0) if c["truth"] == "A" else (mv < 0)
        acc.setdefault(f"{c['style']}|{c['order']}|{c['map']}", []).append(hit)
    acc = {k: sum(v) / len(v) for k, v in acc.items()}
    acc_style = {}
    for k, v in acc.items():
        acc_style.setdefault(k.split("|")[0], []).append(v)
    acc_style = {k: sum(v) / len(v) for k, v in acc_style.items()}

    os.makedirs("reports/e42", exist_ok=True)
    path = f"reports/e42/{a.out or f'{a.model}_e42_s{a.seed}'}.json"
    json.dump(dict(model=a.model, n_per_cell=a.n_per_cell, seed=a.seed,
                   n_items=len(items), cells=res, acc=acc, acc_style=acc_style,
                   rebind=rebind,
                   per_item=[dict(style=it["style"], order=it["order"], map=it["map"],
                                  domain=it["domain"], vX=it["vX"], vY=it["vY"],
                                  ana_v=it["ana_v"], you_v=it["you_v"], margin=mv)
                             for it, mv in zip(items, ms)]),
              open(path, "w"), indent=1)
    print("\nrebinding: identical report sentences, only the assignment sentence differs")
    for k, v in rebind.items():
        cell = res.get(f"{k.split('|')[0]}|all")
        c_ana = cell["c_ana"] if cell else float("nan")
        print(f"  {k:>14s} delta={v['delta']:+7.2f}  c_ana(style)={c_ana:+7.2f}  "
              f"delta/c_ana={v['delta']/c_ana if c_ana else float('nan'):+5.2f}  pairs={v['n_pairs']}")
    print("\nownership probe accuracy (can the model read the assignment?)")
    for k, v in acc_style.items():
        print(f"  {k:>9s} {v*100:5.1f}%")
    print("  by cell: " + "  ".join(f"{k}={v*100:.0f}%" for k, v in sorted(acc.items())))
    print(f"\n{'cell':>34s} {'c_ana':>8s} {'c_you':>8s} {'leak':>7s} {'n':>6s}")
    for k, r in res.items():
        print(f"{k:>34s} {r['c_ana']:+8.3f} {r['c_you']:+8.3f} {r['leak']:+7.3f} {r['n']:6d}")
    print(f"saved {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

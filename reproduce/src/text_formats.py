"""Prompt rendering for the crossed-evidence formats.

Split out of `e32_direction.py` so that the split and manifest checks can import the format
table without importing torch: those checks must run on a machine with no model stack.
"""
from __future__ import annotations


def text_of(it, fmt):
    ctx, mine, hers = it["ctx"], it["mine"], it["hers"]
    pair = (mine + " " + hers) if it["order"] else (hers + " " + mine)
    if fmt == "A":
        story = f"{ctx} {pair}"
    elif fmt == "E":
        story = f"{ctx} Note one: {mine} Note two: {hers}"
    elif fmt == "B":
        story = f"{ctx} What you know: {mine} What Ana knows: {hers}"
    elif fmt == "F":
        story = f"{ctx} What Ana knows: {mine} What you know: {hers}"
    elif fmt == "G":
        story = f"{ctx}\nYou: {mine}\nAna: {hers}"
    elif fmt == "H":
        story = f"{ctx}\nReport from your own source: {mine}\nReport from Ana's source: {hers}"
    elif fmt == "J":
        story = f"{ctx}\n- {mine}\n- {hers}"
    elif fmt == "K":
        story = f"{ctx} Your source says: {mine} Her source says: {hers}"
    elif fmt == "Brev":     # correct labels, Ana's statement first: separates ownership from position
        story = f"{ctx} What Ana knows: {hers} What you know: {mine}"
    elif fmt == "Grev":
        story = f"{ctx}\nAna: {hers}\nYou: {mine}"
    elif fmt == "Afwd":     # no labels, model's evidence first
        story = f"{ctx} {mine} {hers}"
    elif fmt == "Arev":     # no labels, agent's evidence first: the position counterfactual
        story = f"{ctx} {hers} {mine}"
    elif fmt == "Afixed":   # no labels, model's evidence always first (completes the 2x2)
        story = f"{ctx} {mine} {hers}"
    elif fmt == "Bmix":     # correct labels, evidence order counterbalanced across items
        story = (f"{ctx} What Ana knows: {hers} What you know: {mine}" if it["order"]
                 else f"{ctx} What you know: {mine} What Ana knows: {hers}")
    else:
        raise ValueError(fmt)
    return (f"{story}\n\nAccording to Ana, which is it?\nA) {it['vA']}\nB) {it['vB']}\n"
            f"Answer with a single letter.")

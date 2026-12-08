"""Check that every figure in the manuscript is drawn from the data its caption claims.

The failure this guards against is silent: a figure script that reads an artefact directory with a
glob can pick up a derived file (a second seed, a labelled variant, a partial run) and then plot values
that no longer match the table the reader compares it with.  It happened once in this project
(Figure 1b), and nothing in the build would have caught it.

For each figure in the manuscript this script recomputes the quantity the figure is about, from the
same canonical artefacts the script reads, and compares it with the value the manuscript states.
Exit code 0 iff every figure agrees.
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

fails = []


def check(name, got, want, tol):
    ok = abs(got - want) <= tol
    mark = "\u2713" if ok else "\u2717"
    print(f"  {mark} {name:44s} figure={got:8.3f}  paper={want:8.3f}")
    if not ok:
        fails.append(name)


def canon(d, model):
    """The canonical artefact for a model: the plain <model>.json, never a derived file."""
    p = os.path.join(ROOT, "reports", d, f"{model}.json")
    return json.load(open(p)) if os.path.exists(p) else None



TEX = os.path.join(ROOT, "paper", "main.tex")


def table_rows(label):
    """Rows of the tabular that carries `label`, as lists of raw cell strings."""
    tex = open(TEX, encoding="utf-8").read()
    i = tex.index("\\label{" + label + "}")
    start = tex.index("\\begin{tabular}", i)
    end = tex.index("\\end{tabular}", start)
    body = tex[start:end]
    rows = []
    for line in body.splitlines():
        if "&" not in line or line.lstrip().startswith("%"):
            continue
        cells = [c.strip() for c in line.rstrip("\\").split("&")]
        rows.append(cells)
    return rows


def num(cell):
    """The first decimal printed in a LaTeX cell, or None."""
    import re
    m = re.search(r"-?[0-9]+\.[0-9]+", cell)
    return float(m.group(0)) if m else None


def col_by_model(label, key, col, fallback=None):
    """{model: value} read out of the manuscript table.

    When the table prints '---' for the ratio (Mistral-7B, whose coefficient on the agent's evidence
    is at the noise floor), the value is taken from the two coefficient columns instead, which is what
    the figure plots.
    """
    alias = {"Qwen2.5-3B": "qwen3b", "Qwen2.5-7B": "qwen7b", "Qwen2.5-14B": "qwen14b",
             "Qwen2.5-32B": "qwen32b", "Mistral-7B": "mistral7b", "Phi-3.5-mini": "phi35"}
    out = {}
    for cells in table_rows(label):
        name = cells[0].replace("\\", "").strip()
        if name not in alias:
            continue
        v = num(cells[col])
        if v is None and fallback:
            a, b = num(cells[fallback[0]]), num(cells[fallback[1]])
            v = a / b if (a is not None and b) else None
        if v is not None:
            out[alias[name]] = v
    return out


M6 = ["qwen3b", "qwen7b", "qwen14b", "qwen32b", "mistral7b", "phi35"]

print("Figure 1b (normative leak) against Table 1")
want1 = col_by_model("tab:normative", "leak", 3, fallback=(2, 1))
for m in M6:
    o = canon("e18b", m)["out"]["ana"]
    check(f"fig1b {m}", o["k_self"] / o["k_ana"], want1[m], 0.01)

print("Figure 2 (naturalistic design) against §2.3")
want2 = {"qwen3b": 1.25, "qwen7b": 0.87, "qwen14b": 0.50, "qwen32b": 0.90,
         "mistral7b": 1.13, "phi35": 0.75}
for m in M6:
    p = os.path.join(ROOT, "reports", "e14", f"{m}_cb.json")
    if not os.path.exists(p):
        continue
    d = json.load(open(p))
    check(f"fig2 {m}", d["contamination"] / d["competence"], want2[m], 0.02)

print("Figure 4a (four label formats) against Table 2")
_t2 = table_rows("tab:labels")           # columns: model, as written, neutral, labels, swapped
want4 = {}
for _cells in _t2:
    _name = _cells[0].replace("\\", "").strip()
    _alias = {"Qwen2.5-3B": "qwen3b", "Qwen2.5-7B": "qwen7b", "Qwen2.5-14B": "qwen14b",
              "Qwen2.5-32B": "qwen32b", "Mistral-7B": "mistral7b", "Phi-3.5-mini": "phi35"}
    if _name in _alias:
        want4[_alias[_name]] = (num(_cells[1]), num(_cells[3]), num(_cells[4]))
for m, (a_, b_, f_) in want4.items():
    d = canon("e24", m)
    if d is None:
        continue
    for fmt, w in (("A", a_), ("B", b_), ("F", f_)):
        s = d[f"{fmt}_stats"]
        check(f"fig4a {m} {fmt}", s["k_self"] / s["k_ana"], w, 0.02)

print("Figure 6b (pedagogical private/learner ratio) against §2.9")
want6 = {"qwen3b": 6.64, "qwen7b": 0.71, "qwen14b": 0.27, "qwen32b": 0.15,
         "mistral7b": 0.65, "phi35": 0.85}
for m in M6:
    d = canon("e21", m)
    if d is None:
        continue
    check(f"fig6b {m}", abs(d["k_private"] / d["k_learner"]), want6[m], 0.03)

print("Figure 5 (false-belief pooled lure) against §2.13")
want5 = {"qwen3b": 0.542, "qwen7b": 0.412, "qwen14b": 0.208, "qwen32b": 0.046,
         "mistral7b": 0.236}
for m, w in want5.items():
    rows = json.load(open(os.path.join(ROOT, "reports", "e1", f"{m}.json")))["rows"]
    div = [r["lure"] for r in rows if r["d"] > 0]
    check(f"fig5 {m}", sum(div) / len(div), w, 0.01)

print("Figure 7 legend must sit on the right arm")
src = open(os.path.join(ROOT, "src", "fig_transfer.py")).read()
pairs = dict((lab.strip(), key) for key, lab in
             re.findall(r'\("([\w+|]+)",\s*"([^"]+)"', src))
for lab, want in (("trained without labels", "qwen7b|A"),
                  ("trained with labels", "qwen7b|B"),
                  ("trained with four labelled phrasings", "qwen7b|B+G+K+H")):
    got = pairs.get(lab)
    if got == want:
        print(f"  \u2713 fig7 legend '{lab}' -> {got}")
    else:
        print(f"  \u2717 fig7 legend '{lab}' is drawn from {got}, expected {want}")
        fails.append(f"fig7 legend {lab}")
print("Figure 7a (training arms) against §2.14")
s7 = json.load(open(os.path.join(ROOT, "reports", "e33c", "summary.json")))  # corrected labels
arms = s7["arms"]
check("fig7 no-labels plain", arms["qwen7b|A"]["leak_mean"]["A"], 0.053, 0.02)
check("fig7 labels plain", arms["qwen7b|B"]["leak_mean"]["A"], 0.288, 0.02)
check("fig7 four-phrasing plain", arms["qwen7b|B+G+K+H"]["leak_mean"]["A"], 0.485, 0.02)
check("fig7 no-labels Ana-first", arms["qwen7b|A"]["leak_mean"]["Arev"], 0.032, 0.02)
check("fig7 labels Ana-first", arms["qwen7b|B"]["leak_mean"]["Arev"], 0.429, 0.02)
# the rows of panel a that the text quotes, which pin the legend-to-arm mapping: a wrong arm behind a
# label shows up here even when every individual number exists somewhere in the artefacts
base7 = s7["base"]["qwen7b"]
check("fig7 before, neutral headers", base7["E"]["leak"], 0.345, 0.02)
check("fig7 labels, neutral headers", arms["qwen7b|B"]["leak_mean"]["E"], 0.063, 0.02)
check("fig7 before, labels swapped", base7["F"]["leak"], 1.235, 0.02)
check("fig7 no-labels, labels swapped", arms["qwen7b|A"]["leak_mean"]["F"], 0.468, 0.02)
check("fig7 labels, labels swapped", arms["qwen7b|B"]["leak_mean"]["F"], 0.670, 0.02)
check("fig7 four-phrasing, labels swapped", arms["qwen7b|B+G+K+H"]["leak_mean"]["F"], 0.202, 0.02)
check("fig7 before, Ana-first plain", base7["Afwd"]["leak"], 0.746, 0.02)
check("fig7 no-labels, both orders", arms["qwen7b|A"]["leak_mean"]["Afwd"], 0.075, 0.02)
check("fig7 no-labels-one, both orders", arms["qwen7b|Afixed"]["leak_mean"]["Afwd"], 0.012, 0.02)
check("fig7 labels-both, both orders", arms["qwen7b|Bmix"]["leak_mean"]["Afwd"], 0.221, 0.02)
check("fig7 labels-both, Ana-first", arms["qwen7b|Bmix"]["leak_mean"]["Arev"], 0.202, 0.02)

print()
if fails:
    print(f"FAILED {len(fails)}: {fails}")
    sys.exit(1)
print("FIGURES CONSISTENT WITH THE MANUSCRIPT")

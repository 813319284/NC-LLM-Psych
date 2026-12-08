"""Bind a quoted number to the experiment, model and condition it came from.

`check_text_numbers.py` asks whether a decimal exists *somewhere* in `reports/`. That net cannot see
the failure this gate targets, which is the one the reviewer found three times: a sentence keeps an
earlier version of a table cell while the table itself has moved on, and the stale value is still a
real number because it belongs to another cell, another model or another version of the same run.

Rule: for a fixed list of sentences, every number the sentence is *supposed* to quote is recomputed
from the artefact that produces it -- (experiment, model, condition) -> quantity -- and must appear in
that sentence's own paragraph. The expected values are read from the artefacts at run time, so a
regenerated artefact moves the gate with it instead of silently disagreeing with the text.

Exit code 0 iff every binding holds.
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
fails = []


def ok(msg):
    print(f"  \u2713 {msg}")


def bad(msg):
    print(f"  \u2717 {msg}")
    fails.append(msg)


def load(*parts):
    return json.load(open(os.path.join(ROOT, "reports", *parts)))


def decimals(text):
    return [float(x) for x in re.findall(r"-?\d+\.\d+", text)]


def paragraph_of(text, anchor):
    """The paragraph (blank-line delimited block) that carries the anchor.

    Both sides are whitespace-normalised first: the .tex wraps at 100 columns, so a sentence that
    spans a line break would otherwise be reported as a missing anchor.  A blank line becomes two
    spaces under that mapping, so the blocks are recovered by splitting on runs of whitespace --
    which is also why the result is length-checked: a paragraph that swallowed the whole document
    would make every binding vacuously true.
    """
    flat_anchor = re.sub(r"\s+", " ", anchor)
    paras = re.split(r"\s{2,}", text)
    for para in paras:
        if flat_anchor in re.sub(r"\s+", " ", para):
            if len(para) > 2500:
                return "__TOO_LONG__" + para[:50]
            return para
    return None


def leak(d, cond):
    s = d[f"{cond}_stats"]
    return s["k_self"] / s["k_ana"]


def bind(text, anchor, label, expected, tol=0.006):
    """Every expected value must appear in the anchor's paragraph, at the printed rounding."""
    para = paragraph_of(text, anchor)
    if para is None:
        bad(f"{label}: anchor not found -- {anchor[:48]!r}")
        return
    got = decimals(para)
    missing = [v for v in expected
               if not any(abs(v - g) <= tol for g in got)]
    if missing:
        bad(f"{label}: paragraph quotes {sorted(set(round(g, 2) for g in got))[:14]}, "
            f"artefact says {sorted(round(v, 3) for v in expected)}")
    else:
        ok(f"{label}: {', '.join(f'{v:.2f}' for v in expected)} bound to their cells")


def main():
    main_tex = open(os.path.join(ROOT, "paper", "main.tex"), encoding="utf-8").read()
    si_tex = open(os.path.join(ROOT, "paper", "supplementary.tex"), encoding="utf-8").read()

    print("naturalistic accuracy range against Supplementary Table S1")
    import numpy as np
    accs = []
    for m in ("qwen3b", "qwen7b", "qwen14b", "qwen32b", "mistral7b", "phi35"):
        pi = load("e14", f"{m}_cb.json")["per_item"]
        # the sign call the tables use: the margin's sign names the answer, a zero margin names B
        accs.append(float(np.mean([(r["other_m"] > 0) == (r["y_other"] == 1) for r in pi])))
    bind(main_tex, "The answers are often right",
         "S1 accuracy range (rounded to two places)",
         [round(min(accs), 2), round(max(accs), 2)])

    print("Table 2 cells: neutral headers and labels, three models")
    for m, name in (("qwen7b", "7B"), ("qwen32b", "32B"), ("qwen14b", "14B")):
        d = load("e24", f"{m}.json")
        bind(main_tex, "Neutral headers, which segment the text",
             f"Table 2 {name} neutral / labels",
             [round(leak(d, "E"), 2), round(leak(d, "B"), 2)])

    print("Discussion: the two exchanged-label maxima")
    f24 = max(leak(load("e24", f"{m}.json"), "F") for m in
              ("qwen3b", "qwen7b", "qwen14b", "qwen32b", "mistral7b", "phi35"))
    e41 = load("e41", "summary.json")
    f41 = max(v["conds"]["F"]["leak"] for v in e41.values() if "conds" in v)
    bind(main_tex, "when the two labels are exchanged", "Table 2 maximum exchanged-label ratio",
         [round(f24, 2)])
    bind(main_tex, "when the two labels are exchanged", "Table S9 maximum exchanged-label ratio",
         [round(f41, 2)])

    print("instruction conditions against Supplementary Table S2")
    s2 = re.search(r"\\label\{tab:S2\}(.*?)\\end\{tabular\}", si_tex, re.S).group(1)
    rows = {}
    model = None
    for line in s2.splitlines():
        cells = [c.strip() for c in line.rstrip("\\").split("&")]
        if len(cells) < 5 or "ratio" in line or "midrule" in line:
            continue
        name = re.sub(r"\\[a-zA-Z]+|[{}$]", "", cells[0]).strip()
        if name:
            model = name
        cond = re.sub(r"\\[a-zA-Z]+|[{}$]", "", cells[1]).strip()
        try:
            ratio = float(re.sub(r"[^0-9.\-]", "", cells[4]))
        except ValueError:
            continue
        rows[(model, cond)] = ratio
    seven = [rows[k] for k in rows if k[0].startswith("Qwen2.5-7B")]
    fourteen = [rows[k] for k in rows if k[0].startswith("Qwen2.5-14B")]
    bind(main_tex, "the contamination ratio is",
         "S2 Qwen2.5-7B five conditions",
         [round(rows[("Qwen2.5-7B", c)], 2) for c in ("base", "neutral", "adjust", "speed", "common")])
    bind(main_tex, "the contamination ratio is",
         "S2 Qwen2.5-14B span and its baseline",
         [round(min(fourteen), 2), round(max(fourteen), 2), round(rows[("Qwen2.5-14B", "base")], 2)])
    bind(si_tex, "Instruction does not supply the boundary",
         "SI instruction section against the same table",
         [round(min(seven + fourteen), 2), round(max(seven + fourteen), 2)])

    print("E42 against the aligned artefact (six core checkpoints, then OLMo)")
    al = load("e42", "align_summary.json")
    core = ["qwen3b", "qwen7b", "qwen14b", "qwen32b", "mistral7b", "phi35"]
    named = [al[m]["named"]["ratio"] for m in core]
    posn = [al[m]["position"]["ratio"] for m in core]
    bind(main_tex, "An assignment that is supplied is used",
         "E42 named assignment, six core checkpoints",
         [round(min(named), 2), round(max(named), 2)])
    bind(main_tex, "An assignment that is supplied is used",
         "E42 position assignment, six core checkpoints",
         [round(min(posn), 2), round(max(posn), 2)])
    bind(si_tex, "The exchange manipulation swaps",
         "SI §10: six core checkpoints plus the OLMo value",
         [round(min(named), 2), round(max(named), 2), round(al["olmo7b"]["named"]["ratio"], 2)])

    print("provenance probe against the tag experiment")
    # OLMo-2-7B-Instruct answers the probe from a name prior (0.33) and is reported separately;
    # the range in the text is the six core checkpoints
    comp = [v["comprehension"] for k, v in e41.items()
            if "comprehension" in v and k != "olmo7b"]
    lo = min(c["A"] for c in comp)
    hi = max(c["A"] for c in comp)
    bind(main_tex, "The dissociations point to one description",
         "unlabelled provenance accuracy", [round(lo, 2), round(hi, 2)])
    # the labelled range is quoted in §2.5 and in the Fig. 4 caption, not in §2.14
    bind(main_tex, "Asked whose evidence is whose",
         "labelled provenance accuracy",
         [round(min(c["B"] for c in comp), 2), round(max(c["B"] for c in comp), 2)])


    print("training arms against the corrected runs (reports/e33c)")
    s33 = load("e33c", "summary.json")
    base = s33["base"]["qwen7b"]
    a_arm = s33["arms"]["qwen7b|A"]
    b_arm = s33["arms"]["qwen7b|B"]
    bmix = s33["arms"]["qwen7b|Bmix"]
    afix = s33["arms"]["qwen7b|Afixed"]
    nine = ["A", "E", "B", "G", "H", "K", "J", "Brev", "Grev"]
    nine_mean = sum(abs(a_arm["leak_mean"][f]) for f in nine) / len(nine)
    plain_seeds = [abs(x) for x in a_arm["leak_all"]["A"]]
    bind(main_tex, "Training on the plain juxtaposition",
         "unlabelled arm: baseline and plain-format leak, nine-phrasing mean",
         [round(base["A"]["leak"], 2), round(a_arm["leak_mean"]["A"], 2), round(nine_mean, 3)],
         tol=0.008)
    bind(main_tex, "Training on the plain juxtaposition",
         "unlabelled arm: coefficients and accuracy",
         [round(base["A"]["b_self"], 2), round(a_arm["k_self_mean"]["A"] / 2, 2),
          round(base["A"]["b_ana"], 2), round(a_arm["k_ana_mean"]["A"] / 2, 2)],
         tol=0.02)
    bind(main_tex, "Training on the plain juxtaposition",
         "the two agent-first phrasings", [round(a_arm["leak_mean"]["Brev"], 2),
                                           round(a_arm["leak_mean"]["Grev"], 2)])
    bind(main_tex, "Training on the labelled format",
         "labelled arm: plain leak, baseline, three seeds",
         [round(b_arm["leak_mean"]["A"], 2), round(base["A"]["leak"], 2)]
         + [round(x, 2) for x in b_arm["leak_all"]["A"]], tol=0.008)
    bind(main_tex, "Training on the labelled format",
         "four labelled phrasings", [round(s33["arms"]["qwen7b|B+G+K+H"]["leak_mean"]["A"], 2)])
    bind(main_tex, "The plain phrasing leaves the order",
         "order counterfactual before training",
         [round(base["Afwd"]["leak"], 2), round(base["Arev"]["leak"], 2)], tol=0.008)
    bind(main_tex, "Crossing the two properties",
         "2x2: no labels with both orders and with one",
         [round(a_arm["leak_mean"]["Afwd"], 2), round(a_arm["leak_mean"]["Arev"], 2),
          round(afix["leak_mean"]["Afwd"], 2), round(afix["leak_mean"]["Arev"], 2)], tol=0.008)
    bind(main_tex, "Crossing the two properties",
         "2x2: labels with both orders and with one",
         [round(bmix["leak_mean"]["Afwd"], 2), round(bmix["leak_mean"]["Arev"], 2),
          round(b_arm["leak_mean"]["Afwd"], 2), round(b_arm["leak_mean"]["Arev"], 2)], tol=0.008)
    bind(main_tex, "in the arms that cross the two evidence orders",
         "Discussion: labelled arms in the crossed-order arms",
         [round(bmix["leak_mean"]["Afwd"], 2), round(bmix["leak_mean"]["Arev"], 2)], tol=0.008)

    print()
    if fails:
        print(f"CLAIMS BINDING FAILED ({len(fails)})")
        return 1
    print("QUOTED NUMBERS BOUND TO THEIR CELLS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

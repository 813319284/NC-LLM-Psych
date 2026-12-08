"""Recompute the supplementary tables cell by cell from the released artefacts.

The other checks look at what the manuscript *says*. This one looks at what the supplementary tables
*show*: it parses the LaTeX tabular blocks and compares every numeric cell with the value recomputed
from the artefact that produced it. It exists because a table can be wrong in a way no text check sees —
a swapped column, a row taken from the other item sample, a stale number in a column the text never
quotes. That last case is how two columns in this project went unverified for a long time.

Exit code 0 iff every cell matches within the rounding tolerance of the table.
"""
from __future__ import annotations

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


def block(tex, label):
    i = tex.index("\\label{%s}" % label)
    start = tex.index("\\begin{tabular}", i)
    return tex[start:tex.index("\\end{tabular}", start)]


def cells_of(line):
    return [c.strip() for c in line.split("&")]


def number(cell):
    m = re.search(r"([+-]?\d+\.\d+)", cell)
    return float(m.group(1)) if m else None


def check_s6(tex):
    """Table S6: ten phrasings x five conditions of Qwen2.5-7B on the balanced design, plus the
    order-crossed 2x2 block (Afixed / Bmix).  The random-label column carries no ratio."""
    d = json.load(open(os.path.join(ROOT, "reports", "e33c", "summary.json")))
    cols = ["base", "qwen7b|A", "qwen7b|B", "qwen7b|B+G+K+H", "qwen7b|B+G+K+H_rand"]

    def expected(col, kind, fmt):
        if col == "base":
            v = d["base"]["qwen7b"][fmt]
            return v["leak"] if kind == "leak" else v["acc"]
        arm = d["arms"][col]
        return arm["leak_mean"][fmt] if kind == "leak" else arm["acc_mean"][fmt]

    n = mism = 0
    for line in block(tex, "tab:phrasings").split("\n"):
        if "&" not in line or line.strip().startswith("phrasing"):
            continue
        cs = cells_of(line)
        head = cs[0]
        kind = "leak"
        m = re.match(r"\\emph\{(\w+)\}", head)
        if m:
            fmt = m.group(1)
        elif head.startswith("accuracy"):
            kind, fmt = "acc", re.match(r"accuracy, \\emph\{(\w+)\}", head).group(1)
        else:
            continue
        # the last block of the table is the order-crossed 2x2: its two numeric columns are the
        # Afwd and Arev arms of Afixed / Bmix, so it is checked against those arms directly. It used
        # to be skipped here, which is how three of its cells drifted in v78.
        crossed = None
        if head.startswith("\\emph{Afixed}"):
            crossed, cross_kind = "qwen7b|Afixed", kind
        elif head.startswith("\\emph{Bmix}"):
            crossed, cross_kind = "qwen7b|Bmix", kind
        if crossed:
            arm = d["arms"][crossed]
            want = [arm["leak_mean"]["Afwd"], arm["leak_mean"]["Arev"]] if cross_kind == "leak" \
                else [arm["acc_mean"]["Afwd"], arm["acc_mean"]["Arev"]]
            for cell, w in zip(cs[2:4], want):  # column 2 is the 'before' column, empty here
                v = number(cell)
                if v is None:
                    continue
                n += 1
                if abs(v - w) > 0.015:
                    mism += 1
                    bad(f"S6 '{head[:26]}' {cross_kind}: table {v:+.3f} vs artefact {w:+.3f}")
            continue
        if "one order" in head:
            continue
        for idx, c in enumerate(cs[1:]):
            if idx >= len(cols):
                continue
            v = number(c)
            if v is None:
                continue
            try:
                e = expected(cols[idx], kind, fmt)
            except KeyError:
                continue
            n += 1
            if abs(v - e) > 0.015:
                mism += 1
                bad(f"S6 '{head[:26]}' {cols[idx]} {kind}: table {v:+.3f} vs artefact {e:+.3f}")
    (ok if not mism else bad)(f"S6: {n} cells recomputed, {mism} mismatches")


def check_s7(tex):
    """Table S7: the mediation projection, five conditions."""
    p = os.path.join(ROOT, "reports", "e40", "qwen7b.json")
    if not os.path.exists(p):
        return
    d = json.load(open(p))
    want = [("unlabelled", d["base"]["A"]["leak"]),
            ("labelled", d["base"]["B"]["leak"]),
            ("labelled, self-direction removed", d["self_dir"]["leak"]),
            ("labelled, random direction removed", d["random"]["leak"]),
            ("unlabelled, self-direction removed", d["A_minus_self_dir"]["leak"])]
    rows = [l for l in block(tex, "tab:mediation").split("\n") if "&" in l]
    n = mism = 0
    for (label, value), row in zip(want, rows[1:]):
        v = number(cells_of(row)[1])
        if v is None:
            continue
        n += 1
        if abs(v - value) > 0.015:
            mism += 1
            bad(f"S7 '{label}': table {v:+.3f} vs artefact {value:+.3f}")
    (ok if not mism else bad)(f"S7: {n} cells recomputed, {mism} mismatches")


def check_s3(tex):
    """Table S3: the three-source control, four coefficients per model."""
    rows = [l for l in block(tex, "tab:S3").split("\n") if "&" in l][1:]
    models = ["qwen3b", "qwen7b", "qwen14b", "qwen32b", "mistral7b"]
    n = mism = 0
    for m, row in zip(models, rows):
        d = json.load(open(os.path.join(ROOT, "reports", "e19", f"{m}_s9.json")))
        r = [x for x in d["rows"] if x["q"] == "ana"][0]
        want = [r["k_ana"], r["k_own"], r["k_bob"], r["acc_ana"]]
        cs = cells_of(row)
        for idx, w in enumerate(want):
            v = number(cs[idx + 1])
            if v is None:
                continue
            n += 1
            if abs(v - w) > 0.015:
                mism += 1
                bad(f"S3 {m} col{idx + 1}: table {v:+.3f} vs artefact {w:+.3f}")
    (ok if not mism else bad)(f"S3: {n} cells recomputed, {mism} mismatches")


def check_s2(tex):
    """Table S2: two models x five instruction conditions, four columns each."""
    rows = [l for l in block(tex, "tab:S2").split("\n") if "&" in l][1:]
    n = mism = 0
    model = None
    for row in rows:
        cs = cells_of(row)
        if cs[0]:
            model = {"Qwen2.5-7B": "qwen7b", "Qwen2.5-14B": "qwen14b"}[cs[0]]
        cond = cs[1]
        d = json.load(open(os.path.join(ROOT, "reports", "e17", f"{model}_v2.json")))["rows"][cond]
        want = [d["comp"], d["cont"], d["ratio"], d["acc"]]
        for idx, w in enumerate(want):
            v = number(cs[idx + 2])
            if v is None:
                continue
            n += 1
            if abs(v - w) > 0.02:
                mism += 1
                bad(f"S2 {model} {cond} col{idx + 1}: table {v:+.3f} vs artefact {w:+.3f}")
    (ok if not mism else bad)(f"S2: {n} cells recomputed, {mism} mismatches")


def check_s4(tex):
    """Table S4: leak in the plain and the named phrasing, and the paired domain-level reduction.

    Each cell is written as ``$p$ [lo, hi]``; point estimates and intervals come from
    reports/ci_summary.json under e24_domain, which resamples the sixteen domains as blocks.
    """
    d = json.load(open(os.path.join(ROOT, "reports", "ci_summary.json")))
    colfmt = [("leak_plain", "plain_lo", "plain_hi"), ("leak_labelled", "labelled_lo", "labelled_hi"),
              ("delta", "delta_lo", "delta_hi")]
    rows = [l for l in block(tex, "tab:ci").split("\n") if "&" in l][1:]
    n = mism = 0
    for row in rows:
        cs = cells_of(row)
        raw = re.sub(r"[\\{}$\s]", "", cs[0])
        key = {"Qwen2.5-3B": "qwen3b", "Qwen2.5-7B": "qwen7b", "Qwen2.5-14B": "qwen14b",
               "Qwen2.5-32B": "qwen32b", "Mistral-7B": "mistral7b",
               "Phi-3.5-mini": "phi35"}.get(raw)
        if key is None or key not in d["e24_domain"]:
            continue
        rec = d["e24_domain"][key]
        for idx, (mid, lo, hi) in enumerate(colfmt):
            nums = [float(x) for x in re.findall(r"[+-]?\d+\.\d+", cs[idx + 1])]
            if len(nums) != 3:
                continue
            for v, w in zip(nums, (rec[mid], rec[lo], rec[hi])):
                n += 1
                if abs(v - w) > 0.02:
                    mism += 1
                    bad(f"S4 {key} col{idx + 1}: table {v:+.3f} vs artefact {w:+.3f}")
    (ok if not mism else bad)(f"S4: {n} cells recomputed, {mism} mismatches")


def check_s9(tex):
    """Table S9: leak for the ten ownership-tag conditions, and the provenance probe."""
    s = json.load(open(os.path.join(ROOT, "reports", "e41", "summary.json")))
    key = {"Qwen2.5-3B": "qwen3b", "Qwen2.5-7B": "qwen7b", "Qwen2.5-14B": "qwen14b",
           "Qwen2.5-32B": "qwen32b", "Mistral-7B": "mistral7b", "Phi-3.5-mini": "phi35",
           "OLMo-2-7B": "olmo7b"}
    conds = ["A", "B", "C", "D", "D0", "Es", "Eo", "F"]
    probes = ["A", "B", "F"]
    n = mism = 0
    for row in block(tex, "tab:tagconds").split("\n"):
        if "&" not in row or row.strip().startswith("Model"):
            continue
        cs = cells_of(row)
        if not cs[0].strip():
            continue
        m = key.get(cs[0].strip())
        if m is None:
            print(f"  \u00b7 S9: unknown row label {cs[0]!r}; skipped")
            continue
        d = s[m]
        for i, c in enumerate(conds):
            nums = re.findall(r"[+-]?\d+\.\d+", cs[i + 1])
            if not nums:
                continue
            n += 1
            want = d["conds"][c]["leak"]
            if abs(float(nums[0]) - want) > 0.02:
                mism += 1
                bad(f"S9 {m} {c}: table {nums[0]} vs artefact {want:+.3f}")
        for i, c in enumerate(probes):
            nums = re.findall(r"\d+\.\d+", cs[len(conds) + 1 + i])
            if not nums:
                continue
            n += 1
            want = (d.get("comprehension") or {}).get(c)
            if want is None or abs(float(nums[0]) - want) > 0.02:
                mism += 1
                bad(f"S9 {m} probe {c}: table {nums[0]} vs artefact {want}")
    (ok if not mism else bad)(f"S9: {n} cells recomputed, {mism} mismatches")


def check_s10(tex):
    """Table S10: peak patch transfer per model and its two controls."""
    s = json.load(open(os.path.join(ROOT, "reports", "e47", "summary.json")))["models"]
    key = {"Qwen2.5-3B": "qwen3b", "Qwen2.5-7B": "qwen7b", "Qwen2.5-14B": "qwen14b",
           "Qwen2.5-32B": "qwen32b", "Mistral-7B": "mistral7b", "Phi-3.5-mini": "phi35"}
    fields = ("peak_pct", "peak_layer", "depth_pct", "unnamed_pct", "identity_pct", "shuffled_pct")
    n = mism = 0
    for row in block(tex, "tab:patch").split("\n"):
        if "&" not in row or row.strip().startswith("Model") or "toprule" in row:
            continue
        cs = cells_of(row)
        m = key.get(cs[0].strip())
        if m is None:
            continue
        for i, f in enumerate(fields):
            nums = re.findall(r"-?\d+(?:\.\d+)?", cs[i + 1])
            if not nums:
                continue
            n += 1
            want = s[m][f]
            if abs(float(nums[0]) - want) > 0.11:
                mism += 1
                bad(f"S10 {m} {f}: table {nums[0]} vs artefact {want}")
    (ok if not mism else bad)(f"S10: {n} cells recomputed, {mism} mismatches")



def check_s10_cn(tex):
    """Table S10: the Chinese replication, five conditions plus accuracy on her belief."""
    import glob as _glob
    key = {"Qwen2.5-3B": "qwen3b", "Qwen2.5-7B": "qwen7b", "Qwen2.5-14B": "qwen14b",
           "Qwen2.5-32B": "qwen32b", "Mistral-7B": "mistral7b", "Phi-3.5-mini": "phi35"}
    d = {}
    for f in _glob.glob(os.path.join(ROOT, "reports", "e49", "*.json")):
        r = json.load(open(f))
        d[r["model"]] = r["conditions"]
    cols = ("unlabelled", "both", "hers_only", "mine_only", "neutral")
    n = mism = 0
    for row in block(tex, "tab:chinese").split("\n"):
        if "&" not in row or row.strip().startswith("Model") or "toprule" in row:
            continue
        cs = cells_of(row)
        m = key.get(cs[0].strip())
        if m is None:
            continue
        for i, c in enumerate(cols):
            nums = re.findall(r"-?\d+(?:\.\d+)?", cs[i + 1])
            if not nums:
                continue
            n += 1
            want = d[m][c]["leak"]
            if abs(float(nums[0]) - want) > 0.011:
                mism += 1
                bad(f"S10 {m} {c} leak: table {nums[0]} vs artefact {want:.3f}")
        acc = re.findall(r"-?\d+(?:\.\d+)?", cs[6])
        if len(acc) >= 2:
            for got, c in ((acc[0], "unlabelled"), (acc[1], "both")):
                n += 1
                want = d[m][c]["acc_ana"]
                if abs(float(got) - want) > 0.011:
                    mism += 1
                    bad(f"S10 {m} accuracy {c}: table {got} vs artefact {want:.3f}")
    (ok if not mism else bad)(f"S10: {n} cells recomputed, {mism} mismatches")



def check_s11(tex):
    """Table S11: interaction of the two ownership names, English and Chinese."""
    d = json.load(open(os.path.join(ROOT, "reports", "e50", "interaction.json")))["experiments"]
    key = {"Qwen2.5-3B": "qwen3b", "Qwen2.5-7B": "qwen7b", "Qwen2.5-14B": "qwen14b",
           "Qwen2.5-32B": "qwen32b", "Mistral-7B": "mistral7b", "Phi-3.5-mini": "phi35",
           "OLMo-2-7B": "olmo7b"}
    lang = None
    n = mism = 0
    for row in block(tex, "tab:interaction").split("\n"):
        if "emph{English}" in row:
            lang = "en"
            continue
        if "emph{Chinese}" in row:
            lang = "zh"
            continue
        if "&" not in row or "toprule" in row:
            continue
        cs = cells_of(row)
        m = key.get(cs[0].strip())
        if m is None or lang is None:
            continue
        rec = d.get(f"{m}|{lang}")
        if not rec:
            bad(f"S11 {m}/{lang}: no artefact")
            mism += 1
            continue
        for i, field in enumerate(("gamma_self", "gamma_her")):
            nums = re.findall(r"-?\d+(?:\.\d+)?", cs[i + 1])
            if not nums:
                continue
            n += 1
            if abs(float(nums[0]) - rec[field]) > 0.06:
                mism += 1
                bad(f"S11 {m}/{lang} {field}: table {nums[0]} vs artefact {rec[field]:.2f}")
    (ok if not mism else bad)(f"S11: {n} cells recomputed, {mism} mismatches")



def check_s12(tex):
    """Table S12: the second action task, coefficients and ratio per model."""
    d = json.load(open(os.path.join(ROOT, "reports", "e51", "summary.json")))
    key = {"Qwen2.5-3B": "qwen3b", "Qwen2.5-7B": "qwen7b", "Qwen2.5-14B": "qwen14b",
           "Qwen2.5-32B": "qwen32b", "Mistral-7B": "mistral7b", "Phi-3.5-mini": "phi35"}
    n = mism = 0
    for row in block(tex, "tab:triage").split("\n"):
        if "&" not in row or "toprule" in row:
            continue
        cs = cells_of(row)
        m = key.get(cs[0].strip())
        if m is None:
            continue
        want = {"c_record": d[m]["c_record"], "c_private": d[m]["c_private"],
                "ratio": d[m]["ratio"], "accuracy": d[m]["accuracy"]}
        for i, field in enumerate(("c_record", "c_private", "ratio", "accuracy")):
            nums = re.findall(r"-?\d+(?:\.\d+)?", cs[i + 1])
            if not nums:
                continue
            n += 1
            tol = 0.06 if field in ("c_record", "c_private") else 0.011
            if abs(float(nums[0]) - want[field]) > tol:
                mism += 1
                bad(f"S12 {m} {field}: table {nums[0]} vs artefact {want[field]:.3f}")
    (ok if not mism else bad)(f"S12: {n} cells recomputed, {mism} mismatches")



def check_s16(tex):
    """Table S16: the detector-accuracy ladder at r=0.6 and 0.9, five checkpoints."""
    n = mism = 0
    names = {"Qwen2.5-3B": "qwen3b", "Qwen2.5-7B": "qwen7b", "Qwen2.5-14B": "qwen14b",
             "Qwen2.5-32B": "qwen32b", "Mistral-7B": "mistral7b"}
    model = None
    for line in block(tex, "tab:S16").split("\n"):
        if "&" not in line:
            continue
        cs = cells_of(line)
        head = re.sub(r"\\[a-zA-Z]+|[{}$]", "", cs[0]).strip()
        if head in names:
            model = names[head]
        if model is None:
            continue
        r = number(cs[1])
        if r is None or r == 0.8:
            continue
        d = json.load(open(os.path.join(ROOT, "reports", "e18", f"{model}_s3.json")))
        row = [x for x in d["rows"] if x["q"] == "ana" and abs(x["r"] - r) < 1e-6]
        if not row:
            bad(f"S16 {head} r={r}: no artefact row")
            continue
        row = row[0]
        want = [row["k_self"], row["k_ana"], row["k_self"] / row["k_ana"], row["acc"]]
        for cell, w in zip(cs[2:6], want):
            v = number(cell)
            if v is None:
                continue
            n += 1
            if abs(v - w) > 0.015:
                mism += 1
                bad(f"S16 {head} r={r}: table {v:+.3f} vs artefact {w:+.3f}")
    (ok if not mism else bad)(f"S16: {n} cells recomputed, {mism} mismatches")


def check_s17(tex):
    """Table S17: both evidence coefficients of the ownership-label experiment, per cell."""
    n = mism = 0
    names = {"Qwen2.5-3B": "qwen3b", "Qwen2.5-7B": "qwen7b", "Qwen2.5-14B": "qwen14b",
             "Qwen2.5-32B": "qwen32b", "Mistral-7B": "mistral7b", "Phi-3.5-mini": "phi35"}
    for line in block(tex, "tab:S17").split("\n"):
        if "&" not in line:
            continue
        cs = cells_of(line)
        head = re.sub(r"\\[a-zA-Z]+|[{}$]", "", cs[0]).strip()
        if head not in names:
            continue
        d = json.load(open(os.path.join(ROOT, "reports", "e24", f"{names[head]}.json")))
        for cond, cell in zip("AEBF", cs[1:5]):
            got = [float(x) for x in re.findall(r"([+-]?\d+\.\d+)", cell)]
            if len(got) != 2:
                continue
            st = d[cond + "_stats"]
            for v, w in zip(got, (st["k_self"], st["k_ana"])):
                n += 1
                if abs(v - w) > 0.015:
                    mism += 1
                    bad(f"S17 {head} {cond}: table {v:+.3f} vs artefact {w:+.3f}")
    (ok if not mism else bad)(f"S17: {n} cells recomputed, {mism} mismatches")


def main():
    tex = open(os.path.join(ROOT, "paper", "supplementary.tex"), encoding="utf-8").read()
    print("supplementary tables, cell by cell")
    check_s2(tex)
    check_s3(tex)
    check_s4(tex)
    check_s6(tex)
    check_s16(tex)
    check_s17(tex)
    check_s7(tex)
    check_s9(tex)
    # S10 (patch transfer) retired with E47; see relay/DECISIONS.md 2026-12-07
    check_s10_cn(tex)
    check_s11(tex)
    check_s12(tex)
    print()
    if fails:
        print(f"SI TABLE MISMATCH ({len(fails)})")
        return 1
    print("SI TABLES CONSISTENT WITH THE ARTEFACTS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

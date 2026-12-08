"""Check that every Supplementary Table number cited in the manuscript points at the right table.

The numbering in the supplementary file is positional: insert a section with a table in the middle and
every later table shifts by one, while the citations in the main text are hard-coded strings.  No build
step catches that.  This check pairs each citation with the caption it is supposed to reach, by a short
phrase that identifies the table's subject, and fails if the caption under that number is a different
table.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# citation in the main text -> a phrase that must appear in the caption of the table with that number
EXPECT = {
    "S1": "Naturalistic crossed-evidence design",
    "S2": "Instruction conditions",
    "S3": "Three-source control",
    "S4": "bootstrap intervals",
    "S5": "independent item samples",
    "S6": "ten phrasings",
    "S7": "self-direction",
    "S8": "sixteen naturalistic domains",
    "S9": "ownership-tag conditions",
    "S10": "Ownership labelling in Chinese",
    "S11": "Interaction of the two ownership names",
    "S12": "A second action task",
    "S13": "scale of every coefficient",
    "S14": "Leave-one-domain-out sensitivity",
    "S15": "Which stimulus version stands behind",
    "S16": "Normative source isolation at the two detector accuracies",
    "S17": "Both evidence coefficients of the ownership-label experiment",
}


def main():
    tex = open(os.path.join(ROOT, "paper", "main.tex"), encoding="utf-8").read()
    cited = sorted(set(re.findall(r"Supplementary Table~S(\d+)", tex)))
    # in the repository the PDF is under paper/build; in the released package it sits one level up
    cands = [os.path.join(ROOT, "paper", "build", "supplementary.pdf"),
             os.path.join(ROOT, "..", "supplementary.pdf"),
             os.path.join(ROOT, "supplementary.pdf")]
    pdf = next((c for c in cands if os.path.exists(c)), cands[0])
    if not os.path.exists(pdf):
        print(f"  \u2717 {pdf} missing; run tex.py build first")
        return 1
    txt = subprocess.run(["pdftotext", "-layout", pdf, "-"], capture_output=True, text=True).stdout
    caps = dict(re.findall(r"Table S(\d+):\s*(.{0,120})", txt))
    caps = {k: re.sub(r"\s+", " ", v) for k, v in caps.items()}

    ok = True
    for n in cited:
        want = EXPECT.get("S" + n)
        if want is None:
            print(f"  \u2717 S{n} is cited in the main text but has no expected caption in this check")
            ok = False
            continue
        cap = caps.get(n, "")
        if want.lower() in cap.lower():
            print(f"  \u2713 S{n} -> {cap[:64]}")
        else:
            print(f"  \u2717 S{n} is cited for '{want}' but the caption is '{cap[:64]}'")
            ok = False
    # the same rule for supplementary figures: cited numbers must exist, and no figure may go uncited
    fig_cited = sorted(set(re.findall(r"Supplementary Fig(?:ure)?\.?~S(\d+)", tex)))
    fig_caps = dict(re.findall(r"Figure S(\d+):\s*(.{0,90})", txt))
    fig_caps = {k: re.sub(r"\s+", " ", v) for k, v in fig_caps.items()}
    for nf in fig_cited:
        if nf in fig_caps:
            print(f"  \u2713 Figure S{nf} -> {fig_caps[nf][:60]}")
        else:
            print(f"  \u2717 Figure S{nf} is cited in the main text but not found in the supplement")
            ok = False
    for nf in sorted(set(fig_caps) - set(fig_cited)):
        print(f"  \u2717 supplementary figure S{nf} is never cited in the main text")
        ok = False

    # the formatting instructions require every supplementary table to be cited in the main text
    extra = sorted(set(caps) - set(cited))
    if extra:
        bad_uncited = ", ".join("S" + e for e in extra)
        print(f"  \u2717 supplementary tables never cited in the main text: {bad_uncited}")
        ok = False
    else:
        print("  \u2713 every supplementary table is cited in the main text")
    print()
    print("SI REFERENCES CONSISTENT" if ok else "SI REFERENCE MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

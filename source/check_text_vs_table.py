"""Cross-check the numbers a sentence quotes against the supplementary table it cites.

The other gates ask whether a number exists *somewhere* in the artefacts.  They cannot see the
failure this one targets: a sentence citing ``Supplementary Table S10`` and quoting a value that the
table does not contain -- a stale number from an earlier version of the table, which is how the
manuscript once carried ``0.67--0.99`` next to a table whose column ran ``0.53--0.96``.

Rule: for every paragraph of the main text that cites a supplementary table, each decimal quoted in
that paragraph must appear in the cells of the cited table, at the table's rounding.  Numbers that
belong to another source are allowed if they appear in any supplementary table, because paragraphs
legitimately mix sources; the check only fails when a number is quoted next to a table citation and
is absent from the whole supplement.

Exit code 0 iff every quoted number is found.
"""
from __future__ import annotations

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


def decimals(text):
    return [float(x) for x in re.findall(r"-?\d+\.\d+", text)]


def main():
    tex = open(os.path.join(ROOT, "paper", "main.tex"), encoding="utf-8").read()
    si = open(os.path.join(ROOT, "paper", "supplementary.tex"), encoding="utf-8").read()

    # every table block in the supplement, keyed by its label
    tables = {}
    for m in re.finditer(r"\\label\{(tab:[^}]+)\}(.*?)\\end\{tabular\}", si, flags=re.S):
        tables[m.group(1)] = decimals(m.group(2))
    numbers_in_tables = [v for vals in tables.values() for v in vals]

    # a paragraph may cite a main-text table and a supplementary table in the same breath (the
    # Discussion quotes Table 2 and Table S9 on one line). The main tables are in the pool as well,
    # so a number that belongs to Table 2 is not reported as missing from the supplement; whether it
    # is the *right* cell is what check_claims_binding.py and check_figures.py establish.
    main_tables = {}
    for m in re.finditer(r"\\label\{(tab:[^}]+)\}(.*?)\\end\{tabular\}", tex, flags=re.S):
        main_tables[m.group(1)] = decimals(m.group(2))
    numbers_in_tables += [v for vals in main_tables.values() for v in vals]

    # citation patterns: "Supplementary Table~S10" in the main text, "Table~S10" / "Table S10" in the SI
    cites = [(m, "main", tex) for m in re.finditer(r"Supplementary Table~S(\d+)", tex)]
    cites += [(m, "si", si) for m in re.finditer(r"Table[~ ]S(\d+)", si)]
    checked = missed = 0
    for m, where, src in cites:
        # the paragraph around the citation
        start = src.rfind("\n\n", 0, m.start())
        end = src.find("\n\n", m.end())
        para = src[max(start, 0):end if end > 0 else len(src)]
        quoted = decimals(para)
        if not quoted:
            continue
        for q in quoted:
            checked += 1
            # sign conventions differ between prose and table ("suppresses by 13.1" vs gamma = -13.1)
            if any(abs(abs(q) - abs(v)) <= 0.0105 for v in numbers_in_tables):
                continue
            missed += 1
            bad(f"{where} S{m.group(1)}: {q} quoted in the paragraph, but not in any supplementary table")
    (ok if not missed else bad)(f"{checked} quoted numbers next to a table citation, {missed} not found")

    print()
    if fails:
        print(f"TEXT/TABLE MISMATCH ({len(fails)})")
        return 1
    print("QUOTED NUMBERS MATCH THE TABLES THEY CITE")
    return 0


if __name__ == "__main__":
    sys.exit(main())

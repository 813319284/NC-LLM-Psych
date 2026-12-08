"""Fill the four author-side slots in main.tex from one config file.

The manuscript ships with four placeholders that only the PI can fill (authors and affiliations,
the repository DOI, author contributions, competing interests).  Editing them by hand means editing
the same strings in three places (the text, the package's source copy, and the checklist that quotes
line numbers).  This script keeps the values in one file and applies them idempotently.

    cp relay/PI_FILLIN.example.json relay/PI_FILLIN.json    # then edit the values
    python scripts/fill_meta.py --check                    # what is still missing
    python scripts/fill_meta.py --apply                    # write paper/main.tex (backs it up first)

After --apply the script prints the commands that rebuild the PDF, the package and every gate.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = os.path.join(ROOT, "relay", "PI_FILLIN.json")
TEX = os.path.join(ROOT, "paper", "main.tex")

SLOTS = {
    "authors": r"\author{[Author list]\\\small [Affiliations]\\\small Correspondence: [email]}",
    "repository_doi": "[repository DOI]",
    "author_contributions": "[To be completed.]",
    "competing_interests": "The authors declare no competing interests.",
}
FIELDS = ["author_line", "repository_doi", "author_contributions", "competing_interests"]
OPTIONAL = ["funding", "acknowledgements"]


def set_section(tex, name, body):
    """Replace the body of one ``\\section*{...}`` without touching the same placeholder elsewhere.

    ``[To be completed.]`` appears three times (Funding, Acknowledgements, Author contributions); a
    plain string replace wrote the contributions text into all three, which is how a dry run caught it.
    """
    pat = re.compile(r"(\\section\*\{" + re.escape(name) + r"\}\s*\n)(.*?)(?=\n\\section\*|\n\\bibliography|\n\\end\{document\})",
                     re.S)
    new, n = pat.subn(lambda m: m.group(1) + body.strip() + "\n", tex, count=1)
    return new, n


def load():
    if not os.path.exists(CFG):
        print(f"  \u2717 {CFG} missing; copy relay/PI_FILLIN.example.json and fill it in")
        return None
    return json.load(open(CFG, encoding="utf-8"))


def filled(cfg):
    """Which fields carry a real value (non-empty, not a placeholder, no bracket fragments)."""
    out = {}
    for f in FIELDS:
        v = (cfg.get(f) or "").strip()
        ok = bool(v) and not re.search(r"\[[A-Za-z][^\]\n]{2,40}\]", v) and "TODO" not in v
        out[f] = (ok, v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    cfg = load()
    if cfg is None:
        return 1
    st = filled(cfg)

    print("author-side slots")
    for f in FIELDS:
        ok, v = st[f]
        print(f"  {'✓' if ok else '✗'} {f:22s} {'(filled)' if ok else '(missing)'}")

    tex = open(TEX, encoding="utf-8").read()
    remaining = {k: tex.count(v) for k, v in SLOTS.items()}
    print("\nplaceholders still in paper/main.tex")
    for k, n in remaining.items():
        print(f"  {k:22s} {n}")
    for sec in ("Funding", "Acknowledgements"):
        m = re.search(r"\\section\*\{" + sec + r"\}\s*\n(.*?)(?=\n\\section\*|\n\\bibliography|\n\\end\{document\})",
                      tex, re.S)
        if m and "[To be completed.]" in m.group(1):
            print(f"  section {sec:13s} (optional, still a placeholder)")

    if a.check or not a.apply:
        missing = [f for f in FIELDS if not st[f][0]]
        if missing:
            print(f"\n{len(missing)} field(s) still open: {', '.join(missing)}")
        return 0 if not missing else 1

    missing = [f for f in FIELDS if not st[f][0]]
    if missing:
        print(f"\n  \u2717 refusing to apply with {len(missing)} field(s) open: {', '.join(missing)}")
        return 1

    backup = os.path.join(ROOT, "paper", f"main.tex.bak-{time.strftime('%m%d-%H%M')}")
    shutil.copy2(TEX, backup)
    new = tex
    # the author block is one line in the source; the value carries its own LaTeX
    new = new.replace(SLOTS["authors"], st["author_line"][1])
    new = new.replace(SLOTS["repository_doi"], st["repository_doi"][1])
    new, n_contrib = set_section(new, "Author contributions", st["author_contributions"][1])
    if n_contrib != 1:
        print(f"  \u2717 Author contributions section not found ({n_contrib})")
        return 1
    for opt in OPTIONAL:
        v = (cfg.get(opt) or "").strip()
        if v:
            new, n_opt = set_section(new, opt.capitalize(), v)
            if n_opt != 1:
                print(f"  \u2717 {opt} section not found ({n_opt})")
                return 1
    if st["competing_interests"][1] != SLOTS["competing_interests"]:
        new = new.replace(SLOTS["competing_interests"], st["competing_interests"][1])
    open(TEX, "w", encoding="utf-8").write(new)
    print(f"\nwrote {TEX} (backup: {os.path.basename(backup)})")
    print("""
next, in this order:
  G=/home/star/文档/deepseek-harness/default-workspace/gpt-relay
  python3 $G/tex.py build --dir paper
  python scripts/build_package.py --version v17
  python scripts/verify_numbers.py && python scripts/check_text_numbers.py \\
    && python scripts/check_figures.py && python scripts/check_si_refs.py \\
    && python scripts/check_si_tables.py && python scripts/audit_package.py \\
    && python scripts/check_release.py --pkg dist/NC-LLM-Psych_v17""")
    return 0


if __name__ == "__main__":
    sys.exit(main())

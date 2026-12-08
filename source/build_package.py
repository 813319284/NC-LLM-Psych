"""Assemble the submission package from the repository, deterministically.

The package is not a hand-made folder: every file in it is a copy of a repository file, and the
counts printed in README.md are recomputed from the live gates rather than typed in.  Run it from
the repository root:

    python scripts/build_package.py --version v16

Then verify it with

    python scripts/check_release.py --pkg dist/NC-LLM-Psych_<version>
"""
from __future__ import annotations

import argparse
import fnmatch
import glob
import json
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Internal working notes stay in the repository: the reproduce bundle is the deposit bound for the
# DOI, so pre-submission working notes are never copied into it. Anything matching
# paper/*NOTES*.md is treated as internal and stays where it is.
DOCS_INTERNAL_GLOB = "*NOTES*.md"
DOCS = ["cover_letter.md", "CLAIMS.md", "ENVIRONMENT.md",
        "REPORTING_SUMMARY_DRAFT.md", "REPRODUCE_COMMANDS.md", "SUBMISSION_CHECKLIST.md"]
TEX = ["main.tex", "supplementary.tex", "refs.bib"]


def pages(pdf):
    out = subprocess.run(["pdfinfo", pdf], capture_output=True, text=True).stdout
    return int(re.search(r"Pages:\s+(\d+)", out).group(1))


def gate_counts():
    """The five numbers the Code-availability paragraph promises the README will carry."""
    def run(script):
        return subprocess.run([sys.executable, os.path.join(ROOT, "scripts", script)],
                              capture_output=True, text=True, cwd=ROOT).stdout
    rec = sum(1 for line in run("verify_numbers.py").splitlines() if "\u2713" in line)
    cells = sum(int(x) for x in re.findall(r"(\d+) cells recomputed", run("check_si_tables.py")))
    txt = run("check_text_numbers.py")
    main_dec = int(txt.split("checked ")[1].split()[0])
    supp_dec = int(txt.split("checked ")[2].split()[0])
    figs = sum(1 for line in run("check_figures.py").splitlines() if "\u2713" in line)
    return rec, cells, main_dec, supp_dec, figs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v16")
    ap.add_argument("--template", default="dist/NC-LLM-Psych_v15")
    a = ap.parse_args()

    dst = os.path.join(ROOT, "dist", f"NC-LLM-Psych_{a.version}")
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    os.makedirs(dst)

    # ---- documents and scripts ----
    src_dir = os.path.join(dst, "source")
    os.makedirs(os.path.join(src_dir, "figures"))
    for f in TEX:
        shutil.copy2(os.path.join(ROOT, "paper", f), os.path.join(src_dir, f))
    for f in DOCS:
        if fnmatch.fnmatch(f, DOCS_INTERNAL_GLOB):
            continue
        shutil.copy2(os.path.join(ROOT, "paper", f), os.path.join(src_dir, f))
    for f in glob.glob(os.path.join(ROOT, "scripts", "*.py")):
        shutil.copy2(f, os.path.join(src_dir, os.path.basename(f)))
    for f in glob.glob(os.path.join(ROOT, "paper", "figures", "*.pdf")):
        shutil.copy2(f, os.path.join(src_dir, "figures", os.path.basename(f)))

    # ---- PDFs (tex.py build only drives main.tex, so rebuild the supplement when it is stale) ----
    si_tex = os.path.join(ROOT, "paper", "supplementary.tex")
    si_pdf = os.path.join(ROOT, "paper", "build", "supplementary.pdf")
    if not os.path.exists(si_pdf) or os.path.getmtime(si_tex) > os.path.getmtime(si_pdf):
        for _ in range(2):
            subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                            "-output-directory=build", "supplementary.tex"],
                           cwd=os.path.join(ROOT, "paper"), capture_output=True)
        print("  rebuilt supplementary.pdf (it was older than its source)")
    # ---- PDFs ----
    shutil.copy2(os.path.join(ROOT, "paper", "build", "main.pdf"),
                 os.path.join(dst, "manuscript.pdf"))
    shutil.copy2(os.path.join(ROOT, "paper", "build", "supplementary.pdf"),
                 os.path.join(dst, "supplementary.pdf"))

    # ---- reproduce: everything needed to re-run the gates from inside the package ----
    rep = os.path.join(dst, "reproduce")
    shutil.copytree(os.path.join(ROOT, "scripts"), os.path.join(rep, "scripts"))
    shutil.copytree(os.path.join(ROOT, "src"), os.path.join(rep, "src"),
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(os.path.join(ROOT, "reports"), os.path.join(rep, "reports"))
    # the dependency list ships with the code: check_release.py tells a reader to install from it
    for dest in (dst, rep):
        shutil.copy2(os.path.join(ROOT, "requirements.txt"),
                     os.path.join(dest, "requirements.txt"))
    # the licences ship at the package root: the repository and the deposit must state the same terms
    for f in ("LICENSE", "LICENSE-DATA"):
        if os.path.exists(os.path.join(ROOT, f)):
            shutil.copy2(os.path.join(ROOT, f), os.path.join(dst, f))
    pdir = os.path.join(rep, "paper")
    os.makedirs(os.path.join(pdir, "figures"))
    for f in TEX + DOCS:
        shutil.copy2(os.path.join(ROOT, "paper", f), os.path.join(pdir, f))
    for f in glob.glob(os.path.join(ROOT, "paper", "figures", "*.pdf")):
        shutil.copy2(f, os.path.join(pdir, "figures", os.path.basename(f)))

    # ---- README: structure from the template, counts from the live gates ----
    tpl = open(os.path.join(ROOT, a.template, "README.md"), encoding="utf-8").read()
    mp = pages(os.path.join(dst, "manuscript.pdf"))
    sp = pages(os.path.join(dst, "supplementary.pdf"))
    nfig = len(re.findall(r"\\begin\{figure\*?\}", open(os.path.join(ROOT, "paper", "main.tex")).read()))
    ntab = len(re.findall(r"\\begin\{table\}", open(os.path.join(ROOT, "paper", "main.tex")).read()))
    nsitab = len(re.findall(r"\\begin\{table\}", open(os.path.join(ROOT, "paper", "supplementary.tex")).read()))
    rec, cells, main_dec, supp_dec, figs = gate_counts()
    tpl = re.sub(r"main text, \d+ pages, \d+ figures, \d+ tables",
                 f"main text, {mp} pages, {nfig} figures, {ntab} tables", tpl)
    tpl = re.sub(r"supplementary information, \d+ pages, \d+ tables",
                 f"supplementary information, {sp} pages, {nsitab} tables", tpl)
    tpl = re.sub(r"\d+ recomputed results, \d+ supplementary-table cells, \d+ decimals in the main text, \d+ in the\s*supplement, \d+ figure-to-table comparisons",
                 f"{rec} recomputed results, {cells} supplementary-table cells, {main_dec} decimals in the main text, "
                 f"{supp_dec} in the supplement, {figs} figure-to-table comparisons", tpl)
    tpl = re.sub(r"`source/supplementary\.tex` to \d+ pages", f"`source/supplementary.tex` to {sp} pages", tpl)
    open(os.path.join(dst, "README.md"), "w", encoding="utf-8").write(tpl)

    print(f"built {dst}")
    print(f"  manuscript {mp} pp · supplementary {sp} pp ({nsitab} tables)")
    print(f"  gates: {rec} results, {cells} SI cells, {main_dec}/{supp_dec} decimals, {figs} fig-table")
    return 0


if __name__ == "__main__":
    sys.exit(main())

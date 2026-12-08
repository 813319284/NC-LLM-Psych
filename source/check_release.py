"""Release self-check: prove that the packaged artefact rebuilds itself.

Everything in this project is checked in the working repository, which shares files with builds, caches
and earlier versions. A reviewer gets none of that: they get one directory. This script copies that
directory to a fresh temporary location, and inside the copy

  1. runs the gates (verify_numbers, check_text_numbers, check_figures, check_si_refs,
     check_si_tables, check_text_vs_table, audit_package);
  2. regenerates all figures from `reproduce/src` + `reproduce/reports` and compares them byte by byte
     with the figures shipped in `source/figures`;
  3. rebuilds `main.tex` and `supplementary.tex` from `source/` and compares page counts and the text
     layer with the shipped PDFs.

Usage, from the repository root or from inside an extracted package's `reproduce/` directory:

    python scripts/check_release.py [--pkg dist/NC-LLM-Psych_v15] [--keep]

Exit codes: 0 every step passed; 1 a mismatch; 2 the gates and both PDFs reproduced but the figure
rebuild was skipped because matplotlib or Pillow is not installed (`pip install -r requirements.txt`).
Exit 2 is never reported as a pass.
"""
from __future__ import annotations

import argparse
import filecmp
import glob
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
fails = []


def run(cmd, cwd, label, quiet=True):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    ok = r.returncode == 0
    mark = "\u2713" if ok else "\u2717"
    print(f"  {mark} {label}")
    if not ok:
        fails.append(label)
        tail = (r.stdout or "")[-600:] + (r.stderr or "")[-600:]
        if not quiet or not ok:
            print("      " + tail.replace("\n", "\n      ")[:1200])
    return r


def pages(pdf):
    r = subprocess.run(["pdfinfo", pdf], capture_output=True, text=True)
    for line in r.stdout.splitlines():
        if line.startswith("Pages:"):
            return int(line.split()[1])
    return None


def textlayer(pdf):
    return subprocess.run(["pdftotext", pdf, "-"], capture_output=True, text=True).stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", default=None,
                    help="package directory; defaults to the newest dist/NC-LLM-Psych_v*")
    ap.add_argument("--keep", action="store_true", help="keep the temporary copy for inspection")
    a = ap.parse_args()
    if a.pkg is None:
        cands = sorted(glob.glob(os.path.join(ROOT, "dist", "NC-LLM-Psych_v*")),
                       key=lambda p: os.path.getmtime(p))
        if cands:
            a.pkg = os.path.relpath(cands[-1], ROOT)
        elif (os.path.exists(os.path.join(os.path.dirname(ROOT), "manuscript.pdf"))
              and os.path.isdir(os.path.join(ROOT, "scripts"))):
            # an extracted package, run from inside its own reproduce/ -- the README's entry point.
            # The package then is the thing under test, which is the clean-room reproduction.
            a.pkg = ".."
        else:
            print("  \u2717 no dist/NC-LLM-Psych_v* here and this is not an extracted package: "
                  "pass --pkg")
            return 1

    src = os.path.abspath(os.path.join(ROOT, a.pkg))
    # `--pkg .` from inside an extracted package's reproduce/ names the bundle, not the package:
    # the package is its parent.  Without this, the mirror stage looks for <tmp>/reproduce/reproduce
    # and dies with FileNotFoundError (2026-12-08, hit from the reviewer's entry point).
    if (os.path.basename(src) == "reproduce"
            and os.path.exists(os.path.join(os.path.dirname(src), "manuscript.pdf"))):
        src = os.path.dirname(src)
    if not os.path.isdir(src):
        print(f"  \u2717 {src} does not exist")
        return 1
    tmp = tempfile.mkdtemp(prefix="release_")
    work = os.path.join(tmp, os.path.basename(src))
    shutil.copytree(src, work)
    print(f"clean copy: {work}")

    print("the package mirrors the repository")
    mirrors = [("scripts", "reproduce/scripts", ".py"),
               ("src", "reproduce/src", ".py"),
               ("paper", "source", ".md"),
               ("paper", "source", ".tex"),
               ("paper", "source", ".bib"),
               # reproduce/paper is a second copy of the same documents, because the gates run
               # inside reproduce/; v15 shipped a stale cover letter in exactly this slot
               ("paper", "reproduce/paper", ".md"),
               ("paper", "reproduce/paper", ".tex"),
               ("paper", "reproduce/paper", ".bib")]
    # internal working notes are deliberately not shipped: the reproduce bundle is the deposit, so
    # pre-submission working notes must not be readable from it; the mirror skips them instead of
    # demanding them
    internal = {os.path.basename(p) for p in glob.glob(os.path.join(ROOT, "paper", "*NOTES*.md"))}
    drift = []
    for src_dir, dst_dir, ext in mirrors:
        for f in sorted(glob.glob(os.path.join(ROOT, src_dir, "*" + ext))):
            b = os.path.basename(f)
            if b in internal:
                continue
            g = os.path.join(work, dst_dir, b)
            if not os.path.exists(g):
                drift.append(f"{dst_dir}/{b} missing")
            elif not filecmp.cmp(f, g, shallow=False):
                drift.append(f"{dst_dir}/{b} differs")
    for line in drift:
        print(f"  \u2717 {line}")
    if not drift:
        print("  \u2713 scripts, src and documents are identical to the repository")
    else:
        fails.append("package drift")

    print("gates inside the copy")
    rep = os.path.join(work, "reproduce")
    for script in ("verify_numbers.py", "check_text_numbers.py", "check_figures.py",
                   "check_si_refs.py", "check_si_tables.py", "check_text_vs_table.py",
                   "check_ranges.py", "check_splits.py", "check_stimulus_manifest.py",
                   "check_claims_binding.py", "audit_package.py"):
        run([PY, os.path.join(rep, "scripts", script)], rep, script)

    print("figures rebuilt from the copy")
    _missing = [m for m in ("matplotlib", "numpy", "PIL") if importlib.util.find_spec(m) is None]
    partial = bool(_missing)
    if _missing:
        # a reader without the plotting stack is told which install is missing, rather than handed
        # nine "was not regenerated" lines that look like a defect in the package
        print(f"  \u00b7 skipped: the figure rebuild needs {', '.join(_missing)}")
        print("    install with:  pip install -r requirements.txt")
    else:
        figdir = os.path.join(rep, "paper", "figures")
        # the package already ships a copy of every figure; comparing it with itself would pass whatever
        # the scripts do, so move the shipped copy aside and let the scripts rebuild an empty directory
        if os.path.isdir(figdir):
            shutil.move(figdir, figdir + ".shipped")
        os.makedirs(figdir, exist_ok=True)
        for script in ("fig_main.py", "fig_fix.py", "fig_pedagogy.py", "fig_sensor.py", "fig_transfer.py",
                       "fig_tag.py", "fig_cells_si.py", "fig_second.py", "figures.py"):
            p = os.path.join(rep, "src", script)
            if os.path.exists(p):
                run([PY, p], rep, f"regenerate via {script}", quiet=True)
        # compare only the figures the documents actually include: the source tree may hold older
        # renders of figures that no longer appear, and shipping those invites confusion
        import re as _re
        tex_all = "".join(open(os.path.join(work, "source", t), encoding="utf-8").read()
                          for t in ("main.tex", "supplementary.tex"))
        included = set(_re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", tex_all))
        shipped = os.path.join(work, "source", "figures")
        tally = {"byte": 0, "text": 0}
        for f in sorted(glob.glob(os.path.join(shipped, "*.pdf"))):
            if os.path.basename(f) not in included:
                continue
            made = os.path.join(figdir, os.path.basename(f))
            if not os.path.exists(made):
                print(f"  \u2717 {os.path.basename(f)} was not regenerated")
                fails.append(os.path.basename(f))
            else:
                byte_same = filecmp.cmp(f, made, shallow=False)
                text_same = textlayer(f) == textlayer(made)
                # the two comparisons are reported separately: a figure can be regenerated with an
                # identical text layer and a different byte stream (font subsetting, timestamps), and
                # calling that "byte for byte" would overstate what this check establishes
                if byte_same:
                    tally["byte"] += 1
                    print(f"  \u2713 {os.path.basename(f)} is byte-identical to the shipped figure")
                elif text_same:
                    tally["text"] += 1
                    print(f"  \u2713 {os.path.basename(f)} has an identical text layer to the shipped "
                          f"figure (bytes differ: {os.path.getsize(f)} vs {os.path.getsize(made)})")
                else:
                    print(f"  \u2717 {os.path.basename(f)} differs in both bytes and text layer")
                    fails.append(os.path.basename(f))

        print(f"  \u00b7 {tally['byte']} figure(s) byte-identical, {tally['text']} matched on the "
              f"text layer only (a different font stack, not a different number)")

    print("documents rebuilt from the copy")
    srcdir = os.path.join(work, "source")
    for tex, shipped_pdf in (("main.tex", "manuscript.pdf"), ("supplementary.tex", "supplementary.pdf")):
        # two passes after bibtex are needed: one to read the .bbl and rewrite the .aux, one to
        # resolve the citations that the first pass wrote out
        run(["pdflatex", "-interaction=nonstopmode", tex], srcdir, f"pdflatex {tex} (1)")
        if tex == "main.tex":
            run(["bibtex", "main"], srcdir, "bibtex main")
        run(["pdflatex", "-interaction=nonstopmode", tex], srcdir, f"pdflatex {tex} (2)")
        run(["pdflatex", "-interaction=nonstopmode", tex], srcdir, f"pdflatex {tex} (3)")
        made = os.path.join(srcdir, tex.replace(".tex", ".pdf"))
        ref = os.path.join(work, shipped_pdf)
        if not (os.path.exists(made) and os.path.exists(ref)):
            print(f"  \u2717 {tex}: cannot compare")
            fails.append(tex)
            continue
        pm, pr = pages(made), pages(ref)
        same_pages = pm == pr
        same_text = textlayer(made).split() == textlayer(ref).split()
        mp = "\u2713" if same_pages else "\u2717"
        mt = "\u2713" if same_text else "\u2717"
        print(f"  {mp} {tex}: {pm} pages vs {pr} shipped")
        print(f"  {mt} {tex}: text layer identical to the shipped PDF")
        if not (same_pages and same_text):
            fails.append(tex)

    if not a.keep:
        shutil.rmtree(tmp, ignore_errors=True)
    else:
        print(f"kept: {work}")
    print()
    if fails:
        print(f"RELEASE CHECK FAILED ({len(fails)}): {fails}")
        return 1
    if partial:
        print("RELEASE CHECK PARTIAL: gates and both PDFs reproduced; the figure rebuild was "
              "skipped for a missing dependency (exit 2, not a pass)")
        return 2
    print("RELEASE SELF-CHECK PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

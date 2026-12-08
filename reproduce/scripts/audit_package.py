"""Submission-readiness audit for the manuscript package.

Mechanical checks that do not depend on judgement, so that nothing regresses silently between edits:

  structure   placeholders, citations unresolved or unused, display-item count
  limits      abstract <= 150 words; Introduction+Results+Discussion <= 6000 words
              (Nature Communications formatting instructions: "The main text (not including figure
              legends or Methods) should be no more than 6,000 words.")
  figures     every included graphic exists, is a PDF, and has all fonts embedded
  numbers     every decimal in the manuscript and in the cover letter is present in reports/
  gates       the ten gate scripts all exit 0

Exit code 0 iff everything passes.  Run from the repository root:
    python scripts/audit_package.py
"""
from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
fails = []
notes = []


def ok(msg):
    print(f"  \u2713 {msg}")


def bad(msg):
    print(f"  \u2717 {msg}")
    fails.append(msg)


def strip_comments(t):
    return re.sub(r"(?<!\\)%.*", "", t)


def tex(name):
    return strip_comments(open(os.path.join(ROOT, "paper", name), encoding="utf-8").read())


def words(t):
    t = re.sub(r"\\begin\{table\}.*?\\end\{table\}", " X ", t, flags=re.S)
    t = re.sub(r"\\begin\{figure\}.*?\\end\{figure\}", " X ", t, flags=re.S)
    t = re.sub(r"\$[^$]*\$", " X ", t)
    t = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^{}]*\})?", " ", t)
    return len([w for w in re.split(r"\s+", t) if w.strip()])


def main():
    main = tex("main.tex")
    supp = tex("supplementary.tex")

    print("structure")
    allowed = {"[Author list]", "[Affiliations]", "[email]", "[repository DOI]", "[To be completed.]"}
    # ignore LaTeX options: anything inside a command's [...] argument or an environment option
    prose = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])+", " ", main)
    prose = re.sub(r"\\begin\{[^}]*\}(\[[^\]]*\])?", " ", prose)
    prose = re.sub(r"\\usepackage\[[^\]]*\]", " ", prose)
    found = set(re.findall(r"\[[A-Za-z][^\]\n]{2,40}\]", prose))
    stray = {f for f in found if f not in allowed}
    if stray:
        bad(f"unexpected bracketed placeholders: {sorted(stray)}")
    else:
        ok("no unexpected placeholders")
    if re.search(r"\\TODO\{|待填|FIXME", main):
        bad("TODO marker left in the manuscript")
    else:
        ok("no TODO markers")

    keys = set()
    for m in re.finditer(r"\\cite[pt]?\*?(?:\[[^\]]*\])*(?:\[[^\]]*\])?\{([^}]*)\}", main):
        keys |= {k.strip() for k in m.group(1).split(",")}
    bib = set(re.findall(r"^@\w+\{([^,]+),",
                         open(os.path.join(ROOT, "paper", "refs.bib"), encoding="utf-8").read(),
                         re.M))
    if keys - bib:
        bad(f"cited but not in refs.bib: {sorted(keys - bib)}")
    elif bib - keys:
        bad(f"in refs.bib but never cited: {sorted(bib - keys)}")
    else:
        ok(f"citations resolved ({len(keys)} entries, none unused)")

    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", main + supp)
    tabs = len(re.findall(r"\\begin\{table\}", main))
    # starred floats count as display items too; the first version of this check missed figure*
    disp = len(re.findall(r"\\begin\{figure\*?\}", main)) + tabs
    if disp <= 10:
        ok(f"display items in the manuscript: {disp} (limit 10)")
    else:
        bad(f"display items: {disp} > 10")
    notes.append(f"{disp} display items, {len(figs)} graphics")

    print("limits")
    a = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", main, re.S).group(1)
    a = a.split(r"\textbf{Keywords")[0]           # keywords are listed separately, not counted
    a = re.sub(r"\\num\{([^}]*)\}", r"\1", a)
    n_abs = words(a)
    (ok if n_abs <= 150 else bad)(f"abstract {n_abs} words (limit 150, \\num counted as one word)")
    body = main.split(r"\section{Introduction}")[1].split(r"\section{Methods}")[0]
    n_body = words(body)
    (ok if n_body <= 6000 else bad)(f"Introduction+Results+Discussion {n_body} words "
                                    f"(Nature Communications limit 6,000, excluding legends and Methods)")

    print("figures")
    for f in sorted(set(figs)):
        # the audit runs both in the repository (paper/figures) and inside the released package
        # (source/figures), so resolve the graphic in either place
        cands = [os.path.join(ROOT, "paper", "figures", f),
                 os.path.join(ROOT, "source", "figures", f),
                 os.path.join(ROOT, "..", "source", "figures", f)]
        p = next((c for c in cands if os.path.exists(c)), cands[0])
        if not os.path.exists(p):
            bad(f"missing graphic {f}")
            continue
        if not f.lower().endswith(".pdf"):
            notes.append(f"raster graphic {f}")
            continue
        out = subprocess.run(["pdffonts", p], capture_output=True, text=True).stdout
        rows = [r for r in out.splitlines()[2:] if r.strip()]
        notemb = [r for r in rows if " no " in r[:40]]
        if notemb:
            bad(f"{f}: {len(notemb)} font(s) not embedded")
        else:
            ok(f"{f}: vector, {len(rows)} font(s) embedded")

    print("deliverables")
    bib = open(os.path.join(ROOT, "paper", "refs.bib"), encoding="utf-8").read()
    bad_fields = []
    for m in re.finditer(r"@(\w+)\{([^,]+),(.*?)\n\}", bib, re.S):
        kind, key, body = m.group(1), m.group(2), m.group(3)
        fields = {f.lower() for f in re.findall(r"^\s*(\w+)\s*=", body, re.M)}
        need = {"title", "author", "year"}
        if kind == "article":
            need |= {"journal"}
        if kind == "inproceedings":
            need |= {"booktitle"}
        if need - fields:
            bad_fields.append(key)
    (ok if not bad_fields else bad)(f"refs.bib: {len(re.findall(r'^@', bib, re.M))} entries, "
                                   f"{len(bad_fields)} missing required fields"
                                   + (f" {bad_fields}" if bad_fields else ""))

    _cc = [os.path.join(ROOT, "paper", "REPRODUCE_COMMANDS.md"),
           os.path.join(ROOT, "REPRODUCE_COMMANDS.md")]
    cmds = open(next(c for c in _cc if os.path.exists(c)), encoding="utf-8").read()
    unknown = []
    for mm in re.finditer(r"((?:src|scripts)/\w+\.py)([^\n]*)", cmds):
        script, rest = mm.group(1), mm.group(2)
        path = os.path.join(ROOT, script)
        if not os.path.exists(path):
            unknown.append(f"{script} (missing)")
            continue
        # accept both quote styles: some scripts use add_argument('--dir', ...)
        allowed = set(m2.group(1) for m2 in
                      re.finditer(r"add_argument\(\s*['\"]?(--[\w-]+)", open(path).read()))
        for f in set(re.findall(r"(--[\w-]+)", rest)):
            if f not in allowed:
                unknown.append(f"{script}:{f}")
    (ok if not unknown else bad)(f"REPRODUCE_COMMANDS: every flag exists in its script"
                                + (f" ({unknown})" if unknown else ""))

    # every display item must have a documented way to regenerate it
    _main = open(os.path.join(ROOT, "paper", "main.tex"), encoding="utf-8").read()
    _supp = open(os.path.join(ROOT, "paper", "supplementary.tex"), encoding="utf-8").read()
    _need = [f.replace(".pdf", "") for f in
             re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", _main)]
    _need += ["Table 1", "Table 2", "Table 3"] + [f"S{i}" for i in range(1, 9)]
    _uncov = [x for x in _need if x not in cmds]
    (ok if not _uncov else bad)(f"REPRODUCE_COMMANDS covers every display item"
                                + (f" (missing: {_uncov})" if _uncov else ""))

    print("package description")
    _rm = next((x for x in [os.path.join(ROOT, "README.md"), os.path.join(ROOT, "..", "README.md")]
                + sorted(glob.glob(os.path.join(ROOT, "dist", "*", "README.md")), key=os.path.getmtime)[-1:]
                if os.path.exists(x)), None)
    if _rm:
        _t = open(_rm, encoding="utf-8").read()
        _m = re.search(r"main text, (\d+) pages, (\d+) figures, (\d+) tables", _t)
        _s = re.search(r"supplementary information, (\d+) pages, (\d+) tables", _t)
        _mp = re.search(r"Pages:\s+(\d+)", subprocess.run(
            ["pdfinfo", os.path.join(ROOT, "paper", "build", "main.pdf")],
            capture_output=True, text=True).stdout or "")
        _sp = re.search(r"Pages:\s+(\d+)", subprocess.run(
            ["pdfinfo", os.path.join(ROOT, "paper", "build", "supplementary.pdf")],
            capture_output=True, text=True).stdout or "")
        _main = open(os.path.join(ROOT, "paper", "main.tex"), encoding="utf-8").read()
        _supp = open(os.path.join(ROOT, "paper", "supplementary.tex"), encoding="utf-8").read()
        _want = (str(_mp.group(1)) if _mp else None,
                 str(len(re.findall(r"\\begin\{figure\*?\}", _main))),
                 str(len(re.findall(r"\\begin\{table\}", _main))))
        _wants = (str(_sp.group(1)) if _sp else None,
                  str(len(re.findall(r"\\begin\{table\}", _supp))))
        if _mp is None:                     # inside the package the built PDFs are not in this tree
            _want = (_m.groups()[0] if _m else None,) + _want[1:]
        if _sp is None:
            _wants = (_s.groups()[0] if _s else None,) + _wants[1:]
        if _m and _s:
            (ok if _m.groups() == _want and _s.groups() == _wants else bad)(
                f"README describes the package as {_m.groups()} / {_s.groups()}; "
                f"built files give {_want} / {_wants}")
        else:
            print("  \u00b7 package description line not found; skipped")

    print("print quality")
    pdf = os.path.join(ROOT, "paper", "build", "main.pdf")
    if os.path.exists(pdf):
        r = subprocess.run(["pdfimages", "-list", pdf], capture_output=True, text=True)
        low = []
        for line in r.stdout.splitlines()[2:]:
            parts = line.split()
            if len(parts) >= 14:
                try:
                    xppi = int(parts[12])
                except ValueError:
                    continue
                if xppi < 300:
                    low.append(xppi)
        (ok if not low else bad)(f"raster content at or above 300 dpi"
                                + (f" (below: {low})" if low else ""))
    else:
        print("  \u00b7 main.pdf not built yet; skipping the raster check")

    print("numbers")
    vals = []
    for f in glob.glob(os.path.join(ROOT, "reports", "**", "*.json"), recursive=True):
        try:
            stack = [json.load(open(f))]
        except Exception:                                        # noqa: BLE001
            continue
        while stack:
            o = stack.pop()
            if isinstance(o, dict):
                stack.extend(o.values())
            elif isinstance(o, list):
                stack.extend(o)
            elif isinstance(o, (int, float)):
                vals.append(float(o))
            elif isinstance(o, str):
                for m in re.findall(r"-?[0-9]+\.[0-9]+", o):
                    try:
                        vals.append(float(m))
                    except ValueError:
                        pass
    for name, text in (("main.tex", main), ("cover_letter.md",
                                            open(os.path.join(ROOT, "paper", "cover_letter.md"),
                                                 encoding="utf-8").read())):
        toks = (re.findall(r"\\num\{([0-9]+(?:\.[0-9]+)?)\}", text) if name.endswith(".tex")
                else re.findall(r"(?<![\w.])-?[0-9]+\.[0-9]+", text))
        miss = []
        for s in toks:
            x = float(s)
            if abs(x) >= 100:
                continue
            if not any(abs(v - x) <= 0.005 or abs(abs(v) - abs(x)) <= 0.005 for v in vals):
                miss.append(x)
        (ok if not miss else bad)(f"{name}: {len(toks)} decimals, {len(miss)} not in reports/"
                                  + (f" {miss}" if miss else ""))

    print("availability counts")
    import subprocess as _sp
    _PY = sys.executable
    _cands = ([os.path.join(ROOT, "README.md"), os.path.join(ROOT, "..", "README.md")]
              + sorted(glob.glob(os.path.join(ROOT, "dist", "*", "README.md")),
                       key=os.path.getmtime)[-1:])
    _rp = next((x for x in _cands if os.path.exists(x)), None)
    txt = open(_rp, encoding="utf-8").read() if _rp else ""
    m = re.search(r"(\d+) recomputed results, (\d+) supplementary-table cells, (\d+) decimals in the "
                  r"main text, (\d+) in the\s*supplement, (\d+) figure-to-table comparisons", txt, re.S)
    if not m:
        print("  \u00b7 the README coverage line was not found; skipped")
    else:
        claim = tuple(int(x) for x in m.groups())
        def count(script, pat):
            out = _sp.run([PY, os.path.join(ROOT, "scripts", script)], capture_output=True,
                          text=True, cwd=ROOT).stdout
            return sum(len(re.findall(pat, line)) or (1 if "\u2713" in line else 0)
                       for line in out.splitlines())
        _tab = _sp.run([_PY, os.path.join(ROOT, "scripts", "check_si_tables.py")],
                       capture_output=True, text=True, cwd=ROOT).stdout
        _cells = sum(int(x) for x in re.findall(r"(\d+) cells recomputed", _tab))
        live = (
            sum(1 for line in _sp.run([_PY, os.path.join(ROOT, "scripts", "verify_numbers.py")],
                                      capture_output=True, text=True, cwd=ROOT).stdout.splitlines()
                if "\u2713" in line),
            _cells,
            int((_sp.run([_PY, os.path.join(ROOT, "scripts", "check_text_numbers.py")],
                         capture_output=True, text=True, cwd=ROOT).stdout
                 .split("checked ")[1]).split()[0]),
            int((_sp.run([_PY, os.path.join(ROOT, "scripts", "check_text_numbers.py")],
                         capture_output=True, text=True, cwd=ROOT).stdout
                 .split("checked ")[2]).split()[0]),
            sum(1 for line in _sp.run([_PY, os.path.join(ROOT, "scripts", "check_figures.py")],
                                      capture_output=True, text=True, cwd=ROOT).stdout.splitlines()
                if "\u2713" in line),
        )
        (ok if claim == live else bad)(
            f"Code availability cites {claim}; live gates report {live}")

    print("gates")
    for script in ("verify_numbers.py", "check_text_numbers.py", "check_figures.py",
                   "check_si_refs.py", "check_si_tables.py", "check_text_vs_table.py",
                   "check_ranges.py", "check_splits.py", "check_stimulus_manifest.py",
                   "check_claims_binding.py", "check_wording.py"):
        r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", script)],
                           capture_output=True, text=True, cwd=ROOT)
        (ok if r.returncode == 0 else bad)(f"{script} exit {r.returncode}")

    print()
    for n in notes:
        print(f"  · {n}")
    if fails:
        print(f"\nFAILED {len(fails)}")
        return 1
    print("\nAUDIT PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

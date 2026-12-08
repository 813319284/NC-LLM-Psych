"""Cross-check every decimal quoted in main.tex and supplementary.tex against reports/.

Scope of the guarantee (read this before relying on it): each quoted decimal is looked up in the pooled
list of every number appearing anywhere in reports/, with a tolerance of 0.005. That makes this a **typo
net**: a value that is far from every artefact number is caught, but a substitution between two nearby
values (0.983 for 0.987, say) is not, because both fall inside the tolerance of some artefact value.
Attribution -- this value is the right number for this table cell -- is guaranteed by
verify_numbers.py, which recomputes each gated quantity from the artefact that produced it, and, for the
quantities it does not cover, by the manual audit recorded in relay/DECISIONS.md.
"""
import glob, json, os, re, sys

TOKENS = re.compile(r"\\num\{([0-9]+(?:\.[0-9]+)?)\}|\$([+-]?[0-9]+\.[0-9]+)\$")

def harvest(obj, out):
    if isinstance(obj, dict):
        for v in obj.values(): harvest(v, out)
    elif isinstance(obj, list):
        for v in obj: harvest(v, out)
    elif isinstance(obj, (int, float)):
        out.append(float(obj))
    elif isinstance(obj, str):
        for m in re.findall(r"-?[0-9]+\.[0-9]+", obj):
            try: out.append(float(m))
            except ValueError: pass

def main():
    vals = []
    for f in glob.glob("reports/**/*.json", recursive=True):
        try:
            harvest(json.load(open(f)), vals)
        except Exception:
            pass
    vals = sorted(vals)
    total, bad = 0, []
    # both files: the supplementary carries six tables whose cells are numbers too, and nothing else
    # checks them (the main text check used to stop at main.tex)
    for name in ("main.tex", "supplementary.tex"):
        text = open(f"paper/{name}").read()
        checked, missing = 0, []
        for m in TOKENS.finditer(text):
            s = m.group(1) or m.group(2)
            x = float(s)
            if abs(x) >= 100:      # years, page numbers etc.
                continue
            checked += 1
            hit = (any(abs(v - x) <= 0.005 for v in vals)
                   or any(abs(abs(v) - abs(x)) <= 0.005 for v in vals))
            if not hit:
                line = text[:m.start()].count("\n") + 1
                missing.append((line, x))
        total += checked
        print(f"checked {checked} quoted numbers in {name}; {len(missing)} not found in reports/")
        for line, x in missing:
            print(f"  {name}:{line}  {x}")
        bad += [(name, line, x) for line, x in missing]
    return 0 if not bad else 1

if __name__ == "__main__":
    sys.exit(main())

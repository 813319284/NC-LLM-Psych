"""Every range and count the text states must be the range and count the artefacts give.

The per-number gates check that a number exists somewhere in `reports/`. They do not check the claim
around it: "positive in four of the six models", "0.61 to 0.96", "1.6 to 7.0 fold". Those go stale
whenever an artefact is refreshed, and a reader cannot tell a stale range from a wrong one. Each entry
below names the sentence fragment, the quantity, and how the range is computed.
"""
import glob
import json
import os
import re
import sys

import numpy as np

FAILS = []


def claim(name, text_pat, want_lo, want_hi, tol=0.015):
    tex = open("paper/main.tex", encoding="utf-8").read()
    m = re.search(text_pat, tex)
    if not m:
        FAILS.append(f"{name}: sentence not found")
        return
    lo, hi = float(m.group(1)), float(m.group(2))
    ok = abs(lo - want_lo) <= tol and abs(hi - want_hi) <= tol
    print(f"  {'✓' if ok else '✗'} {name}: text {lo:g}–{hi:g} vs artefacts {want_lo:g}–{want_hi:g}")
    if not ok:
        FAILS.append(name)


WORDS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7}


def count_claim(name, text_pat, want, pattern=None):
    tex = open("paper/main.tex", encoding="utf-8").read()
    m = re.search(text_pat, tex)
    got = None
    if m:
        raw = m.group(1)
        got = int(raw) if raw.isdigit() else WORDS.get(raw.lower())
    ok = got == want
    print(f"  {'✓' if ok else '✗'} {name}: text {got} vs artefacts {want}")
    if not ok:
        FAILS.append(name)


def e14_ratios():
    out = {}
    for p in sorted(glob.glob("reports/e14/*_cb.json")):
        d = json.load(open(p))
        pi = d["per_item"]
        ym = np.array([r["other_m"] for r in pi], float)
        ys = np.array([1.0 if r["y_self"] else -1.0 for r in pi])
        yo = np.array([1.0 if r["y_other"] else -1.0 for r in pi])
        X = np.stack([np.ones(len(pi)), yo, ys], 1)
        b, *_ = np.linalg.lstsq(X, ym, rcond=None)
        out[d["model"]] = b[2] / b[1]
    return out


def e24_ratios():
    out = {}
    for m in ("qwen3b", "qwen7b", "qwen14b", "qwen32b", "mistral7b", "phi35"):
        d = json.load(open(f"reports/e24/{m}.json"))
        out[m] = (d["A_stats"]["k_self"] / d["A_stats"]["k_ana"],
                  d["B_stats"]["k_self"] / d["B_stats"]["k_ana"])
    return out


def e25_aware():
    vals = {}
    for k in ("qwen3b", "qwen7b", "qwen14b", "qwen32b", "mistral7b", "phi35"):
        d = json.load(open(f"reports/e25/{k}_v2.json"))
        vals[k] = (d["acc_aware"], d["leak"])
    return vals


def main():
    nat = e14_ratios()
    r = sorted(nat.values())
    claim("naturalistic ratio range", r"ranges from \\num\{([\d.]+)\} to \\num\{([\d.]+)\}", r[0], r[-1])
    above = sum(1 for v in nat.values() if v >= 0.885)
    count_claim("models with a ratio at or above 0.9",
                r"in (\w+) of the six\s+models the model's own evidence carries between", above)
    lab = e24_ratios()
    plain = sorted(v[0] for v in lab.values())
    named = [v[1] for v in lab.values() if v[1] > 0]
    fac = sorted(a / b for a, b in lab.values() if b > 0)
    claim("labelling factor range", r"reduces the leak by a factor of \\num\{([\d.]+)\} to \\num\{([\d.]+)\}", fac[0], fac[-1], tol=0.05)
    aw = e25_aware()
    lo = min(v[0] for k, v in aw.items() if k != "phi35")
    hi = max(v[0] for k, v in aw.items() if k != "phi35")
    claim("awareness rate range", r"models answer no on \\num\{([\d.]+)\} to\s*\\num\{([\d.]+)\}", lo, hi)
    lk = sorted(v[1] for k, v in aw.items() if k != "phi35")
    claim("awareness leak range", r"displaced by that\s+source by \\num\{([\d.]+)\} to \\num\{([\d.]+)\}", lk[0], lk[-1])
    print("RANGES CONSISTENT" if not FAILS else f"RANGE MISMATCH: {FAILS}")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())

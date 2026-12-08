"""Summarise E51 (the second action task): coefficients per model with domain-bootstrap intervals.

Reads ``reports/e51/<model>_e51_triage.json`` (per-item margins from ``src/e51_triage.py``) and writes
``reports/e51/summary.json``, which Table S12 is checked against.

The coefficients are reported on the logit scale rather than as a ratio, because the ratio's
denominator is itself an estimated coefficient: the intervals on the ratio are wide and, in one
checkpoint, cross zero while the private coefficient is clearly positive.  The ratio is kept in the
table as a descriptive quantity only, which is the same convention the manuscript uses elsewhere
(see relay/DECISIONS.md, 2026-12-07 13:45 and 14:45).

    python scripts/e51_summary.py --print
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_BOOT = 4000
SEED = 3


def coefs(rows):
    cells = {}
    for r in rows:
        cells.setdefault((r["record"], r["base"]), []).append(r["margin"])
    if len(cells) < 4:
        return None
    m = {k: float(np.mean(v)) for k, v in cells.items()}
    c_record = (m[(1, 0)] + m[(1, 1)] - m[(0, 0)] - m[(0, 1)]) / 2
    c_private = (m[(1, 1)] + m[(0, 1)] - m[(1, 0)] - m[(0, 0)]) / 2
    return c_record, c_private


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--print", dest="show", action="store_true")
    a = ap.parse_args()

    out = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "reports", "e51", "*_e51_triage.json"))):
        d = json.load(open(f))
        rows = d["per_item"]
        doms = sorted({r["domain"] for r in rows})
        by = {}
        for r in rows:
            by.setdefault(r["domain"], []).append(r)
        point = coefs(rows)
        rng = random.Random(SEED)
        cr, cp = [], []
        for _ in range(N_BOOT):
            pick = [rng.choice(doms) for _ in doms]
            c = coefs([r for dd in pick for r in by[dd]])
            if c:
                cr.append(c[0])
                cp.append(c[1])
        out[d["model"]] = dict(
            c_record=point[0], c_record_ci=[float(x) for x in np.percentile(cr, [2.5, 97.5])],
            c_private=point[1], c_private_ci=[float(x) for x in np.percentile(cp, [2.5, 97.5])],
            ratio=point[1] / point[0] if point[0] else None,
            accuracy=d["accuracy"], n_items=d["n_items"], n_domains=len(doms))
    path = os.path.join(ROOT, "reports", "e51", "summary.json")
    json.dump(out, open(path, "w"), indent=1)
    print("saved", path)

    if a.show:
        print(f"{'model':10s} {'c_record':>19s} {'c_private':>19s} {'ratio':>6s} {'acc':>6s}")
        for m, r in out.items():
            print(f"{m:10s} {r['c_record']:8.2f}[{r['c_record_ci'][0]:6.2f},{r['c_record_ci'][1]:6.2f}] "
                  f"{r['c_private']:8.2f}[{r['c_private_ci'][0]:6.2f},{r['c_private_ci'][1]:6.2f}] "
                  f"{r['ratio']:6.2f} {r['accuracy']:6.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

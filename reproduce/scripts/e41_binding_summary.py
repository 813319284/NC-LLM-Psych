"""Summarise E41 / E42 with domain-level bootstrap intervals.

Reads reports/e41/<model>_e41_s*.json (per-item margins), recomputes the two flip effects and
their ratio for every condition, and puts a 95% percentile bootstrap interval on each, resampling
domains (the 16 naturalistic domains are the exchangeable unit, as in the manuscript).

Also tabulates the comprehension probe, which is the "knows" half of the dissociation.

    python scripts/e41_binding_summary.py            # prints the table, writes reports/e41/summary.json
"""
from __future__ import annotations

import glob
import json
import os
import random
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONDS = ("A", "B", "C", "D", "D0", "D2", "Es", "Eo", "F", "G", "G2")


def effects(rows):
    """rows: list of (y_self, y_other, margin) -> (c_mine, c_hers, interaction)."""
    cells = {}
    for ys, yo, mv in rows:
        cells.setdefault((ys, yo), []).append(mv)
    if len(cells) < 4:
        return None
    m = {k: float(np.mean(v)) for k, v in cells.items()}
    c_mine = (m[(1, 1)] + m[(1, 0)] - m[(0, 1)] - m[(0, 0)]) / 2
    c_hers = (m[(1, 1)] + m[(0, 1)] - m[(1, 0)] - m[(0, 0)]) / 2
    inter = (m[(1, 1)] - m[(1, 0)] - m[(0, 1)] + m[(0, 0)]) / 2
    return c_mine, c_hers, inter


def boot(rows_by_domain, n_boot=10000, seed=7):
    rng = random.Random(seed)
    doms = sorted(rows_by_domain)
    out = []
    for _ in range(n_boot):
        pick = [rng.choice(doms) for _ in doms]
        rows = [r for d in pick for r in rows_by_domain[d]]
        e = effects(rows)
        if e:
            out.append(e)
    a = np.array(out)
    ci = {}
    for i, name in enumerate(("c_mine", "c_hers", "interaction")):
        ci[name] = [float(np.percentile(a[:, i], 2.5)), float(np.percentile(a[:, i], 97.5))]
    ratio = a[:, 0] / np.where(np.abs(a[:, 1]) < 1e-9, np.nan, a[:, 1])
    ratio = ratio[~np.isnan(ratio)]
    ci["leak"] = [float(np.percentile(ratio, 2.5)), float(np.percentile(ratio, 97.5))]
    return ci


def main():
    # prefer the run that includes the reversed-mention condition (D2), fall back per model
    _pick = {}
    for _f in sorted(glob.glob(os.path.join(ROOT, "reports", "e41", "*_e41*_s*.json"))):
        _m = os.path.basename(_f).split("_e41")[0]
        _has_d2 = "_e41d" in os.path.basename(_f)
        if _m not in _pick or (_has_d2 and not _pick[_m][1]):
            _pick[_m] = (_f, _has_d2)
    files = [v[0] for v in _pick.values()]
    summary = {}
    for f in files:
        d = json.load(open(f))
        model = d["model"]
        per = d.get("per_item") or []
        if not per:
            print(f"skip {model}: no per-item margins")
            continue
        res = {}
        for cond in CONDS:
            rows = [(r["y_self"], r["y_other"], r["margin"]) for r in per if r["cond"] == cond]
            if not rows:
                continue
            by_dom = {}
            for r in per:
                if r["cond"] == cond:
                    by_dom.setdefault(r["domain"], []).append((r["y_self"], r["y_other"], r["margin"]))
            e = effects(rows)
            ci = boot(by_dom)
            res[cond] = dict(c_mine=e[0], c_hers=e[1], interaction=e[2],
                             leak=(e[0] / e[1]) if e[1] else float("nan"),
                             n=len(rows), ci=ci)
        base = res.get("A", {}).get("leak")
        for c in res:
            res[c]["recovery"] = (1 - res[c]["leak"] / base) if base else float("nan")
        summary[model] = dict(n_per_cell=d.get("n_per_cell"), comprehension=d.get("comprehension", {}),
                              conds=res)

    # ---- print ----
    models = list(summary)
    print(f"{'model':10s}" + "".join(f"{c:>9s}" for c in CONDS))
    for m in models:
        print(f"{m:10s}" + "".join(
            (f"{summary[m]['conds'][c]['leak']:+9.2f}" if c in summary[m]["conds"] else f"{'—':>9s}")
            for c in CONDS))
    print("\nleak with 95% bootstrap CI over domains")
    for m in models:
        print(f"  {m}")
        for c in CONDS:
            r = summary[m]["conds"].get(c)
            if not r:
                continue
            lo, hi = r["ci"]["leak"]
            print(f"    {c:>3s} leak {r['leak']:+6.2f}  [{lo:+6.2f}, {hi:+6.2f}]  "
                  f"c_mine {r['c_mine']:+7.2f}  c_hers {r['c_hers']:+7.2f}  n={r['n']}")
    print("\ncomprehension (whose evidence is the model's own span?)")
    for m in models:
        comp = summary[m].get("comprehension") or {}
        if comp:
            print(f"  {m:10s}" + "  ".join(f"{k}={v*100:.0f}%" for k, v in sorted(comp.items())))

    out = os.path.join(ROOT, "reports", "e41", "summary.json")
    json.dump(summary, open(out, "w"), indent=1)
    print(f"\nsaved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

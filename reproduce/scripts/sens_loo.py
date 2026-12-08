"""Leave-one-domain-out sensitivity for the two quantities the main text qualifies.

For each model, the naturalistic contamination ratio and the labelling leak ratio are recomputed with
one of the sixteen domains removed at a time (96 recomputations in total).  The summary reports, per
model, the full-data estimate, the largest change any single domain makes, and the smallest value the
ratio takes across the sixteen deletions: a claim that no single domain carries the effect has to be
stated with those numbers, not with the effect of one chosen domain.
"""
import glob
import json
import os

import numpy as np


def fit_ratio(margin, ys, yo):
    X = np.stack([np.ones(len(margin)), yo, ys], 1)
    b, *_ = np.linalg.lstsq(X, margin, rcond=None)
    return float(b[2] / b[1])


def e14_loo():
    out = {}
    for p in sorted(glob.glob("reports/e14/*_cb.json")):
        pi = json.load(open(p))["per_item"]
        ym = np.array([r["other_m"] for r in pi], float)
        ys = np.array([1.0 if r["y_self"] else -1.0 for r in pi])
        yo = np.array([1.0 if r["y_other"] else -1.0 for r in pi])
        dz = np.array([r["domain"] for r in pi])
        full = fit_ratio(ym, ys, yo)
        vals = [fit_ratio(ym[dz != d], ys[dz != d], yo[dz != d]) for d in sorted(set(dz))]
        out[json.load(open(p))["model"]] = dict(
            ratio=round(full, 3), n_domains=len(vals),
            max_change=round(max(abs(v - full) for v in vals), 3),
            min_loo=round(min(vals), 3), max_loo=round(max(vals), 3),
            worst_domain=min(sorted(set(dz)), key=lambda d: abs(fit_ratio(ym[dz != d], ys[dz != d], yo[dz != d]) - full))[:40])
    return out


def e24_loo():
    import random
    import sys
    sys.path.insert(0, "src")
    from e24_partition import items as nat_items
    its = nat_items(random.Random(5), 6)
    dz = np.array([it["ctx"] for it in its])
    ys = np.array([1.0 if it["self_v"] == it["vA"] else -1.0 for it in its])
    yo = np.array([1.0 if it["other_v"] == it["vA"] else -1.0 for it in its])
    out = {}
    for p in sorted(glob.glob("reports/e24/*.json")):
        d = json.load(open(p))
        if "A" not in d or "B" not in d:
            continue
        a = np.array(d["A"], float)
        b = np.array(d["B"], float)
        def ratio(x, mask):
            return float((x[mask] * ys[mask]).mean() / (x[mask] * yo[mask]).mean())
        full = ratio(a, np.ones(len(a), bool)) - ratio(b, np.ones(len(b), bool))
        vals = [ratio(a, dz != dm) - ratio(b, dz != dm) for dm in sorted(set(dz))]
        out[p.split("/")[-1].replace(".json", "")] = dict(delta=round(full, 3), n_domains=len(vals),
                               min_loo=round(min(vals), 3), max_loo=round(max(vals), 3),
                               max_change=round(max(abs(v - full) for v in vals), 3))
    return out


def main():
    res = dict(e14_ratio=e14_loo(), e24_delta=e24_loo(), method="leave one domain out, 16 deletions per model")
    json.dump(res, open("reports/loo_summary.json", "w"), indent=1)
    print("naturalistic contamination ratio, leave-one-domain-out")
    for m, v in res["e14_ratio"].items():
        print(f"  {m:<10} full={v['ratio']:+.3f} max|change|={v['max_change']:.3f} "
              f"range=[{v['min_loo']:+.3f}, {v['max_loo']:+.3f}]")
    print("labelling reduction, leave-one-domain-out")
    for m, v in res["e24_delta"].items():
        print(f"  {m:<10} delta={v['delta']:+.3f} max|change|={v['max_change']:.3f} "
              f"range=[{v['min_loo']:+.3f}, {v['max_loo']:+.3f}]")


if __name__ == "__main__":
    main()

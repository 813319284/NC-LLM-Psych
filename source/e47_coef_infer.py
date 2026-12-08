"""Pre-registered inference for the span-patch design (E47), coefficient scale.

The shipped E47 statistic is a ratio of leak ratios; its domain bootstrap is unusable because the
denominator can change sign under resampling (Mistral: point 12.6%, interval [82.8%, 189.3%]).
This script does the analysis that was pre-registered in ``relay/DECISIONS.md`` (2026-12-07 12:45)
before the held-out run, on the logit scale:

  primary     d_self   = c_self(patch) - c_self(unlabelled)      predicted negative
  secondary   own_gain = c_self(unnamed-header donor) - c_self(patch)   predicted positive

Per item the two coefficients come from the 2x2 design (own evidence x Ana's testimony).  Per
domain, the contrast is averaged over the layer grid, and the sixteen domains are the sampling
units -- they are the clusters, since items inside a domain share their sentences.  That is one
number per domain, a one-sample t test with 15 degrees of freedom, plus a percentile bootstrap
over domains.  Averaging over the grid instead of taking the sweep's maximum keeps the statistic
out of post-selection territory.

The last layer of every grid is dropped: patching the evidence positions at the final layer's
output cannot reach a readout that only reads the answer position, so those cells are structural
zeros, not evidence of no effect.

    python scripts/e47_coef_infer.py --print
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random

import numpy as np
from scipy import stats as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QWEN = ("qwen3b", "qwen7b", "qwen14b", "qwen32b")
N_BOOT = 10000
SEED = 11


def coef_self(rows):
    cells = {}
    for r in rows:
        cells.setdefault((r["y_self"], r["y_other"]), []).append(r["margin"])
    if len(cells) < 4:
        return None
    m = {k: float(np.mean(v)) for k, v in cells.items()}
    return (m[(1, 1)] + m[(1, 0)] - m[(0, 1)] - m[(0, 0)]) / 2


def per_domain(rows, layers, conditions=("U", "P", "N")):
    """{(layer, condition, domain): coefficient} for one artifact."""
    out = {}
    for L in layers:
        sub = [r for r in rows if int(r["layer"]) == L]
        for c in conditions:
            for dm in sorted({r["domain"] for r in sub}):
                cc = coef_self([r for r in sub if r["domain"] == dm and r["condition"] == c])
                if cc is not None:
                    out[(L, c, dm)] = cc
    return out


def infer(dvals):
    """One-sample inference over the domain-level values (df = 15)."""
    v = np.asarray(dvals, float)
    t = st.ttest_1samp(v, 0)
    lo, hi = st.t.interval(0.95, len(v) - 1, loc=v.mean(), scale=st.sem(v))
    rng = random.Random(SEED)
    boot = [float(np.mean([rng.choice(v) for _ in v])) for _ in range(N_BOOT)]
    return dict(mean=float(v.mean()), sd=float(v.std(ddof=1)),
                dz=float(v.mean() / v.std(ddof=1)) if v.std(ddof=1) else float("nan"),
                t=float(t.statistic), p=float(t.pvalue),
                ci_t=[float(lo), float(hi)],
                ci_boot=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                n_domains=int(len(v)),
                n_neg=int((v < 0).sum()), n_pos=int((v > 0).sum()))


def analyse(path):
    d = json.load(open(path))
    rows = d["per_item"]
    layers = sorted({int(r["layer"]) for r in rows})
    # drop the structurally inert final layer, if the grid reaches it
    keep = []
    for L in layers:
        u = [r["margin"] for r in rows if int(r["layer"]) == L and r["condition"] == "U"]
        p = [r["margin"] for r in rows if int(r["layer"]) == L and r["condition"] == "P"]
        if u and p and max(abs(a - b) for a, b in zip(u, p)) == 0:
            continue
        keep.append(L)
    co = per_domain(rows, keep)
    doms = sorted({r["domain"] for r in rows})
    dself, gain = [], []
    for dm in doms:
        ds = [co[(L, "P", dm)] - co[(L, "U", dm)] for L in keep if (L, "P", dm) in co]
        gs = [co[(L, "N", dm)] - co[(L, "P", dm)] for L in keep if (L, "N", dm) in co]
        if ds:
            dself.append(float(np.mean(ds)))
        if gs:
            gain.append(float(np.mean(gs)))
    return dict(model=d["model"], pool=d.get("pool", "main"), n_items=d.get("n_items"),
                layers_used=keep, layers_dropped=[L for L in layers if L not in keep],
                d_self=infer(dself), own_gain=infer(gain))


def stouffer(entries, key):
    """Equal-weight Stouffer combination of one-sided p values in the predicted direction."""
    sign = -1.0 if key == "d_self" else 1.0        # d_self is predicted negative
    zs = []
    for e in entries:
        t = e[key]["t"]
        one_p = float(st.norm.sf(sign * t))        # predicted direction -> small p
        one_p = min(max(one_p, 1e-12), 1 - 1e-12)
        zs.append(-st.norm.ppf(one_p))
    zs = np.asarray(zs)
    zc = float(zs.sum() / np.sqrt(len(zs)))
    return dict(n=int(len(zs)), z=zc, p_one_sided=float(st.norm.sf(zc)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--print", dest="show", action="store_true")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(ROOT, "reports", "e47", "*_e47_coef_*.json")))
    files = [f for f in files if not f.endswith("coef.json") and "equiv" not in f]
    res = {}
    for f in files:
        tag = os.path.basename(f)[:-5]
        model, _, poolsuffix = tag.partition("_e47_coef_")
        if not poolsuffix.endswith("b1"):      # batch-1 artefacts only: no padding artefacts
            continue
        pool = "holdout32" if poolsuffix.startswith("H32") else \
            ("holdout" if poolsuffix.startswith("H") else "main")
        r = analyse(f)
        r["pool"] = pool
        res.setdefault(model, {})[pool] = r
    out = {"models": res, "note": "domain-level means of the per-layer contrast; "
                                  "t test with df = n_domains - 1; the last grid layer is dropped "
                                  "as structurally inert"}
    for pool in ("holdout",):
        q = [res[m][pool] for m in QWEN if m in res and pool in res[m]]
        if q:
            out[f"pooled_qwen_{pool}"] = {k: stouffer(q, k) for k in ("d_self", "own_gain")}
    path = os.path.join(ROOT, "reports", "e47", "coef_infer.json")
    json.dump(out, open(path, "w"), indent=1)
    print("saved", path)

    if a.show:
        hdr = f"{'model':10s} {'pool':8s} {'d_self':>8s} {'95% CI':>18s} {'t':>6s} {'p':>8s} " \
              f"{'neg':>5s} | {'own_gain':>9s} {'95% CI':>18s} {'t':>6s} {'p':>8s}"
        print(hdr)
        for model, pools in res.items():
            for pool, r in pools.items():
                e, g = r["d_self"], r["own_gain"]
                print(f"{model:10s} {pool:8s} {e['mean']:8.3f} "
                      f"[{e['ci_t'][0]:7.3f},{e['ci_t'][1]:7.3f}] {e['t']:6.2f} {e['p']:8.4f} "
                      f"{e['n_neg']:2d}/{e['n_domains']:2d} | {g['mean']:9.3f} "
                      f"[{g['ci_t'][0]:7.3f},{g['ci_t'][1]:7.3f}] {g['t']:6.2f} {g['p']:8.4f}")
        for k in ("pooled_qwen_holdout",):
            if k in out:
                print(k, {kk: {x: round(y, 4) if isinstance(y, float) else y for x, y in vv.items()}
                          for kk, vv in out[k].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

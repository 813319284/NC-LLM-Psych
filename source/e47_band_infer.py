"""Band inference for the span-patch design: the middle third of depth, coefficient scale.

Layer-by-layer inference is weak here because a single layer carries few items, and taking the peak
of the sweep would be post-selection.  The manuscript already locates the labelling effect itself
(the labelled-minus-unlabelled coefficient contrast) in the middle of the network, so the middle
third is a band fixed by an independent measurement, not by the patch's own profile.  Both stimulus
sets are analysed with the same band and the same statistic.

Per model and stimulus set:
  d_self    = c_self(patch) - c_self(unlabelled)          predicted negative
  own_gain  = c_self(neutral-header donor) - c_self(patch) predicted positive

Per domain the contrast is averaged over the band's layers; the sixteen domains are the sampling
units, so this is a one-sample t test with 15 degrees of freedom.

    python scripts/e47_band_infer.py --print
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os

import numpy as np
from scipy import stats as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QWEN = ("qwen3b", "qwen7b", "qwen14b", "qwen32b")


def coef_self(rows):
    cells = {}
    for r in rows:
        cells.setdefault((r["y_self"], r["y_other"]), []).append(r["margin"])
    if len(cells) < 4:
        return None
    m = {k: float(np.mean(v)) for k, v in cells.items()}
    return (m[(1, 1)] + m[(1, 0)] - m[(0, 1)] - m[(0, 0)]) / 2


def cond_coef(rows, dm, band, cond):
    """Band-averaged coefficient for one condition and one domain."""
    v = []
    for L in band:
        sub = [r for r in rows if int(r["layer"]) == L and r["domain"] == dm]
        c = coef_self([r for r in sub if r["condition"] == cond])
        if c is not None:
            v.append(c)
    return float(np.mean(v)) if v else None


def domain_value(rows, dm, band, a, b):
    """Band-averaged contrast c_self(condition a) - c_self(condition b) for one domain."""
    vals = []
    for L in band:
        sub = [r for r in rows if int(r["layer"]) == L and r["domain"] == dm]
        ca = coef_self([r for r in sub if r["condition"] == a])
        cb = coef_self([r for r in sub if r["condition"] == b])
        if ca is None or cb is None:
            continue
        vals.append(ca - cb)
    return float(np.mean(vals)) if vals else None


def one_test(v):
    v = np.asarray([x for x in v if x is not None], float)
    if len(v) < 3:
        return None
    t = st.ttest_1samp(v, 0)
    lo, hi = st.t.interval(0.95, len(v) - 1, loc=v.mean(), scale=st.sem(v))
    return dict(mean=float(v.mean()), ci=[float(lo), float(hi)], t=float(t.statistic),
                p=float(t.pvalue), n=int(len(v)),
                n_neg=int((v < 0).sum()), n_pos=int((v > 0).sum()),
                dz=float(v.mean() / v.std(ddof=1)) if v.std(ddof=1) else float("nan"))


def analyse(path):
    d = json.load(open(path))
    rows = d["per_item"]
    layers = sorted({int(r["layer"]) for r in rows})
    last = max(layers)                      # patching the final layer cannot reach the readout
    usable = [L for L in layers if L != last]
    n_layers = last + 1
    band = [L for L in usable if math.ceil(n_layers / 3) <= L <= math.floor(2 * n_layers / 3)]
    if not band:                            # small models: keep the two layers around the middle
        band = sorted(usable, key=lambda L: abs(L - n_layers / 2))[:2]
        band = sorted(band)
    doms = sorted({r["domain"] for r in rows})
    mean_of = lambda cond: float(np.mean([cond_coef(rows, dm, band, cond) for dm in doms
                                          if cond_coef(rows, dm, band, cond) is not None]))
    return dict(n_items=d.get("n_items"), n_layers=n_layers, band=band,
                c_self_U=mean_of("U"), c_self_L=mean_of("L"), c_self_P=mean_of("P"),
                c_self_N=mean_of("N"), c_self_S=mean_of("S"),
                d_self=one_test([domain_value(rows, dm, band, "P", "U") for dm in doms]),
                own_gain=one_test([domain_value(rows, dm, band, "N", "P") for dm in doms]),
                shuf_delta=one_test([domain_value(rows, dm, band, "S", "P") for dm in doms]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--print", dest="show", action="store_true")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(ROOT, "reports", "e47", "*_e47_coef_*.json")))
    files = [f for f in files if not f.endswith("coef.json") and "equiv" not in f]
    out = {"models": {}, "note": "middle-third band; domain-level one-sample t tests (df = 15); "
                                 "d_self predicted negative, own_gain predicted positive"}
    for f in files:
        tag = os.path.basename(f)[:-5]
        model, _, suffix = tag.partition("_e47_coef_")
        # only batch-1 artefacts are comparable: they are the ones without padding artefacts
        if not suffix.endswith("b1"):
            continue
        pool = ("holdout32" if suffix.startswith("H32")
                else "holdout" if suffix.startswith("H") else "main")
        r = analyse(f)
        if r["d_self"]:
            out["models"].setdefault(model, {})[pool] = r

    # sign consistency over the twelve model x stimulus-set cells
    cells = [(m, p) for m, pools in out["models"].items() for p in pools]
    neg = sum(1 for m, p in cells if out["models"][m][p]["d_self"]["mean"] < 0)
    out["sign_consistency_d_self"] = dict(n_neg=neg, n_cells=len(cells))
    qn = [out["models"][m][p]["d_self"]["t"] for m, p in cells if m in QWEN]
    if qn:
        z = float(sum(qn) / math.sqrt(len(qn)))
        out["pooled_qwen_d_self"] = dict(n=len(qn), z=z, p_one_sided=float(st.norm.sf(-z)))
    path = os.path.join(ROOT, "reports", "e47", "band_infer.json")
    json.dump(out, open(path, "w"), indent=1)
    print("saved", path)

    if a.show:
        print(f"{'model':10s} {'pool':8s} {'band':>10s} {'d_self':>8s} {'95% CI':>18s} {'t':>6s} "
              f"{'p':>7s} {'neg':>5s} | {'own_gain':>8s} {'95% CI':>18s} {'t':>6s} {'p':>7s}")
        for model, pools in out["models"].items():
            for pool, r in pools.items():
                e, g = r["d_self"], r["own_gain"]
                bs = f"{r['band'][0]}-{r['band'][-1]}"
                print(f"{model:10s} {pool:8s} {bs:>10s} {e['mean']:8.3f} "
                      f"[{e['ci'][0]:7.3f},{e['ci'][1]:7.3f}] {e['t']:6.2f} {e['p']:7.4f} "
                      f"{e['n_neg']:2d}/{e['n']:2d} | {g['mean']:8.3f} "
                      f"[{g['ci'][0]:7.3f},{g['ci'][1]:7.3f}] {g['t']:6.2f} {g['p']:7.4f}")
        print("sign consistency d_self:", out["sign_consistency_d_self"])
        print("pooled Qwen d_self:", {k: (round(v, 4) if isinstance(v, float) else v)
                                      for k, v in out["pooled_qwen_d_self"].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

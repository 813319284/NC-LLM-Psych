"""Summarise E48: owner-swap donor patching, domain-level inference.

Primary statistic per item is ``d_swap = o * (margin(inject swap) - margin(inject correct))`` with
``o = +1`` when the model's own value is option A, so that "the attribution follows the donor's
Ana" predicts a positive mean.  The secondary statistic is the same difference against the
neutral-header donor, which measures how much the labels in the donor do at all.

Per domain the statistic is averaged over the layers used, and the sixteen (or thirty-two) domains
are the sampling units.

    python scripts/e48_summary.py --print
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
from scipy import stats as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def one(v):
    v = np.asarray(v, float)
    if len(v) < 3:
        return None
    t = st.ttest_1samp(v, 0)
    lo, hi = st.t.interval(0.95, len(v) - 1, loc=v.mean(), scale=st.sem(v))
    return dict(mean=float(v.mean()), ci=[float(lo), float(hi)], t=float(t.statistic),
                p=float(t.pvalue), n=int(len(v)), n_pos=int((v > 0).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--print", dest="show", action="store_true")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(ROOT, "reports", "e48", "*.json")))
    files = [f for f in files if not f.endswith("summary.json")]
    out = {"experiments": {}, "note": "d_swap positive = the attribution follows the donor's Ana; "
                                      "domain-level one-sample t tests"}
    for f in files:
        d = json.load(open(f))
        rows = d["per_item"]
        layers = sorted({int(r["layer"]) for r in rows})
        doms = sorted({r["domain"] for r in rows})
        per_layer, band_swap, band_neutral = {}, [], []
        for L in layers:
            sub = [r for r in rows if int(r["layer"]) == L]
            dl = {}
            for dm in doms:
                v = [r["d_swap"] for r in sub if r["domain"] == dm]
                if v:
                    dl[dm] = float(np.mean(v))
            e = one(list(dl.values()))
            if e:
                per_layer[L] = e
        for dm in doms:
            vs = [r["d_swap"] for r in rows if r["domain"] == dm]
            vn = [r["d_neutral"] for r in rows if r["domain"] == dm]
            if vs:
                band_swap.append(float(np.mean(vs)))
            if vn:
                band_neutral.append(float(np.mean(vn)))
        out["experiments"][f"{d['model']}|{d['pool']}"] = dict(
            model=d["model"], pool=d["pool"], n_items=d["n_items"], layers=layers,
            base_leaks=d.get("base_leaks"), per_layer=per_layer,
            d_swap=one(band_swap), d_neutral=one(band_neutral))
    path = os.path.join(ROOT, "reports", "e48", "summary.json")
    json.dump(out, open(path, "w"), indent=1)
    print("saved", path)

    if a.show:
        print(f"{'model|pool':22s} {'layers':>12s} {'d_swap':>8s} {'95% CI':>18s} {'t':>6s} "
              f"{'p':>7s} {'pos':>5s} | {'d_neutral':>9s} {'p':>7s}")
        for k, r in out["experiments"].items():
            s, n = r["d_swap"], r["d_neutral"]
            if not s:
                continue
            ls = f"{r['layers'][0]}-{r['layers'][-1]}"
            print(f"{k:22s} {ls:>12s} {s['mean']:8.3f} [{s['ci'][0]:7.3f},{s['ci'][1]:7.3f}] "
                  f"{s['t']:6.2f} {s['p']:7.4f} {s['n_pos']:2d}/{s['n']:2d} | "
                  f"{n['mean']:9.3f} {n['p']:7.4f}" if n else f"{k:22s} {ls:>12s} {s['mean']:8.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Depth profile of the patch transfer on the coefficient scale, with usable intervals.

The shipped recovery is ``(leak_P - leak_U) / (leak_L - leak_U)`` where ``leak = c_self / c_her``.
Two ratios pile up: when the patch removes the leak the numerator tends to zero, and the outer
denominator is a difference of ratios that resamples across zero, so the interval is meaningless
(Mistral: point 12.6%, interval [82.8%, 189.3%] -- the point estimate falls outside its own
interval).

The same quantity on coefficients keeps the shape of the design but drops the inner ratio:

    recovery_c = (c_self(patch) - c_self(unlabelled)) / (c_self(labelled) - c_self(unlabelled))

The denominator is the labelling effect itself, which is large and clearly separated from zero in
every checkpoint (t between 2.0 and 5.4 on the domain scale), so the ratio is stable and its
domain bootstrap is interpretable.  This script reports it per layer and at the sweep's peak.

    python scripts/e47_recovery_profile.py --print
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
SEED = 11


def coef_self(rows):
    cells = {}
    for r in rows:
        cells.setdefault((r["y_self"], r["y_other"]), []).append(r["margin"])
    if len(cells) < 4:
        return None
    m = {k: float(np.mean(v)) for k, v in cells.items()}
    return (m[(1, 1)] + m[(1, 0)] - m[(0, 1)] - m[(0, 0)]) / 2


def layer_cells(rows, L):
    """{condition: {domain: c_self}} at one layer."""
    sub = [r for r in rows if int(r["layer"]) == L]
    out = {}
    for c in sorted({r["condition"] for r in sub}):
        out[c] = {dm: coef_self([r for r in sub if r["domain"] == dm and r["condition"] == c])
                  for dm in sorted({r["domain"] for r in sub})}
    return out


def rec_of(c, dm):
    """Coefficient-scale recovery for one domain."""
    try:
        den = c["L"][dm] - c["U"][dm]
        return (c["P"][dm] - c["U"][dm]) / den if den else None
    except KeyError:
        return None


def analyse(c):
    doms = sorted(c["U"])
    vals = [rec_of(c, dm) for dm in doms]
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    if not vals:
        return None
    rng = random.Random(SEED)
    boot = []
    for _ in range(N_BOOT):
        pick = [rng.choice(doms) for _ in doms]
        vs = [v for v in (rec_of(c, dm) for dm in pick) if v is not None and np.isfinite(v)]
        if vs:
            boot.append(float(np.mean(vs)))
    return dict(rec=float(np.mean(vals)), n_domains=len(vals),
                ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                n_pos=int(sum(v > 0 for v in vals)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--print", dest="show", action="store_true")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(ROOT, "reports", "e47", "*_e47_coef_*.json")))
    files = [f for f in files if not f.endswith("coef.json") and "equiv" not in f]
    out = {"models": {}, "note": "recovery on the coefficient scale; intervals are domain "
                                 "bootstraps; the final grid layer is structurally inert and skipped"}
    for f in files:
        tag = os.path.basename(f)[:-5]
        model, _, suffix = tag.partition("_e47_coef_")
        if not suffix.endswith("b1"):          # batch-1 artefacts only: no padding artefacts
            continue
        pool = "holdout32" if suffix.startswith("H32") else \
            ("holdout" if suffix.startswith("H") else "main")
        d = json.load(open(f))
        rows = d["per_item"]
        layers = sorted({int(r["layer"]) for r in rows})
        prof = {}
        for L in layers:
            c = layer_cells(rows, L)
            if "L" not in c:
                continue
            r = analyse(c)
            if r:
                prof[L] = r
        if not prof:
            continue
        peak = max(prof, key=lambda k: prof[k]["rec"])
        out["models"].setdefault(model, {})[pool] = dict(profile=prof, peak_layer=peak,
                                                         peak=prof[peak])
    path = os.path.join(ROOT, "reports", "e47", "recovery_profile.json")
    json.dump(out, open(path, "w"), indent=1)
    print("saved", path)

    if a.show:
        for model, pools in out["models"].items():
            for pool, r in pools.items():
                print(f"\n{model} [{pool}] peak L{r['peak_layer']} "
                      f"{100 * r['peak']['rec']:.1f}% "
                      f"[{100 * r['peak']['ci'][0]:.1f},{100 * r['peak']['ci'][1]:.1f}]")
                for L, e in r["profile"].items():
                    print(f"  L{int(L):>3d} {100 * e['rec']:7.1f}% "
                          f"[{100 * e['ci'][0]:7.1f},{100 * e['ci'][1]:7.1f}] "
                          f"pos {e['n_pos']:2d}/{e['n_domains']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

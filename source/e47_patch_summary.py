"""Summarise E47 (patch transfer at the evidence span) with domain-level bootstrap intervals.

For each model: the peak of the layer sweep, the recovery at that layer together with its 95%
percentile bootstrap interval over domains, and the three controls at the same layer — the identity
patch (must be zero), the shuffled patch, and the unnamed-header donor (segmentation without
ownership).

    python scripts/e47_patch_summary.py
"""
from __future__ import annotations

import glob
import json
import os
import random
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def leak(rows):
    cells = {}
    for r in rows:
        cells.setdefault((r["y_self"], r["y_other"]), []).append(r["margin"])
    if len(cells) < 4:
        return float("nan")
    m = {k: float(np.mean(v)) for k, v in cells.items()}
    cm = (m[(1, 1)] + m[(1, 0)] - m[(0, 1)] - m[(0, 0)]) / 2
    ch = (m[(1, 1)] + m[(0, 1)] - m[(1, 0)] - m[(0, 0)]) / 2
    return cm / ch if ch else float("nan")


def boot_ci(rows, n_boot=4000, seed=3):
    rng = random.Random(seed)
    doms = sorted({r["domain"] for r in rows})
    by = {}
    for r in rows:
        by.setdefault(r["domain"], []).append(r)
    vals = []
    for _ in range(n_boot):
        pick = [rng.choice(doms) for _ in doms]
        v = leak([r for d in pick for r in by[d]])
        if not np.isnan(v):
            vals.append(v)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (np.nan, np.nan)


def main():
    files = sorted(glob.glob(os.path.join(ROOT, "reports", "e47", "*_e47_v2.json")))
    if not files:
        files = sorted(glob.glob(os.path.join(ROOT, "reports", "e47", "*_e47_s*.json")))
    models = {}
    for f in files:
        d = json.load(open(f))
        if not d.get("per_item"):
            print(f"skip {d['model']}: no per-item margins (re-run with the v2 script)")
            continue
        L = {int(k): v for k, v in d["layers"].items()}
        nL = max(L)
        best = max(L, key=lambda k: L[k]["recovered"])
        rows = [r for r in d["per_item"] if int(r["layer"]) == best]
        lo, hi = boot_ci(rows)
        models[d["model"]] = dict(
            n_layers=nL, peak_layer=best, peak=L[best]["recovered"],
            peak_ci=[lo, hi], peak_unnamed=L[best]["recovered_unnamed"],
            identity=L[best]["recovered_identity"], shuffled=L[best]["recovered_shuffled"],
            rel_depth=best / nL, depth_pct=round(100 * best / nL, 1),
            leak_u=d["leak_unlabelled"], leak_l=d["leak_labelled"],
            leak_unnamed=d.get("leak_unnamed"),
            peak_pct=round(100 * L[best]["recovered"], 1),
            identity_pct=round(100 * L[best]["recovered_identity"], 1),
            shuffled_pct=round(100 * L[best]["recovered_shuffled"], 1),
            unnamed_pct=round(100 * L[best]["recovered_unnamed"], 1))
    out = os.path.join(ROOT, "reports", "e47", "summary.json")
    json.dump(dict(models=models), open(out, "w"), indent=1)
    print(f"{'model':10s} {'peak':>7s} {'95% CI':>18s} {'layer':>6s} {'depth':>6s} "
          f"{'unnamed':>8s} {'identity':>9s} {'shuffled':>9s}")
    for m, r in sorted(models.items(), key=lambda kv: -kv[1]["peak"]):
        print(f"{m:10s} {r['peak_pct']:6.1f}% [{100*r['peak_ci'][0]:6.1f},{100*r['peak_ci'][1]:6.1f}] "
              f"{r['peak_layer']:6d} {r['depth_pct']:5.1f}% {r['unnamed_pct']:7.1f}% "
              f"{r['identity_pct']:8.1f}% {r['shuffled_pct']:8.1f}%")
    print("saved", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

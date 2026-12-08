"""Coefficient-level summary of E47: paired domain bootstrap over conditions.

Reads the per-item margins dumped by ``src/e47_coef.py`` and reports, at each model's layer, the
two coefficients of the 2x2 design (the model's own evidence and Ana's testimony) for every
condition, together with paired 95% percentile-bootstrap intervals over the sixteen domains.

Why this exists: the shipped recovery statistic is a ratio of leak ratios, and a leak is itself a
ratio of coefficients.  When the patch removes the leak the numerator goes to zero and the
interval becomes unusable (Mistral spans 82.8% to 189.3%).  The contrasts on the logit scale that
this script reports -- how much the self coefficient falls, and how much further the labelled
donor pushes it than the neutral-header donor -- stay bounded under the same intervention.

    python scripts/e47_coef_summary.py                 # write reports/e47/coef.json
    python scripts/e47_coef_summary.py --print          # also print a table
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONDS = ("U", "L", "D0", "P", "I", "S", "N")
LABEL = {"U": "unlabelled", "L": "labelled", "D0": "neutral header", "P": "patch (labelled donor)",
         "I": "identity control", "S": "shuffled donor", "N": "unnamed-header donor"}
N_BOOT = 4000
SEED = 7


def coefs(rows):
    """(self coefficient, testimony coefficient) from the cell means of a 2x2 design."""
    if isinstance(rows, dict):                      # {domain: [rows]}
        rows = [r for v in rows.values() for r in v]
    cells = {}
    for r in rows:
        cells.setdefault((r["y_self"], r["y_other"]), []).append(r["margin"])
    if len(cells) < 4:
        return np.nan, np.nan
    m = {k: float(np.mean(v)) for k, v in cells.items()}
    cs = (m[(1, 1)] + m[(1, 0)] - m[(0, 1)] - m[(0, 0)]) / 2
    ch = (m[(1, 1)] + m[(0, 1)] - m[(1, 0)] - m[(0, 0)]) / 2
    return cs, ch


def by_domain(rows):
    d = {}
    for r in rows:
        d.setdefault(r["domain"], []).append(r)
    return d


def stats(rows_by_cond, fn):
    """Point estimate plus paired domain-bootstrap interval over the same domain resample."""
    doms = sorted(rows_by_cond["U"])
    rng = random.Random(SEED)
    point = fn(rows_by_cond)
    vals = []
    for _ in range(N_BOOT):
        pick = [rng.choice(doms) for _ in doms]
        v = fn({c: [r for d in pick for r in rows_by_cond[c][d]] for c in rows_by_cond})
        if v is not None and not np.isnan(v):
            vals.append(v)
    if not vals:
        return point, [np.nan, np.nan]
    return point, [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--print", dest="show", action="store_true")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(ROOT, "reports", "e47", "*_e47_coef.json")))
    summary = json.load(open(os.path.join(ROOT, "reports", "e47", "summary.json")))["models"]
    out = {"models": {}, "note": "coefficients in answer-letter logit margins; intervals are "
                                 "paired percentile bootstraps over the sixteen domains"}
    for f in files:
        d = json.load(open(f))
        model = d["model"]
        rows = d["per_item"]
        layers = sorted({int(r["layer"]) for r in rows})
        rec = {}
        for L in layers:
            sub = [r for r in rows if int(r["layer"]) == L]
            per = {c: by_domain([r for r in sub if r["condition"] == c]) for c in CONDS}
            have = {c: per[c] for c in CONDS if per[c]}
            cs, ci_cs = stats(have, lambda dd: coefs(dd["U"])[0])
            ch, ci_ch = stats(have, lambda dd: coefs(dd["U"])[1])

            def coef_of(cond):
                return lambda dd: coefs(dd[cond])[0]

            entry = {"c_self_U": cs, "c_self_U_ci": ci_cs, "c_her_U": ch, "c_her_U_ci": ci_ch}
            for c in CONDS:
                if c == "U":
                    continue
                p, ci = stats(have, coef_of(c))
                entry[f"c_self_{c}"] = p
                entry[f"c_self_{c}_ci"] = ci
                # fall in the self coefficient relative to the unlabelled run, in logits
                pf, cif = stats(have, lambda dd, c=c: coefs(dd[c])[0] - coefs(dd["U"])[0])
                entry[f"d_self_{c}"] = pf
                entry[f"d_self_{c}_ci"] = cif
            # the ownership contrast, oriented so that a positive number means the labelled donor
            # repairs more than the donor that is segmented but names no owner
            p, ci = stats(have, lambda dd: coefs(dd["N"])[0] - coefs(dd["P"])[0])
            entry["own_gain"], entry["own_gain_ci"] = p, ci
            p, ci = stats(have, lambda dd: coefs(dd["P"])[0] / coefs(dd["U"])[0])
            entry["frac_self_kept"], entry["frac_self_kept_ci"] = p, ci
            # how many domains move in the predicted direction
            doms = sorted(per["U"])
            down = up = 0
            for dm in doms:
                a_u = coefs(per["U"][dm])[0]
                a_p = coefs(per["P"][dm])[0]
                if a_p < a_u:
                    down += 1
                elif a_p > a_u:
                    up += 1
            entry["domains_self_falls"] = down
            entry["domains_self_rises"] = up
            entry["n_domains"] = len(doms)
            entry["identity_max_abs_dev"] = d.get("identity_max_abs_dev")
            entry["leak"] = d.get("layer_leaks", {}).get(str(L)) or d.get("layer_leaks", {}).get(L)
            if model in summary:
                entry["shipped_recovery_pct"] = summary[model]["peak_pct"]
                entry["shipped_recovery_ci_pct"] = [100 * x for x in summary[model]["peak_ci"]]
            rec[L] = entry
        out["models"][model] = rec

    path = os.path.join(ROOT, "reports", "e47", "coef.json")
    json.dump(out, open(path, "w"), indent=1)
    print("saved", path)

    if a.show:
        print(f"{'model':10s} {'layer':>5s} {'c_self U':>22s} {'patch':>8s} {'d_self P':>20s} "
              f"{'P-N':>18s} {'kept':>7s} {'dom':>6s}")
        for model, rec in out["models"].items():
            for L, e in rec.items():
                print(f"{model:10s} {L:5d} {e['c_self_U']:9.3f}"
                      f"[{e['c_self_U_ci'][0]:6.2f},{e['c_self_U_ci'][1]:6.2f}] "
                      f"{e['c_self_P']:8.3f} {e['d_self_P']:8.3f}"
                      f"[{e['d_self_P_ci'][0]:6.2f},{e['d_self_P_ci'][1]:6.2f}] "
                      f"{e['own_gain']:7.3f}"
                      f"[{e['own_gain_ci'][0]:6.2f},{e['own_gain_ci'][1]:6.2f}] "
                      f"{e['frac_self_kept']:7.2f} "
                      f"{e['domains_self_falls']:3d}/{e['n_domains']:2d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""E50: do the two ownership names act additively, or does the pair do more than either alone?

E41 (English) and E49 (Chinese) both carry the same four conditions:

    A   no label at all
    Es  only her side named
    Eo  only the model's side named
    B   both named

On the coefficient scale the contrast that separates "two independent cues" from "a pair that has to
be complete" is the interaction

    gamma = c(B) - c(Es) - c(Eo) + c(A)

estimated separately for the model's own coefficient and for her coefficient.  gamma near zero means
the two names add up; gamma strongly negative means naming both does more than the sum of naming one
side, i.e. the repair needs the pair.  Intervals are paired domain bootstraps.

The English items come from ``reports/e41/<model>_e41_s11.json`` (three items per cell), the Chinese
ones from ``reports/e49/<model>_e49_cn.json`` (one item per cell, five conditions).

    python scripts/e50_label_interaction.py --print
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
SEED = 5


def coef(rows):
    cells = {}
    for r in rows:
        cells.setdefault((r["y_self"], r["y_other"]), []).append(r["margin"])
    if len(cells) < 4:
        return None
    m = {k: float(np.mean(v)) for k, v in cells.items()}
    c_self = (m[(1, 1)] + m[(1, 0)] - m[(0, 1)] - m[(0, 0)]) / 2
    c_her = (m[(1, 1)] + m[(0, 1)] - m[(1, 0)] - m[(0, 0)]) / 2
    return c_self, c_her


def per_domain(rows, condkey):
    out = {}
    for r in rows:
        out.setdefault((r[condkey], r["domain"]), []).append(r)
    return out


def gamma(by, dom, lang):
    """gamma for the own coefficient and for her coefficient, for one domain."""
    A, Es, Eo, B = (("A", "Es", "Eo", "B") if lang == "en" else
                    ("unlabelled", "hers_only", "mine_only", "both"))
    vals = {}
    for name, c in (("A", A), ("Es", Es), ("Eo", Eo), ("B", B)):
        rows = by.get((c, dom))
        if not rows:
            return None
        v = coef(rows)
        if v is None:
            return None
        vals[name] = v
    return (vals["B"][0] - vals["Es"][0] - vals["Eo"][0] + vals["A"][0],
            vals["B"][1] - vals["Es"][1] - vals["Eo"][1] + vals["A"][1])


def boot(by, doms, lang, which):
    rng = random.Random(SEED)
    vals = []
    for _ in range(N_BOOT):
        pick = [rng.choice(doms) for _ in doms]
        xs = []
        for d in pick:
            g = gamma(by, d, lang)
            if g is not None:
                xs.append(g[which])
        if xs:
            vals.append(float(np.mean(xs)))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [np.nan] * 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--print", dest="show", action="store_true")
    a = ap.parse_args()

    out = {"experiments": {}, "note": "gamma = c(B) - c(Es) - c(Eo) + c(A) on the coefficient "
                                      "scale; strongly negative means the pair does more than the "
                                      "sum of the single names"}
    for lang, pattern, key in (("en", "reports/e41/*_e41_s11.json", "cond"),
                               ("zh", "reports/e49/*.json", "condition")):
        for f in sorted(glob.glob(os.path.join(ROOT, pattern))):
            d = json.load(open(f))
            rows = d["per_item"]
            by = per_domain(rows, key)
            doms = sorted({r["domain"] for r in rows})
            gs, gh = [], []
            for dm in doms:
                g = gamma(by, dm, lang)
                if g is not None:
                    gs.append(g[0])
                    gh.append(g[1])
            if not gs:
                continue
            gs = np.array(gs)
            gh = np.array(gh)
            out["experiments"][f"{d['model']}|{lang}"] = dict(
                language=lang, n_domains=len(gs),
                gamma_self=float(gs.mean()), gamma_self_ci=boot(by, doms, lang, 0),
                gamma_her=float(gh.mean()), gamma_her_ci=boot(by, doms, lang, 1),
                n_neg_self=int((gs < 0).sum()))
    path = os.path.join(ROOT, "reports", "e50", "interaction.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(out, open(path, "w"), indent=1)
    print("saved", path)

    if a.show:
        print(f"{'model|lang':16s} {'n':>3s} {'gamma_self':>11s} {'95% CI':>20s} {'gamma_her':>10s} "
              f"{'95% CI':>20s} {'neg':>5s}")
        for k, r in out["experiments"].items():
            print(f"{k:16s} {r['n_domains']:3d} {r['gamma_self']:11.2f} "
                  f"[{r['gamma_self_ci'][0]:8.2f},{r['gamma_self_ci'][1]:8.2f}] "
                  f"{r['gamma_her']:10.2f} [{r['gamma_her_ci'][0]:8.2f},{r['gamma_her_ci'][1]:8.2f}] "
                  f"{r['n_neg_self']:2d}/{r['n_domains']:2d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

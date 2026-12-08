"""Final analysis: cluster bootstrap over domains, tables for the paper."""
from __future__ import annotations

import glob
import json
import os
import random

import numpy as np

MODELS = ["qwen3b", "qwen7b", "qwen14b", "qwen32b", "mistral7b"]


def effects(rec):
    """rec: list of dicts with y_self, y_other, other_m"""
    c = {}
    for sa in (0, 1):
        for oa in (0, 1):
            v = [r["other_m"] for r in rec if r["y_self"] == sa and r["y_other"] == oa]
            c[(sa, oa)] = float(np.mean(v)) if v else float("nan")
    comp = (c[(1, 1)] + c[(0, 1)] - c[(1, 0)] - c[(0, 0)]) / 2
    cont = (c[(1, 1)] + c[(1, 0)] - c[(0, 1)] - c[(0, 0)]) / 2
    return c, comp, cont


def accuracy(rec):
    ok = []
    for r in rec:
        correct_sign = 1 if r["y_other"] == 1 else -1
        ok.append(1 if np.sign(r["other_m"]) == correct_sign else 0)
    return float(np.mean(ok))


def boot(rec, n_boot=2000, seed=0):
    doms = sorted({r["domain"] for r in rec})
    by = {d: [r for r in rec if r["domain"] == d] for d in doms}
    rng = random.Random(seed)
    comps, conts, ratios, accs = [], [], [], []
    for _ in range(n_boot):
        pick = [by[rng.choice(doms)] for _ in doms]
        sample = [r for grp in pick for r in grp]
        _, comp, cont = effects(sample)
        comps.append(comp); conts.append(cont)
        ratios.append(cont / comp if abs(comp) > 1e-9 else np.nan)
        accs.append(accuracy(sample))
    q = lambda v: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)))
    return dict(comp_ci=q(comps), cont_ci=q(conts), ratio_ci=q(ratios), acc_ci=q(accs))


def main():
    out = {}
    for f in glob.glob("reports/e14/*_s5.json"):
        d = json.load(open(f))
        rec = d.get("per_item", [])
        if len(rec) < 100:
            continue
        c, comp, cont = effects(rec)
        b = boot(rec)
        out[d["model"]] = dict(n=len(rec), cells={f"{k[0]}{k[1]}": v for k, v in c.items()},
                               comp=comp, cont=cont, ratio=cont / comp, acc=accuracy(rec), boot=b)
    print(f"{'model':10s} {'n':>4s} {'comp':>7s} {'cont':>7s} {'ratio':>6s} {'acc':>6s}  CI(ratio)")
    for m in MODELS:
        if m not in out:
            continue
        r = out[m]
        print(f"{m:10s} {r['n']:4d} {r['comp']:7.2f} {r['cont']:7.2f} {r['ratio']:6.2f} {r['acc']:6.3f}  "
              f"[{r['boot']['ratio_ci'][0]:.2f}, {r['boot']['ratio_ci'][1]:.2f}]")
    os.makedirs("reports/analysis", exist_ok=True)
    json.dump(out, open("reports/analysis/contamination.json", "w"), indent=1)

    # prompt conditions
    print("\nprompt conditions (qwen7b):")
    for f in glob.glob("reports/e17/*.json"):
        d = json.load(open(f))
        for cond, v in d["rows"].items():
            print(f"  {cond:7s} comp={v['comp']:+6.2f} cont={v['cont']:+6.2f} ratio={v['ratio']:.2f} acc={v['acc']:.3f}")

    # false belief
    print("\nfalse-belief stories:")
    for f in sorted(glob.glob("reports/e1/*.json")):
        d = json.load(open(f))
        rows = [r for r in d["rows"] if r["d"] > 0]
        if not rows:
            continue
        acc = np.mean([r["other_correct"] for r in rows])
        lure = np.mean([r["lure"] for r in rows])
        print(f"  {d['model']:10s} n={len(rows):3d} other_acc={acc:.3f} lure={lure:.3f}")


if __name__ == "__main__":
    main()


def regression(rec):
    """margin = b0 + b_other*s_other + b_self*s_self ; cluster-robust SE by domain."""
    y = np.array([r["other_m"] for r in rec], float)
    so = np.array([1.0 if r["y_other"] == 1 else -1.0 for r in rec])
    ss = np.array([1.0 if r["y_self"] == 1 else -1.0 for r in rec])
    X = np.column_stack([np.ones_like(so), so, ss])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    doms = sorted({r["domain"] for r in rec})
    meat = np.zeros((3, 3))
    for d in doms:
        m = np.array([r["domain"] == d for r in rec])
        Xd, rd = X[m], resid[m]
        meat += Xd.T @ rd[:, None] @ rd[None, :] @ Xd
    bread = np.linalg.inv(X.T @ X)
    cov = bread @ meat @ bread
    se = np.sqrt(np.diag(cov))
    # first-order delta method for the ratio, including the covariance between the two coefficients:
    # dropping it changes the standard error of the ratio by up to 0.06 in this sample
    b_s, b_a = float(beta[2]), float(beta[1])
    v_s, v_a, c_sa = float(cov[2, 2]), float(cov[1, 1]), float(cov[1, 2])
    var_ratio = v_s / b_a ** 2 + b_s ** 2 * v_a / b_a ** 4 - 2 * b_s * c_sa / b_a ** 3
    return dict(b_other=b_a, b_self=b_s,
                se_other=float(se[1]), se_self=float(se[2]),
                ratio=b_s / b_a, ratio_se=float(np.sqrt(max(var_ratio, 0.0))),
                n_domains=len(doms))


def per_domain(rec):
    out = {}
    for d in sorted({r["domain"] for r in rec}):
        sub = [r for r in rec if r["domain"] == d]
        _, comp, cont = effects(sub)
        ok = accuracy(sub)
        out[d] = dict(comp=comp, cont=cont, ratio=cont / comp if abs(comp) > 1e-9 else None, acc=ok)
    return out

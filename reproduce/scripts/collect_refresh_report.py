"""Collect the before/after tables for the sports-domain refresh.

Reads the pre-refresh originals from ``relay/backup/`` and the refreshed files in ``reports/`` and
prints (and writes) the old -> new numbers for the three families, plus the alignment evidence
recorded by ``scripts/refresh_sports_domain.py`` in ``relay/refresh_sports/<model>.json``.

    python scripts/collect_refresh_report.py
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPORTS = "The football match"
MODELS = ["qwen3b", "qwen7b", "qwen14b", "qwen32b", "mistral7b", "phi35", "olmo7b"]


def load(path):
    p = os.path.join(ROOT, path)
    return json.load(open(p)) if os.path.exists(p) else None


def old_path(path):
    return os.path.join(ROOT, "relay", "backup", path)


# ------------------------------------------------------------------------------------------- e14
def e14_table(out):
    rows = {}
    for m in MODELS:
        for tag in ("cb", "let", "s5"):
            rel = f"reports/e14/{m}_{tag}.json"
            new, old = load(rel), (json.load(open(old_path(rel))) if os.path.exists(old_path(rel)) else None)
            if new is None or old is None:
                continue
            rows[f"{m}_{tag}"] = dict(
                old_ratio=old["contamination"] / old["competence"],
                new_ratio=new["contamination"] / new["competence"],
                old_competence=old["competence"], new_competence=new["competence"],
                old_contamination=old["contamination"], new_contamination=new["contamination"],
                n=len(new["per_item"]))
    out["e14"] = rows
    print("\nE14  naturalistic contamination ratio (contamination / competence), per readout")
    print(f"{'bank':16s} {'old comp':>9s} {'new comp':>9s} {'old cont':>9s} {'new cont':>9s} "
          f"{'old ratio':>9s} {'new ratio':>9s}  {'d':>7s}")
    for k, r in rows.items():
        print(f"{k:16s} {r['old_competence']:9.3f} {r['new_competence']:9.3f} "
              f"{r['old_contamination']:9.3f} {r['new_contamination']:9.3f} "
              f"{r['old_ratio']:9.3f} {r['new_ratio']:9.3f}  "
              f"{r['new_ratio'] - r['old_ratio']:+7.3f}")


# ------------------------------------------------------------------------------------------- e24
def e24_table(out):
    rows = {}
    for m in MODELS:
        rel = f"reports/e24/{m}.json"
        new, old = load(rel), (json.load(open(old_path(rel))) if os.path.exists(old_path(rel)) else None)
        if new is None or old is None:
            continue
        rec = {}
        for fmt in ("A", "E", "B", "F", "C", "D"):
            so, sn = old[fmt + "_stats"], new[fmt + "_stats"]
            rec[fmt] = dict(old_leak=so["k_self"] / so["k_ana"], new_leak=sn["k_self"] / sn["k_ana"],
                            old_acc=so["acc"], new_acc=sn["acc"],
                            old_k_self=so["k_self"], new_k_self=sn["k_self"],
                            old_k_ana=so["k_ana"], new_k_ana=sn["k_ana"])
        rows[m] = rec
    out["e24"] = rows
    print("\nE24  belief leak (k_self / k_Ana) per label format")
    print(f"{'model':10s}" + "".join(f"{f:>19s}" for f in ("A plain", "E neutral", "B named", "F swapped")))
    for m, r in rows.items():
        print(f"{m:10s}" + "".join(
            f"   {r[f]['old_leak']:+6.3f}->{r[f]['new_leak']:+6.3f}  " for f in ("A", "E", "B", "F")))
    print(f"{'model':10s}" + "".join(f"{f:>19s}" for f in ("A acc", "E acc", "B acc", "F acc")))
    for m, r in rows.items():
        print(f"{m:10s}" + "".join(
            f"   {r[f]['old_acc']:6.3f}->{r[f]['new_acc']:6.3f}  " for f in ("A", "E", "B", "F")))


# ------------------------------------------------------------------------------------------- e41
E41_SHOW = ("A", "B", "C", "D", "D0", "D2", "Es", "Eo", "F", "G", "G2")
PROBE = ("A", "B", "F")


def e41_table(out):
    rows = {}
    for m in MODELS:
        for tag in ("e41d", "e41"):
            rel = f"reports/e41/{m}_{tag}_s11.json"
            if not os.path.exists(old_path(rel)):
                continue
            new, old = load(rel), json.load(open(old_path(rel)))
            conds = {c: dict(old_leak=old["conds"][c]["leak"], new_leak=new["conds"][c]["leak"],
                             old_c_mine=old["conds"][c]["c_mine"], new_c_mine=new["conds"][c]["c_mine"],
                             old_c_hers=old["conds"][c]["c_hers"], new_c_hers=new["conds"][c]["c_hers"])
                     for c in E41_SHOW if c in old["conds"] and c in new["conds"]}
            probe = {c: dict(old=old.get("comprehension", {}).get(c),
                             new=new.get("comprehension", {}).get(c)) for c in PROBE}
            rows[f"{m}:{tag}"] = dict(conds=conds, base=dict(old=old["base_leak"], new=new["base_leak"]),
                                      probe=probe)
    out["e41"] = rows
    print("\nE41  belief leak by condition (e41d = the file the summary table is built from)")
    print(f"{'model:d':22s} {'base':>15s}" + "".join(f"{c:>15s}" for c in E41_SHOW))
    for k, r in rows.items():
        print(f"{k:22s} {r['base']['old']:+6.2f}->{r['base']['new']:+6.2f}" +
              "".join((f"  {r['conds'][c]['old_leak']:+5.2f}->{r['conds'][c]['new_leak']:+5.2f}"
                       if c in r["conds"] else f"{'—':>15s}") for c in E41_SHOW))
    print("\nE41  comprehension probe (whose evidence is the model's own span?)")
    for k, r in rows.items():
        print(f"  {k:22s}" + "  ".join(
            f"{c}: {r['probe'][c]['old']:.3f}->{r['probe'][c]['new']:.3f}"
            if r["probe"][c]["old"] is not None else f"{c}: —" for c in PROBE))


# ------------------------------------------------------------------------------ alignment evidence
def alignment(out):
    print("\nalignment evidence (recorded by scripts/refresh_sports_domain.py)")
    print(f"{'model':10s} {'family':14s} {'n unaffected':>12s} {'max|d|':>8s} {'exact':>7s}")
    rep = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "relay", "refresh_sports", "*.json"))):
        if f.endswith(".dry.json"):
            continue
        d = json.load(open(f))
        for k, v in d["families"].items():
            w = v.get("unaffected_max_abs_err")
            if isinstance(w, dict):
                w = max(w.values())
            rep[f"{d['model']}:{k}"] = dict(n=v.get("n_unaffected") or v.get("n_sports"),
                                           max_abs_err=w, exact=v.get("unaffected_exact_frac"))
            print(f"{d['model']:10s} {k:14s} {str(v.get('n_unaffected', '—')):>12s} {w:8.3f} "
                  f"{v.get('unaffected_exact_frac', float('nan')):7.3f}")
    out["alignment"] = rep


def main():
    out = {}
    e14_table(out)
    e24_table(out)
    e41_table(out)
    alignment(out)
    os.makedirs(os.path.join(ROOT, "relay", "refresh_sports"), exist_ok=True)
    p = os.path.join(ROOT, "relay", "refresh_sports", "summary.json")
    json.dump(out, open(p, "w"), indent=1)
    print(f"\nwrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

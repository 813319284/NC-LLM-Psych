"""Bootstrap confidence intervals for the ratios the manuscript reports as point estimates.

Two families of estimates, both resampling *items* (the unit at which the two evidence conditions are
paired):

  leak in the four label formats   leak = mean(d * y_self) / mean(d * y_Ana), where d is the per-item
                                   log-odds margin and y in {+1, -1} codes which value a reading
                                   supports.  The item order of reports/e24 is regenerated from the
                                   generator and checked against the stored coefficients before use.
  contamination ratio in sixteen   ratio = b_self / b_other of the item-level regression of the
  naturalistic domains             answer margin on the two signed readings, from the per-item records
                                   in reports/e14.

Writes reports/ci_summary.json.  Nothing here changes a point estimate; it only attaches an interval.
"""
from __future__ import annotations

import glob
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/src")
from e24_partition import items as e24_items

B = 10000
RNG = np.random.default_rng(0)
MODELS = ["qwen3b", "qwen7b", "qwen14b", "qwen32b", "mistral7b", "phi35"]


def pct(x):
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def boot_ratio(num, den, idx):
    return num[idx].mean() / den[idx].mean()


def e24_leaks():
    out = {}
    its = e24_items(random.Random(5), 6)
    ys = np.array([1.0 if it["self_v"] == it["vA"] else -1.0 for it in its])
    yo = np.array([1.0 if it["other_v"] == it["vA"] else -1.0 for it in its])
    n = len(its)
    idx_all = np.arange(n)
    for m in MODELS:
        p = f"reports/e24/{m}.json"
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        row = {}
        for fmt in ("A", "E", "B", "F", "D"):
            if fmt not in d:
                continue
            arr = np.array(d[fmt], float)
            ks, ka = (arr * ys).mean(), (arr * yo).mean()
            stored = d[f"{fmt}_stats"]
            sane = abs(ks - stored["k_self"]) < 1e-6 and abs(ka - stored["k_ana"]) < 1e-6
            if not sane:
                row[fmt] = dict(note="item alignment could not be verified; interval omitted")
                continue
            num, den = arr * ys, arr * yo
            boots = np.array([boot_ratio(num, den, RNG.integers(0, n, n)) for _ in range(B)])
            lo, hi = pct(boots)
            row[fmt] = dict(leak=round(float(ks / ka), 3), lo=round(lo, 3), hi=round(hi, 3),
                            verified=True)
        out[m] = row
    return out


def e14_ratios():
    out = {}
    for f in sorted(glob.glob("reports/e14/*_cb.json")):
        d = json.load(open(f))
        pi = d.get("per_item") or []
        if len(pi) < 20:
            continue
        ym = np.array([r["other_m"] for r in pi], float)
        ys = np.array([1.0 if r["y_self"] else -1.0 for r in pi])
        yo = np.array([1.0 if r["y_other"] else -1.0 for r in pi])
        n = len(ym)
        def fit(sel):
            X = np.stack([np.ones(len(sel)), yo[sel], ys[sel]], 1)
            b, *_ = np.linalg.lstsq(X, ym[sel], rcond=None)
            return b[2] / b[1]
        full = fit(np.arange(n))
        # sanity: the ratio must match the stored contamination/competence
        sane = abs(full - d["contamination"] / d["competence"]) < 0.02
        boots = np.array([fit(RNG.integers(0, n, n)) for _ in range(B)])
        lo, hi = pct(boots)
        out[d["model"]] = dict(ratio=round(float(d["contamination"] / d["competence"]), 3),
                               lo=round(lo, 3), hi=round(hi, 3), verified=bool(sane), n=n)
    return out


def _domains(its):
    """domain index per item: the sixteen naturalistic domains, in generator order."""
    names = sorted({it["ctx"] for it in its})
    return names, np.array([names.index(it["ctx"]) for it in its])


def domain_bootstrap():
    """The same two families, resampling whole domains instead of records.

    The item-level intervals treat the repetitions of one domain x cell as independent draws. They
    are not: in format B the prompt text is fully determined by the domain and the cell, and in format
    A it depends on the cell and the statement order, so the effective number of distinct prompts is
    far below the record count. Resampling the sixteen domains keeps every record of a domain together
    and is the conservative unit for a claim about the sixteen domains.
    """
    its = e24_items(random.Random(5), 6)
    names, dom = _domains(its)
    ys = np.array([1.0 if it["self_v"] == it["vA"] else -1.0 for it in its])
    yo = np.array([1.0 if it["other_v"] == it["vA"] else -1.0 for it in its])
    n_dom = len(names)
    buckets = [np.where(dom == k)[0] for k in range(n_dom)]
    out = {}
    for m in MODELS:
        p = f"reports/e24/{m}.json"
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        if "A" not in d or "B" not in d:
            continue
        a = np.array(d["A"], float)
        b = np.array(d["B"], float)
        row = dict(leak_plain=float((a * ys).mean() / (a * yo).mean()),
                   leak_labelled=float((b * ys).mean() / (b * yo).mean()))
        row["delta"] = row["leak_plain"] - row["leak_labelled"]
        boots, boots_a, boots_b = [], [], []
        for _ in range(2000):
            pick = RNG.integers(0, n_dom, n_dom)
            idx = np.concatenate([buckets[k] for k in pick])
            ra = (a[idx] * ys[idx]).mean() / (a[idx] * yo[idx]).mean()
            rb = (b[idx] * ys[idx]).mean() / (b[idx] * yo[idx]).mean()
            boots.append(ra - rb)
            boots_a.append(ra)
            boots_b.append(rb)
        row["delta_lo"], row["delta_hi"] = pct(np.array(boots))
        row["plain_lo"], row["plain_hi"] = pct(np.array(boots_a))
        row["labelled_lo"], row["labelled_hi"] = pct(np.array(boots_b))
        row["n_distinct"] = dict(
            plain=len({" ".join(sorted([it["mine"], it["hers"]])) + str(it["order"]) for it in its}),
            labelled=len({(it["ctx"], it["self_v"], it["other_v"]) for it in its}))
        row["n_domains"] = n_dom
        out[m] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}
    return out


def main():
    res = {"e24_leak": e24_leaks(), "e14_ratio": e14_ratios(),
           "e24_domain": domain_bootstrap(), "B": B,
           "method": "percentile bootstrap; item-level for the ratio intervals, domain-level "
                     "(sixteen domains resampled as blocks) for the labelling reduction"}
    json.dump(res, open("reports/ci_summary.json", "w"), indent=1)
    print("domain-level labelling reduction [95% CI over sixteen domains]")
    for m, v in res["e24_domain"].items():
        print(f"  {m:<10} plain={v['leak_plain']:+.3f} labelled={v['leak_labelled']:+.3f} "
              f"delta={v['delta']:+.3f} [{v['delta_lo']:+.3f}, {v['delta_hi']:+.3f}]")
    print("e24 leak [95% CI]")
    for m, row in res["e24_leak"].items():
        s = " ".join(f"{f}={v.get('leak')}[{v.get('lo')},{v.get('hi')}]" if v.get("verified")
                     else f"{f}=n/a" for f, v in row.items() if f in ("A", "E", "B", "F"))
        print(f"  {m:<10} {s}")
    print("naturalistic contamination ratio [95% CI]")
    for m, v in res["e14_ratio"].items():
        print(f"  {m:<10} {v['ratio']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]  verified={v['verified']}")


if __name__ == "__main__":
    main()

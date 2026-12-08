"""Summarise the E33 format-transfer runs into reports/<dir>/summary.json.

One arm per (model, set of training phrasings, seed).  The summary reports, per arm and per test
phrasing, the mean leak, the two coefficients and the accuracy, plus the derived quantities the
manuscript quotes (largest absolute leak over the phrasings that do not carry an exchanged label).
"""
import argparse
import glob
import json
import os
import re
import statistics as st

FORMATS = ["A", "Afwd", "Arev", "E", "B", "G", "H", "K", "J", "F", "Brev", "Grev"]
# phrasings in which the two labels are exchanged: the model is asked to believe a lie, so the leak
# is expected to be positive there in every arm and is reported separately
EXCHANGED = ["F"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='e33', help='reports/<dir> holding the arm files')
    ap.add_argument('--match', default='', help='substring an arm file name must contain')
    a = ap.parse_args()
    groups = {}
    base = {}
    for p in sorted(glob.glob(f"reports/{a.dir}/*.json")):
        name = os.path.basename(p)
        if name == "summary.json":
            continue
        d = json.load(open(p))
        if not all(f in d.get("after", {}) for f in FORMATS):
            continue
        stem = name.replace(".json", "")
        if a.match and a.match not in stem:
            continue
        tag = "_".join(stem.split("_")[1:])
        m = re.match(r"(.+?)_s(\d+)(_rand)?$", tag)
        if not m:
            continue
        arm = m.group(1) + ("_rand" if m.group(3) else "")
        groups.setdefault((d["model"], arm), []).append((tag, d))
        base.setdefault(d["model"], {f: d["base"][f] for f in FORMATS})

    out = {"formats": FORMATS, "exchanged": EXCHANGED, "base": base, "arms": {}}
    for (model, arm), items in sorted(groups.items()):
        rows = {f: [it[1]["after"][f]["leak"] for it in items] for f in FORMATS}
        keep = [f for f in FORMATS if f not in EXCHANGED]
        out["arms"][f"{model}|{arm}"] = {
            "model": model,
            "arm": arm,
            "tags": [it[0] for it in items],
            "n_seeds": len(items),
            "leak_mean": {f: round(st.mean(rows[f]), 3) for f in FORMATS},
            "leak_all": {f: [round(x, 3) for x in rows[f]] for f in FORMATS},
            "k_self_mean": {f: round(st.mean([it[1]["after"][f]["k_self"] for it in items]), 2)
                            for f in FORMATS},
            "k_ana_mean": {f: round(st.mean([it[1]["after"][f]["k_ana"] for it in items]), 2)
                           for f in FORMATS},
            "acc_mean": {f: round(st.mean([it[1]["after"][f]["acc"] for it in items]), 3)
                         for f in FORMATS},
            "max_abs_leak_no_exchange": round(max(abs(st.mean(rows[f])) for f in keep), 3),
        }
    os.makedirs(f"reports/{a.dir}", exist_ok=True)
    json.dump(out, open(f"reports/{a.dir}/summary.json", "w"), indent=1)
    for k, v in out["arms"].items():
        print(f"{k:<22} n={v['n_seeds']} max|leak|(excl F)={v['max_abs_leak_no_exchange']:.3f} "
              f"A={v['leak_mean']['A']:+.2f} B={v['leak_mean']['B']:+.2f} "
              f"F={v['leak_mean']['F']:+.2f} accA={v['acc_mean']['A']:.2f} "
              f"k_anaA={v['k_ana_mean']['A']:.2f}")
    for mdl, b_ in base.items():
        print(f"base[{mdl}] A={b_['A']['leak']:+.3f} F={b_['F']['leak']:+.3f} "
              f"k_selfA={b_['A']['k_self']:+.2f} k_anaA={b_['A']['k_ana']:+.2f} "
              f"accA={b_['A']['acc']:.3f}")


if __name__ == "__main__":
    main()

"""Mechanism summary: the numbers the manuscript quotes about what the repair is *not*.

Everything here is recomputed from reports/e31, e31b, e32, e35 and e36 so that every quoted value
has a rerun command (red line 2).  Written to reports/mech_summary.json.
"""
import glob
import json
import os
import statistics as st

import numpy as np


def load(p):
    return json.load(open(p))


def main():
    out = {}

    # ---- E31: exhaustive head sweep, Qwen2.5-7B (784 heads, ablation at the answer position)
    if os.path.exists("reports/e31/qwen7b.json"):
        d = load("reports/e31/qwen7b.json")
        sw = d["sweep"]
        dleak = [r["d_leak"] for r in sw]
        rep = d["replication"]
        top = [r["d_leak"] for r in rep if r["arm"] == "top"]
        neg = [r["d_leak"] for r in rep if r["arm"] == "neg"]
        base_A = d["base"]["test_A"]["leak"]
        base_B = d["base"]["test_B"]["leak"]
        gap = base_A - base_B
        joint = d["joint"]
        out["e31_qwen7b"] = dict(
            n_heads=len(sw),
            max_single_head_dleak=round(max(dleak), 3),
            median_single_head_dleak=round(float(np.median(dleak)), 4),
            heldout_top_mean=round(st.mean(top), 3),
            heldout_control_mean=round(st.mean(neg), 3),
            top12_joint_leak=round(joint["all_top_1.0"]["leak"], 3),
            top12_fraction_recovered=round(
                (base_A - joint["all_top_1.0"]["leak"]) / gap, 3),
            base_A=round(base_A, 3), base_B=round(base_B, 3),
        )

    # ---- E31b: gradient screen + verified ablations, Phi-3.5-mini (1024 heads)
    if os.path.exists("reports/e31b/phi35.json"):
        d = load("reports/e31b/phi35.json")
        ver = d["verify"]["all"]
        ctrl = [ver[f"{L}.{h}"]["d_leak"] for L, h in d["ctrl_heads"]]
        out["e31b_phi35"] = dict(
            max_verified_dleak=round(max(v["d_leak"] for v in ver.values()), 3),
            control_mean=round(st.mean(ctrl), 4),
            screen_rank_agrees=bool(max(ver.items(), key=lambda kv: kv[1]["d_leak"])[0]
                                    == f"{d['cand'][0][0]}.{d['cand'][0][1]}"),
            base_A=round(d["base"]["test_A"]["leak"], 3),
            base_B=round(d["base"]["test_B"]["leak"], 3),
        )

    # ---- E32: are the phrasings' state changes one direction?
    for m in ("qwen7b", "phi35", "qwen14b"):
        p = f"reports/e32/{m}.json"
        if not os.path.exists(p):
            continue
        d = load(p)
        F = d["formats"]
        Lb = str(d["best_layer"])
        off = []
        rnd = []
        for src, row in d["transfer"].items():
            for tgt in F:
                if tgt == src:
                    continue
                off.append(abs(row[tgt]["d_leak"]))
                if f"{tgt}_random" in row:
                    rnd.append(abs(row[f"{tgt}_random"]["d_leak"]))
        out[f"e32_{m}"] = dict(
            cos_mean_at_best=round(d["cos_mean_at_best"], 3),
            best_layer=d["best_layer"],
            max_offdiag_transfer=round(max(off), 3) if off else None,
            median_offdiag_transfer=round(float(np.median(off)), 3) if off else None,
            max_random_control=round(max(rnd), 3) if rnd else None,
        )

    # ---- E35 / E36: depth at which the answer state commits
    for m in ("qwen7b", "phi35", "qwen14b"):
        p = f"reports/e35/{m}.json"
        if not os.path.exists(p):
            continue
        d = load(p)
        L = max(r["layer"] for r in d["forward"]) + 1
        onset = next((r["layer"] for r in d["forward"] if r["rho"] >= 0.5), None)
        out[f"e35_{m}"] = dict(
            n_layers=L, onset50=onset,
            onset50_fraction=round(onset / L, 2) if onset is not None else None,
            lambda_A=round(d["lambda_"]["A"], 3),
            lambda_B=round(d["lambda_"]["B"], 3),
            lambda_spliced=round(d["lambda_"]["spliced"], 3),
            base_A=round(d["baseA"]["leak"], 3), base_B=round(d["baseB"]["leak"], 3),
        )
    for m in ("qwen7b", "phi35"):
        p = f"reports/e36/{m}.json"
        if not os.path.exists(p):
            continue
        d = load(p)
        out[f"e36_{m}"] = {k: v["onset50"] for k, v in d["summary"].items()}

    os.makedirs("reports", exist_ok=True)
    json.dump(out, open("reports/mech_summary.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

"""Figure: what the ownership tag binds to (E41/E42). Real data only, from reports/.

(a) leak by condition, six models, one dot per model per condition; the unlabelled baseline is
    marked as a band so that every condition is read as a repair (below) or an inflation (above).
(b) the ownership probe: does the text say whose evidence is whose?  Unlabelled stories vs
    attached labels vs labels that contradict the testimony wording.
(c) the dissociation in the detached-assignment design: the model reads the assignment almost
    perfectly, yet swapping it moves the attribution by a small fraction of what the evidence
    content moves.

    python src/fig_tag.py
"""
from __future__ import annotations

import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "paper/figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 6.2, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 160, "savefig.dpi": 330,
    "savefig.bbox": "tight", "legend.frameon": False, "pdf.fonttype": 42,
})

MODELS = ["qwen3b", "qwen7b", "qwen14b", "qwen32b", "mistral7b", "phi35", "olmo7b"]
LABEL = {"qwen3b": "Qwen2.5-3B", "qwen7b": "Qwen2.5-7B", "qwen14b": "Qwen2.5-14B",
         "qwen32b": "Qwen2.5-32B", "mistral7b": "Mistral-7B", "phi35": "Phi-3.5-mini",
         "olmo7b": "OLMo-2-7B"}
COL = {"qwen3b": "#c6dbef", "qwen7b": "#6baed6", "qwen14b": "#2171b5",
       "qwen32b": "#08306b", "mistral7b": "#e6550d", "phi35": "#31a354", "olmo7b": "#6a3d9a"}
MARK = {"qwen3b": "o", "qwen7b": "o", "qwen14b": "o", "qwen32b": "o",
        "mistral7b": "s", "phi35": "^", "olmo7b": "D"}

CONDS = [("A", "none"), ("D0", "header"), ("D", "header\n+names"),
         ("Es", "own side\nonly"), ("Eo", "her side\nonly"),
         ("G", "instruction"), ("B", "prefix"), ("C", "suffix"),
         ("F", "labels vs\nwording")]


def load_e41():
    s = json.load(open("reports/e41/summary.json"))
    return {m: v for m, v in s.items() if v.get("conds")}


def load_align():
    """aligned assignment-exchange deltas, written by scripts/e42_align.py"""
    p = "reports/e42/align_summary.json"
    return json.load(open(p)) if os.path.exists(p) else {}


def load_e42():
    out = {}
    for f in glob.glob("reports/e42/*_e42_s11.json"):
        d = json.load(open(f))
        if not d.get("per_item"):
            continue
        out[d["model"]] = d
    return out


def fig():
    e41 = load_e41()
    e42 = load_e42()
    global AL
    AL = load_align()
    ms = [m for m in MODELS if m in e41]
    fig = plt.figure(figsize=(6.5, 2.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 0.95, 0.95], wspace=0.62)

    # ---------------- (a) leak by condition, relative to the unlabelled story ----------------
    ax = fig.add_subplot(gs[0, 0])
    ys = np.arange(len(CONDS))[::-1]
    for j, m in enumerate(ms):
        base = e41[m]["conds"]["A"]["leak"]
        for i, (c, _) in enumerate(CONDS):
            r = e41[m]["conds"].get(c)
            if not r or base <= 0:
                continue
            ax.plot(r["leak"] / base, ys[i], ls="none", marker=MARK[m], ms=3.0,
                    mfc=COL[m], mec="k", mew=0.25, alpha=0.95,
                    label=LABEL[m] if i == 0 else None)
    ax.axvline(1.0, color="k", lw=0.6, ls="--")
    ax.set_xscale("symlog", linthresh=0.1, linscale=0.6)
    ax.set_xlim(-0.85, 22)
    ax.set_xticks([-0.5, 0, 0.1, 1, 10])
    ax.set_xticklabels(["-0.5", "0", "0.1", "1", "10"], fontsize=5.0)
    ax.set_yticks(ys)
    ax.set_yticklabels([lab.replace("\n", " ") for _, lab in CONDS], fontsize=5.0)
    ax.set_ylim(-0.7, len(CONDS) - 0.3)
    ax.set_xlabel("leak / leak in the unlabelled story", fontsize=5.4)
    ax.set_title("a  one tag is not a repair", loc="left", fontsize=6.2)
    ax.text(0.98, 0.46, "dashed:\nno change", transform=ax.transAxes, fontsize=4.4,
            color="#333333", ha="right")
    ax.legend(fontsize=4.2, loc="lower right", ncol=1, handlelength=0.8,
              labelspacing=0.25, borderaxespad=0.1)

    # ---------------- (b) probe ----------------
    ax = fig.add_subplot(gs[0, 1])
    w = 0.26
    keys = [("A", "no label"), ("B", "both sources\nlabelled")]
    for j, (k, lab) in enumerate(keys):
        vals = [100 * (e41[m].get("comprehension") or {}).get(k, np.nan) for m in ms]
        ax.bar(np.arange(len(ms)) + (j - 0.5) * w, vals, width=w,
               color=["#bdbdbd", "#2171b5", "#cb181d"][j], label=lab, edgecolor="none")
    ax.axhline(50, color="k", lw=0.5, ls=":")
    ax.set_xticks(np.arange(len(ms)))
    ax.set_xticklabels(["3B", "7B", "14B", "32B", "Mis", "Phi", "OLMo"][:len(ms)],
                       rotation=0, fontsize=5.2)
    ax.set_ylabel("provenance probe, % correct", fontsize=5.4)
    ax.set_ylim(0, 105)
    ax.legend(fontsize=5.0, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=2,
              handlelength=0.9, columnspacing=0.7, handletextpad=0.4)
    ax.set_title("b  the text does not say it,\nthe label does", loc="left", fontsize=6.2)

    # ---------------- (c) read out and used ----------------
    ax = fig.add_subplot(gs[0, 2])
    for m in ms:
        d = e42.get(m)
        if not d:
            continue
        cell = d["cells"].get("named|all")
        # the aligned displacement (direction of the correct answer fixed before averaging); the raw
        # `rebind[*]["delta"]` cancels between mirrored pairs and is not plotted
        al = AL.get(m, {}).get("named") if AL else None
        rb = [al["delta"]] if al and al.get("delta") is not None else \
             [v["delta"] for k, v in d["rebind"].items() if k.startswith("named")]
        acc = d["acc_style"].get("named")
        if not cell or not rb or acc is None:
            continue
        delta = float(np.mean(rb))
        ratio = delta / cell["c_ana"] if cell["c_ana"] else np.nan
        ax.plot(100 * acc, 100 * ratio, marker=MARK[m], ms=4.0, mfc=COL[m], mec="k", mew=0.3)
    ax.axhline(100, color="#cb181d", lw=0.6, ls="--")
    ax.text(52, 103, "assignment used as much as content", fontsize=5.0, color="#cb181d")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlim(70, 102)
    ax.set_ylim(-15, 125)
    ax.set_xlabel("assignment read out, % correct", fontsize=5.4)
    ax.set_ylabel("ownership swap,\n% of content effect", fontsize=5.0)
    ax.set_title("c  read out and used", loc="left", fontsize=6.2)

    path = os.path.join(OUT, "fig9_tag.pdf")
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"))
    print("saved", path)
    for m in ms:
        c = e41[m]["conds"]
        print(f"  {m:10s} A={c['A']['leak']:+.2f}  B={c['B']['leak']:+.2f}  C={c['C']['leak']:+.2f}  "
              f"D={c['D']['leak']:+.2f} D0={c['D0']['leak']:+.2f}  F={c['F']['leak']:+.2f}  "
              f"probe A/B/F={[(e41[m].get('comprehension') or {}).get(k) for k in 'ABF']}")


if __name__ == "__main__":
    fig()

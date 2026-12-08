"""Main figure: self-weight bias in the normative task and in naturalistic domains."""
import glob, json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import analyze_final as A

OUT = "paper/figures"
MODELS = ["qwen3b", "qwen7b", "qwen14b", "qwen32b", "mistral7b", "phi35"]
LABEL = {"qwen3b": "Qwen2.5-3B", "qwen7b": "Qwen2.5-7B", "qwen14b": "Qwen2.5-14B",
         "qwen32b": "Qwen2.5-32B", "mistral7b": "Mistral-7B", "phi35": "Phi-3.5-mini"}
SHORT = {"qwen3b": "3B", "qwen7b": "7B", "qwen14b": "14B", "qwen32b": "32B", "mistral7b": "M", "phi35": "Phi"}
COL = {"qwen3b": "#9ecae1", "qwen7b": "#4292c6", "qwen14b": "#2171b5",
       "qwen32b": "#08306b", "mistral7b": "#e6550d", "phi35": "#31a354"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 330, "savefig.bbox": "tight", "pdf.fonttype": 42})

sen = {}
# read the canonical artefact per model explicitly: the directory also holds derived files
# (*_part, *_s17, *_s29), and a glob would let a derived file overwrite the main one
for _m in MODELS:
    _f = f"reports/e18b/{_m}.json"
    if not os.path.exists(_f):
        continue
    j = json.load(open(_f))
    o = j["out"]
    sen[j["model"]] = [dict(r=0.8, q="ana", cells=o["ana"]["cells"],
                            k_self=o["ana"]["k_self"], k_ana=o["ana"]["k_ana"], acc=o["ana"]["acc"]),
                       dict(r=0.8, q="world", cells=o["world"]["cells"],
                            k_self=o["world"]["k_self"], k_ana=o["world"]["k_ana"], acc=None)]
nat = {}
for f in glob.glob("reports/e14/*_cb.json"):
    d = json.load(open(f))
    if len(d.get("per_item", [])) >= 100:
        nat[d["model"]] = d
order_models = [m for m in MODELS if m in nat] + [m for m in MODELS if m in sen and m not in nat]
ms = [m for m in MODELS if (m in sen or m in nat)]

fig = plt.figure(figsize=(7.2, 4.6))
gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.0, 1.0], height_ratios=[0.78, 1.0],
                      wspace=0.36, hspace=0.30)

# (a) teaser: one item, four ways of writing it, and what the model does with it
import json as _json
_sum = _json.load(open("reports/e41/summary.json"))
_c = _sum["qwen7b"]["conds"]
CARDS = [("no label", "", "", _c["A"]["leak"], "#bdbdbd"),
         ("both sources named", "What you know:", "What Ana knows:", _c["B"]["leak"], "#2171b5"),
         ("one source named", "What you know:", "", _c["Es"]["leak"], "#9ecae1"),
         ("labels against wording", "What Ana knows:", "What you know:", _c["F"]["leak"], "#cb181d")]
_mine = "The tracking page confirms Monday."
_hers = "Ana's neighbour told her Tuesday."
ax = fig.add_subplot(gs[0, :])
ax.set_xlim(0, 4); ax.set_ylim(0, 1.06); ax.axis("off")
for i, (name, lab_own, lab_ana, leak, col) in enumerate(CARDS):
    x = i + 0.06
    ax.add_patch(plt.Rectangle((x, 0.06), 0.88, 0.86, transform=ax.transData, fill=False,
                               lw=0.7, ec="#cccccc"))
    ax.text(x + 0.44, 0.90, name, ha="center", va="top", fontsize=5.8, weight="bold")
    y = 0.74
    own_line = (lab_own + "\n" if lab_own else "") + "The tracking page\nconfirms Monday."
    ana_line = (lab_ana + "\n" if lab_ana else "") + "Ana's neighbour\ntold her Tuesday."
    ax.text(x + 0.05, y, own_line, fontsize=5.0, va="top", color="#2171b5", linespacing=1.15)
    ax.text(x + 0.05, y - 0.34, ana_line, fontsize=5.0, va="top", color="#e6550d", linespacing=1.15)
    h = min(0.22, 0.055 * abs(leak))
    ax.add_patch(plt.Rectangle((x + 0.05, 0.03), max(h, 0.004), 0.045, color=col, lw=0))
    ax.text(x + 0.05, 0.10, f"leak {leak:+.2f}", fontsize=5.2)
ax.set_title("a   One item, four ways of writing it, and what the model does with it", fontsize=8.0, loc="left")
handles, labels = [], []

# (b) belief leak
ax = fig.add_subplot(gs[1, 0])
vals = []
for m in ms:
    if m in sen:
        row = [r for r in sen[m] if abs(r["r"] - 0.8) < 1e-6 and r["q"] == "ana"][0]
        # the ratio needs a competence coefficient that is actually estimated; with
        # k_Ana near 1 (Mistral) it would be a ratio of two noise terms, so it is left as a gap
        vals.append(row["k_self"] / row["k_ana"] if row["k_ana"] > 2.0 else np.nan)
    else:
        vals.append(np.nan)
ax.bar(range(len(ms)), [0 if np.isnan(v) else v for v in vals], 0.62,
       color=[COL[m] for m in ms], edgecolor="white", linewidth=0.3)
# range over the two independent item samples (seed 17 and seed 29), where both exist
import os, json as _json
for i, m in enumerate(ms):
    p2 = f"reports/e18b/{m}_s29.json"
    if not os.path.exists(p2) or np.isnan(vals[i]):
        continue
    o2 = _json.load(open(p2))["out"]["ana"]
    v2 = o2["k_self"] / o2["k_ana"] if o2["k_ana"] > 2.0 else np.nan
    if np.isnan(v2):
        continue
    lo, hi = min(vals[i], v2), max(vals[i], v2)
    ax.plot([i, i], [lo, hi], color="k", lw=0.9, solid_capstyle="butt", zorder=3)
    ax.plot([i - 0.09, i + 0.09], [lo, lo], color="k", lw=0.9, zorder=3)
    ax.plot([i - 0.09, i + 0.09], [hi, hi], color="k", lw=0.9, zorder=3)
for i, v in enumerate(vals):
    if np.isnan(v):
        ax.text(i, 0.04, "n/a", ha="center", fontsize=5.0)
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(range(len(ms)))
ax.set_xticklabels([SHORT[m] for m in ms], fontsize=6.8)
ax.set_ylabel(r"$k_\mathrm{self}/k_\mathrm{Ana}$", fontsize=7.2)
ax.set_title("b   Leak into a mind", fontsize=7.6, loc="left")
ax.text(0.02, 0.92, "normative = 0", transform=ax.transAxes, fontsize=6.0, color="grey")

# (c) world weight
ax = fig.add_subplot(gs[1, 1])
vals = []
for m in ms:
    if m in sen:
        row = [r for r in sen[m] if abs(r["r"] - 0.8) < 1e-6 and r["q"] == "world"][0]
        tot = abs(row["k_self"]) + abs(row["k_ana"])
        vals.append(abs(row["k_self"]) / tot if tot > 1e-6 else np.nan)
    else:
        vals.append(np.nan)
ax.bar(range(len(ms)), [0 if np.isnan(v) else v for v in vals], 0.62,
       color=[COL[m] for m in ms], edgecolor="white", linewidth=0.3)
ax.axhline(0.5, color="k", ls="--", lw=0.8)
ax.set_ylim(0, 1.0)
ax.set_xticks(range(len(ms)))
ax.set_xticklabels([SHORT[m] for m in ms], fontsize=6.8)
ax.set_ylabel("weight on own evidence", fontsize=7.2)
ax.set_title("c   ...and into the world", fontsize=7.6, loc="left")
ax.text(0.02, 0.56, "normative = 0.5", transform=ax.transAxes, fontsize=6.0, color="grey")

# (d) naturalistic ratio
ax = fig.add_subplot(gs[1, 2])
vals = []
for m in ms:
    if m in nat:
        rec = nat[m]["per_item"]
        _, comp, cont = A.effects(rec)
        vals.append(cont / comp)
    else:
        vals.append(np.nan)
ax.bar(range(len(ms)), [0 if np.isnan(v) else v for v in vals], 0.62,
       color=[COL[m] for m in ms], edgecolor="white", linewidth=0.3)
ax.axhline(0, color="k", lw=0.8)
ax.axhline(1.0, color="grey", ls=":", lw=0.8)
ax.set_ylim(0, 1.50)
ax.set_xticks(range(len(ms)))
ax.set_xticklabels([SHORT[m] for m in ms], fontsize=6.8)
ax.set_ylabel("contamination ratio", fontsize=7.2)
ax.set_title("d   Naturalistic domains", fontsize=7.6, loc="left")
ax.text(0.02, 0.90, "own > other", transform=ax.transAxes, fontsize=6.0, color="grey")
if handles:
    fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=7.0, frameon=False,
               bbox_to_anchor=(0.5, 1.02))
fig.savefig(f"{OUT}/fig1_main.pdf"); fig.savefig(f"{OUT}/fig1_main.png")
print("main fig ok")

"""Figure: the labels are a boundary the model reads, and in training a substitute for inferring it.

(a) Leak in ten phrasings of the held-out items, for the untrained model and for four training arms.
(b) The one phrasing that separates the arms: the plain juxtaposition, where ownership has to be
    inferred from the text, with the individual seeds.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 330, "savefig.bbox": "tight", "pdf.fonttype": 42})

D = json.load(open("reports/e33c/summary.json"))  # corrected supervision labels, see DECISIONS 2026-12-08
F = D["formats"]
ARMS = [("qwen7b|A", "trained without labels", "#2171b5"),
        ("qwen7b|B", "trained with labels", "#e6550d"),
        ("qwen7b|B+G+K+H", "trained with four labelled phrasings", "#fdae6b")]
NAMES = {"A": "plain", "E": "neutral\nheaders", "B": "labels", "G": "speaker\ntags",
         "H": "report\nlabels", "K": "source\nlabels", "J": "bullet\nlist", "F": "labels\nswapped",
         "Brev": "labels\nAna 1st", "Grev": "tags\nAna 1st"}
SHOW = ["A", "E", "B", "K", "Brev", "Grev", "F"]

fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1.45, 1]})

ax = axes[0]
base = [D["base"]["qwen7b"][f]["leak"] for f in SHOW]
x = np.arange(len(SHOW))
w = 0.20
ax.bar(x - 1.5 * w, base, w, color="#d9d9d9", edgecolor="white", linewidth=0.3,
       label="before training")
for k, (key, lab, col) in enumerate(ARMS):
    if key not in D["arms"]:
        continue
    vals = [D["arms"][key]["leak_mean"][f] for f in SHOW]
    ax.bar(x + (k - 1.5) * w, vals, w, color=col, edgecolor="white", linewidth=0.3, label=lab)
    # seed replicates as dots: the bars are means over three (or two) seeds, and the spread is part
    # of what the figure is claiming, so it is drawn rather than left to the table
    for i, f in enumerate(SHOW):
        seeds = D["arms"][key].get("leak_all", {}).get(f) or []
        if len(seeds) > 1:
            xs = np.full(len(seeds), x[i] + (k - 1.5) * w, dtype=float)
            xs += np.linspace(-w * 0.22, w * 0.22, len(seeds))
            ax.scatter(xs, seeds, s=3.2, color="#3a3a3a", linewidths=0, zorder=5)
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(x)
ax.set_xticklabels([NAMES[f] for f in SHOW], fontsize=7.0)
ax.set_ylabel(r"leak $k_\mathrm{self}/k_\mathrm{Ana}$")
ax.set_title("a   Seven phrasings of the held-out items", fontsize=8.6, loc="left")
ax.legend(fontsize=6.6, frameon=False, ncol=1, loc="upper left", handlelength=1.0)
ax.set_ylim(min(min(base), -0.4) - 0.15, max(base) + 0.35)

ax = axes[1]
keys = [("base", "before", "#d9d9d9"), ("qwen7b|A", "no labels\nboth", "#2171b5"),
        ("qwen7b|Afixed", "no labels\none", "#6baed6"),
        ("qwen7b|Bmix", "labels\nboth", "#fd8d3c"),
        ("qwen7b|B", "labels\none", "#e6550d")]
w = 0.36
for k, (key, lab, col) in enumerate(keys):
    if key == "base":
        fwd, rev = D["base"]["qwen7b"]["Afwd"]["leak"], D["base"]["qwen7b"]["Arev"]["leak"]
    elif key in D["arms"]:
        fwd, rev = D["arms"][key]["leak_mean"]["Afwd"], D["arms"][key]["leak_mean"]["Arev"]
    else:
        continue
    ax.bar([k - w / 2], [fwd], w, color=col, edgecolor="white", linewidth=0.3,
           label="your evidence first" if k == 0 else None)
    ax.bar([k + w / 2], [rev], w, color=col, edgecolor="white", linewidth=0.3, alpha=0.5,
           hatch="///", label="Ana's evidence first" if k == 0 else None)
    # individual seeds, so the split between the arms is visible rather than averaged away
    if key in D["arms"]:
        for fmt, off in (("Afwd", -w / 2), ("Arev", w / 2)):
            pts = D["arms"][key]["leak_all"][fmt]
            ax.scatter([k + off] * len(pts), pts, s=6, color="k", alpha=0.55, linewidths=0, zorder=4)
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(range(len(keys)))
ax.set_xticklabels([lab for _, lab, _ in keys], fontsize=7.0)
ax.set_ylabel(r"leak in the plain phrasing")
ax.set_xlabel("both / one: evidence orders present in training", fontsize=6.6)
ax.set_title("b   Order counterfactual, no labels", fontsize=8.6, loc="left")
ax.legend(fontsize=6.2, frameon=False, loc="upper right", handlelength=1.0)

fig.tight_layout()
fig.savefig("paper/figures/fig8_transfer.pdf")
fig.savefig("paper/figures/fig8_transfer.png")
print("wrote paper/figures/fig8_transfer.pdf")
for key, lab, _ in ARMS:
    if key in D["arms"]:
        v = D["arms"][key]
        print(f"  {lab:<36} plain {v['leak_mean']['A']:+.2f}  max|leak| no-exchange "
              f"{v['max_abs_leak_no_exchange']:.2f}  acc {v['acc_mean']['A']:.2f}")
